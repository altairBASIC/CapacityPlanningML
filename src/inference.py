"""
Capa de inferencia: predicción batch y simulación what-if de crecimiento.

Diseño (rendimiento por vectorización, no por infraestructura):

- La predicción batch es UNA llamada a `model.predict` sobre la matriz
  completa. Nunca un loop de predicciones fila a fila: el pipeline de sklearn
  ya vectoriza internamente, y 20 sistemas o 20.000 se predicen con la misma
  llamada - así es como esta capa "escala sin reescribirse".

- La simulación what-if usa la FORMA CERRADA del crecimiento compuesto:

      uso(mes t) = uso_base * (1 + g)^t

  calculada con numpy broadcasting sobre el cubo completo
  (sistemas × tasas × meses) de una vez. No hay recursión mes a mes ni loops
  por fila: matemáticamente `base*(1+g)^t` ES el resultado de aplicar t veces
  el crecimiento `*(1+g)`, así que iterar sería pagar O(t) por celda para
  obtener exactamente el mismo número (la equivalencia con la versión naive
  está verificada en tests/test_inference.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import ExperimentConfig
from src.features import get_feature_columns


def predict_batch(
    model: Pipeline, feature_df: pd.DataFrame, config: ExperimentConfig
) -> pd.Series:
    """
    Predice sobre todas las filas de `feature_df` en una sola llamada.

    Parámetros
    ----------
    model : Pipeline
        Modelo ya entrenado (de `src.models.build_model`).
    feature_df : pd.DataFrame
        Salida de `build_feature_matrix` (o subconjunto de sus filas). Las
        columnas de features se seleccionan aquí, así el llamador no necesita
        saber cuáles son.

    Retorna
    -------
    pd.Series
        Predicciones alineadas con el índice de `feature_df`.
    """
    X = feature_df[get_feature_columns(feature_df, config)]
    return pd.Series(model.predict(X), index=feature_df.index, name="prediction")


def predict_quantiles(
    quantile_models: dict[float, Pipeline],
    feature_df: pd.DataFrame,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """
    Predice todos los cuantiles en batch y devuelve una columna por percentil.

    Cada modelo del dict (de `src.models.build_quantile_models`) se evalúa con
    UNA llamada batch; el resultado es un DataFrame alineado con el índice de
    `feature_df`, columnas "p10", "p50", "p90" (según los cuantiles del dict).

    Cruce de cuantiles: como cada percentil lo predice un modelo independiente,
    en alguna fila puede salir p10 > p50 (artefacto conocido de la regresión
    cuantílica por modelos separados). Se corrige reordenando los valores de
    cada fila de menor a mayor (rearrangement de Chernozhukov et al.): no
    cambia el conjunto de valores predichos, solo garantiza la monotonía que
    un intervalo necesita para ser interpretable.

    Estas columnas son la entrada natural de `simulate_growth` y
    `months_to_threshold`: usar "p50" como base proyecta el escenario central,
    usar "p90" proyecta el escenario pesimista que interesa para presupuesto.
    """
    quantiles = sorted(quantile_models)
    predictions = np.column_stack(
        [predict_batch(quantile_models[q], feature_df, config) for q in quantiles]
    )
    predictions = np.sort(predictions, axis=1)  # monotonía por fila
    columns = [f"p{int(round(q * 100))}" for q in quantiles]
    return pd.DataFrame(predictions, index=feature_df.index, columns=columns)


def simulate_growth(
    base_usage: pd.Series,
    growth_rates: list[float],
    n_months: int,
    value_max: float = 100.0,
) -> pd.DataFrame:
    """
    Proyección what-if de crecimiento compuesto por sistema, en forma cerrada.

    Para cada sistema (con uso base `base_usage`), cada tasa mensual `g` y cada
    mes `t` en 1..n_months:

        uso(t) = min(base * (1 + g)^t, value_max)

    Todo el cubo (sistemas × tasas × meses) se calcula con un solo broadcasting
    de numpy; el uso se recorta a `value_max` porque es un porcentaje físico.

    Parámetros
    ----------
    base_usage : pd.Series
        Uso base por sistema (índice = system_id, valores en %). Puede ser el
        uso observado actual, la predicción central (p50) o la pesimista (p90)
        de `predict_quantiles`: la misma proyección sirve para el escenario
        esperado y para el peor caso razonable que exige el presupuesto.
    growth_rates : list[float]
        Tasas de crecimiento mensual (0.05 = 5% mensual).
    n_months : int
        Horizonte de proyección en meses.

    Retorna
    -------
    pd.DataFrame
        Formato largo: columnas [system_id, growth_rate, month, projected_usage].
    """
    base = base_usage.to_numpy(dtype=float)  # (S,)
    rates = np.asarray(growth_rates, dtype=float)  # (R,)
    months = np.arange(1, n_months + 1)  # (M,)

    # Broadcasting a un cubo (S, R, M): cada eje aporta su dimensión.
    cube = base[:, None, None] * (1.0 + rates[None, :, None]) ** months[None, None, :]
    cube = np.minimum(cube, value_max)

    index = pd.MultiIndex.from_product(
        [base_usage.index, rates, months], names=["system_id", "growth_rate", "month"]
    )
    return pd.DataFrame({"projected_usage": cube.ravel()}, index=index).reset_index()


def months_to_threshold(
    base_usage: pd.Series,
    growth_rates: list[float],
    threshold: float,
) -> pd.DataFrame:
    """
    Meses hasta cruzar el umbral de saturación, también en forma cerrada.

    Despejando t de base*(1+g)^t >= threshold:

        t = ceil( log(threshold / base) / log(1 + g) )

    Es la pregunta de negocio del capacity planning ("¿cuánta pista queda?")
    respondida sin simular mes a mes. Sistemas que ya están sobre el umbral
    devuelven 0; con tasa <= 0 devuelven NaN (nunca lo cruzan).

    Igual que `simulate_growth`, `base_usage` puede ser el escenario central
    (p50) o el pesimista (p90): con p90 la "pista" resultante es la que
    conviene usar para decidir compras, porque protege contra el peor caso
    razonable y no solo contra el promedio.

    Retorna
    -------
    pd.DataFrame
        Formato largo: columnas [system_id, growth_rate, months_to_threshold].
    """
    base = base_usage.to_numpy(dtype=float)[:, None]  # (S, 1)
    rates = np.asarray(growth_rates, dtype=float)[None, :]  # (1, R)

    with np.errstate(divide="ignore", invalid="ignore"):
        months = np.ceil(np.log(threshold / base) / np.log1p(rates))

    months = np.where(base >= threshold, 0.0, months)  # ya saturado
    months = np.where(rates <= 0, np.nan, months)  # sin crecimiento: nunca cruza

    index = pd.MultiIndex.from_product(
        [base_usage.index, np.ravel(rates)], names=["system_id", "growth_rate"]
    )
    return pd.DataFrame({"months_to_threshold": months.ravel()}, index=index).reset_index()
