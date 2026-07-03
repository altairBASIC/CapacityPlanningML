"""
Módulo de evaluación y validación temporal.

POR QUÉ VALIDACIÓN TEMPORAL Y NUNCA SHUFFLE (será evaluado en la presentación):
en una serie de tiempo, un split aleatorio entrena con filas del futuro para
predecir filas del pasado. Eso rompe la evaluación de dos maneras:

1. Es un escenario imposible en producción: el modelo real solo conocerá el
   pasado en el momento de predecir.
2. Produce fuga de información aunque las features estén bien construidas:
   el valor crudo cpu_avg(t+1) - que con shuffle puede caer en entrenamiento -
   es exactamente lo que la feature cpu_avg_lag_1 "predice" para el día t+2, y
   además correlaciona ~0.86 con cpu_avg(t) (ver EDA). El modelo memoriza el
   vecindario temporal y la métrica de validación sale optimista, sin relación
   con el error real a futuro.

Por eso todo split de este módulo es POR FECHA y hacia adelante:
`TimeSeriesSplit` para validación cruzada (cada fold entrena con un prefijo
temporal y valida con el bloque siguiente) y un bloque final de
`test_horizon_days` días reservado como test que ningún experimento toca hasta
el final.

Detalle de panel: el dataset tiene ~20 filas por fecha (una por sistema), así
que los splits se calculan sobre las FECHAS únicas y luego se mapean a filas.
Partir por posición de fila podría dejar la misma fecha a ambos lados del
corte, mezclando "presente" en el entrenamiento.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_pinball_loss,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.config import ExperimentConfig


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """
    Calcula las métricas de regresión del proyecto.

    - mae: error absoluto medio, en puntos porcentuales de uso. MÉTRICA
      PRIMARIA (config.evaluation.primary_metric): interpretable directamente
      ("el modelo se equivoca en promedio X puntos de CPU") y robusta ante los
      eventos de saturación, que son por diseño poco predecibles - no dejamos
      que ~3% de días atípicos elija el modelo.
    - rmse: penaliza cuadráticamente errores grandes; se reporta porque en
      capacity planning equivocarse mucho en un pico es operacionalmente caro.
    - mape: error porcentual relativo al valor real, en % (0-100); se reporta
      por comparabilidad, aunque con targets ya acotados en 0-100 aporta poco
      y castiga asimétricamente la sobreestimación.
    """
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }


def pinball_loss(
    y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray, quantile: float
) -> float:
    """
    Pinball loss (o quantile loss): la métrica correcta para un modelo cuantílico.

    Por qué no sirve el MAE aquí: un buen modelo p90 DEBE sobreestimar el 90%
    de las veces, así que evaluado con MAE parece "peor" que el modelo de
    mediana, cuando en realidad hace exactamente su trabajo. La pinball loss
    penaliza asimétricamente segun el cuantil: para q=0.9, quedarse corto
    cuesta 0.9 por punto de error y pasarse cuesta solo 0.1. El minimizador
    teórico de esta pérdida es el percentil q real - por eso es la vara justa.
    """
    return float(mean_pinball_loss(y_true, y_pred, alpha=quantile))


def empirical_coverage(
    y_true: pd.Series | np.ndarray,
    y_lower: pd.Series | np.ndarray,
    y_upper: pd.Series | np.ndarray,
) -> float:
    """
    Fracción de valores reales que caen dentro del intervalo [y_lower, y_upper].

    Es la verificación de honestidad del intervalo: si p10-p90 promete
    cobertura nominal del 80%, la cobertura empírica en datos no vistos debe
    quedar cerca de 0.80. Muy por debajo significa intervalos demasiado
    angostos (falsa confianza: se compraria menos hardware del necesario);
    muy por encima, intervalos inflados (se sobreestimaria el riesgo).
    """
    y_true = np.asarray(y_true)
    inside = (y_true >= np.asarray(y_lower)) & (y_true <= np.asarray(y_upper))
    return float(inside.mean())


def temporal_train_test_split(
    df: pd.DataFrame, config: ExperimentConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separa las últimas `config.model.test_horizon_days` fechas como test final.

    El corte es por fecha (no por número de filas): todos los sistemas quedan
    con el mismo horizonte de test. El bloque de test simula "los próximos 30
    días" que el modelo enfrentaría en producción y no debe usarse para
    seleccionar modelos ni hiperparámetros - para eso está la validación
    cruzada temporal sobre el train (`temporal_cv_scores`).
    """
    dates = np.sort(df[config.data.date_column].unique())
    horizon = config.model.test_horizon_days
    if horizon >= len(dates):
        raise ValueError(
            f"test_horizon_days={horizon} no deja datos de entrenamiento: solo hay {len(dates)} fechas."
        )
    cutoff = dates[-horizon]
    is_test = df[config.data.date_column] >= cutoff
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def temporal_cv_split(
    dates: pd.Series, n_splits: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Genera índices (train, val) de validación cruzada temporal para datos de panel.

    Aplica `TimeSeriesSplit` sobre las fechas ÚNICAS ordenadas y mapea cada
    fold a posiciones de fila, de modo que una misma fecha nunca queda
    repartida entre train y validación (ver docstring del módulo). En cada
    fold, TODAS las fechas de train son estrictamente anteriores a las de
    validación - nunca shuffle, porque es serie de tiempo.
    """
    unique_dates = np.sort(dates.unique())
    date_values = dates.to_numpy()
    splitter = TimeSeriesSplit(n_splits=n_splits)
    for train_date_idx, val_date_idx in splitter.split(unique_dates):
        train_mask = np.isin(date_values, unique_dates[train_date_idx])
        val_mask = np.isin(date_values, unique_dates[val_date_idx])
        yield np.flatnonzero(train_mask), np.flatnonzero(val_mask)


def temporal_cv_scores(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """
    Evalúa un modelo con validación cruzada temporal y devuelve las métricas por fold.

    Parámetros
    ----------
    model : Pipeline
        Modelo de `src.models.build_model` (o cualquier estimador sklearn).
        Se clona en cada fold para que los folds sean independientes.
    X, y : pd.DataFrame, pd.Series
        Matriz de features y target, alineados por posición con `dates`.
    dates : pd.Series
        Fecha de cada fila, para construir los folds temporales.

    Retorna
    -------
    pd.DataFrame
        Una fila por fold, columnas = métricas (mae, rmse, mape).
    """
    rows = []
    for train_idx, val_idx in temporal_cv_split(dates, config.model.cv_n_splits):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_pred = fold_model.predict(X.iloc[val_idx])
        rows.append(compute_metrics(y.iloc[val_idx], y_pred))
    return pd.DataFrame(rows)
