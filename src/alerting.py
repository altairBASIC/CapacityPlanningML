"""
Política de alertas (Fase 8): capa de DECISIÓN, no de predicción.

Diagnóstico que motiva este módulo (informe, sección 5.5): en recursos
crónicamente saturados (Alibaba: mediana 91,2% contra umbral 95%), la distancia
al umbral es menor que el ruido, así que la predicción p90 cruza el umbral casi
en cada período y la regla de umbral único degenera en "alertar siempre" (76%
de falsas alarmas). El problema NO es del modelo: es de la política que traduce
predicción en alerta. Este módulo la reemplaza sin tocar modelos ni
entrenamiento, con dos reglas en orden de PRECEDENCIA:

1. SEGMENTACIÓN ESTRUCTURAL (se evalúa PRIMERO). Un sistema cuya media móvil
   del uso REAL sobre los últimos `structural_window_periods` ya supera
   `structural_threshold` no se enruta al pipeline de alertas predictivas:
   se clasifica en "remediación estructural". El racional: ante saturación
   crónica no se predice mejor, se actúa distinto. La pregunta ya no es
   "¿cuándo cruzará el umbral?" (ya lo cruzó de forma sostenida) sino una
   decisión de capacidad (ampliar, rebalancear, apagar). No se gasta
   forecasting en algo estructuralmente al límite.

2. HISTÉRESIS de doble umbral con estado para el resto (importada de teoría
   de control; el mismo principio que un termostato):
   - Estado "normal": si la predicción p90 cruza t_high, se emite UNA alerta
     y el sistema pasa a "en alarma".
   - Estado "en alarma": no se emiten nuevas alertas. El sistema vuelve a
     "normal" solo cuando la predicción cae POR DEBAJO de t_low.

Resultado: cada decisión queda en una de TRES categorías (columna
`alert_state`): STATE_NORMAL (pipeline predictivo, sin alerta activa),
STATE_ALARM (cruzó la histéresis) o STATE_STRUCTURAL (remediación
estructural, "remediación estructural" en el informe).

Semántica de bordes (coherente con el backtest, que alerta con pred >= umbral):
activación `pred >= t_high`; desactivación `pred < t_low` (exactamente t_low se
queda en alarma); estructural `media móvil >= structural_threshold`.

Trade-off del gap t_high - t_low: un gap grande silencia más falsas alarmas
(el ruido tiene que ser enorme para hacer flickering) pero aumenta la LATENCIA
DE RE-DETECCIÓN: si el problema se resuelve a medias (la predicción baja de
t_high pero no de t_low) y reaparece, no habrá nueva alerta hasta que el
sistema haya pasado por debajo de t_low. Un gap de 0 degenera en el umbral
único original.

Umbrales: todos viven en configs/experiment*.yaml (sección `alerting`), nunca
hardcodeados aquí. t_high espeja inference.saturation_threshold por
construcción (una sola fuente de verdad: la histéresis activa donde el
backtest mide saturación). structural_threshold es un valor de NEGOCIO
(decisión de capacidad), no estadístico; si no existe un umbral contractual,
suggest_structural_threshold() deriva un candidato de la distribución de
medias móviles del clúster.

La predicción que se compara contra los umbrales es el cuantil p90 (el
percentil más alto configurado), coherente con la decisión newsvendor del
proyecto (razón de costos 5:1 -> nivel de servicio 0,83 -> opera sobre p90).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import repeat

import pandas as pd

# Valores de la columna de estado (alert_state).
STATE_NORMAL = "normal"
STATE_ALARM = "alarm"
STATE_STRUCTURAL = "structural"


def _validate_thresholds(t_high: float, t_low: float) -> None:
    """La histéresis exige t_low < t_high (gap 0 degenera en umbral único)."""
    if not t_low < t_high:
        raise ValueError(
            f"Histéresis mal configurada: t_low ({t_low}) debe ser "
            f"estrictamente menor que t_high ({t_high})."
        )


def classify_states(
    values: Iterable[float],
    structural_means: Iterable[float],
    t_high: float,
    t_low: float,
    structural_threshold: float,
) -> tuple[list[str], list[bool]]:
    """
    Recorre UN sistema en orden temporal y devuelve (estados, alertas).

    En cada período se evalúa primero la segmentación estructural (media móvil
    del uso real >= structural_threshold -> STATE_STRUCTURAL, sin pasar por la
    lógica de alertas) y solo si no aplica, la histéresis sobre la predicción.
    Una media móvil NaN (ventana incompleta: no hay historia suficiente para
    afirmar "crónico") nunca clasifica como estructural.

    Devuelve dos listas paralelas a la entrada:
    - estados: STATE_NORMAL / STATE_ALARM / STATE_STRUCTURAL por período.
    - alertas: True solo en la transición normal -> alarma. Una serie que
      oscila entre t_low y t_high produce UNA alerta, no una por período.

    Mientras un sistema está en remediación estructural su histéresis queda
    REARMADA (estado normal latente): si sale de estructural con la predicción
    sobre t_high, eso es una alerta nueva — re-entra al pipeline predictivo
    sin memoria de alarmas previas.

    Una serie que EMPIEZA sobre t_high alerta en su primer período: no hay
    historia previa, así que el primer cruce observado es el primer cruce.
    """
    _validate_thresholds(t_high, t_low)
    states: list[str] = []
    alerts: list[bool] = []
    in_alarm = False
    for value, structural_mean in zip(values, structural_means):
        # NaN >= x es False: sin ventana completa no hay clasificación estructural.
        if structural_mean >= structural_threshold:
            in_alarm = False
            states.append(STATE_STRUCTURAL)
            alerts.append(False)
            continue
        if not in_alarm and value >= t_high:
            in_alarm = True
            alerts.append(True)
        else:
            alerts.append(False)
            if in_alarm and value < t_low:
                in_alarm = False
        states.append(STATE_ALARM if in_alarm else STATE_NORMAL)
    return states, alerts


def hysteresis_states(
    values: Iterable[float], t_high: float, t_low: float
) -> tuple[list[str], list[bool]]:
    """
    Histéresis pura para UN sistema, sin información estructural.

    Es classify_states con la segmentación desactivada (media móvil NaN en
    todos los períodos: ninguna fila clasifica como estructural). Es la
    política 2 del backtest comparativo (Fase 8.3): histéresis sola.
    """
    return classify_states(values, repeat(math.nan), t_high, t_low, math.inf)


def rolling_structural_mean(values: pd.Series, window: int) -> pd.Series:
    """
    Media móvil de los últimos `window` períodos (incluido el actual).

    Exige ventana completa: con menos historia devuelve NaN, que
    classify_states trata como "no estructural" (el sistema sigue en el
    pipeline predictivo). "Crónico" no se puede afirmar con menos de `window`
    períodos de evidencia.
    """
    return values.rolling(window, min_periods=window).mean()


def suggest_structural_threshold(
    rolling_means: pd.Series, quantile: float = 0.90
) -> float:
    """
    Umbral estructural sugerido: percentil `quantile` de la distribución de
    medias móviles del clúster (NaN excluidos).

    Es una alternativa EXPLORATORIA al valor fijo del YAML, útil cuando no
    existe un umbral contractual de capacidad: marca como estructural la cola
    alta del clúster. El valor operativo sigue siendo structural_threshold en
    configs/experiment*.yaml — un umbral de negocio se decide, no se estima.
    """
    return float(rolling_means.dropna().quantile(quantile))


def apply_alert_policy(
    decisions: pd.DataFrame,
    t_high: float,
    t_low: float,
    structural_threshold: float | None = None,
    *,
    prediction_col: str = "predicted_max",
    structural_mean_col: str = "structural_mean",
    group_col: str = "system_id",
    time_col: str = "origin_pos",
) -> pd.DataFrame:
    """
    Aplica la política completa (segmentación + histéresis) por sistema sobre
    un frame de decisiones del backtest.

    Cada sistema mantiene su propio estado, independiente del resto. Las filas
    se procesan en orden temporal (`time_col`) dentro de cada sistema aunque el
    frame venga en otro orden; el resultado conserva el orden original.

    Parámetros
    ----------
    decisions : pd.DataFrame
        Una fila por (origen, sistema), como las produce run_backtest.
    t_high, t_low : float
        Umbrales de la histéresis (config.alerting; t_high espeja el umbral
        de saturación).
    structural_threshold : float | None
        Umbral de la segmentación estructural. None desactiva la segmentación
        (histéresis pura); en ese caso no se necesita `structural_mean_col`.
    structural_mean_col : str
        Columna con la media móvil del uso REAL al momento de cada decisión
        (ver rolling_structural_mean). Solo se lee si structural_threshold
        no es None.

    Retorna
    -------
    pd.DataFrame
        Copia de `decisions` con dos columnas nuevas:
        - alert_state: STATE_NORMAL / STATE_ALARM / STATE_STRUCTURAL.
        - alert_hysteresis: True solo en transiciones normal -> alarma.
        La columna `alert` original (umbral único) se conserva intacta para
        comparar políticas en el backtest (Fase 8.3).
    """
    result = decisions.copy()
    result["alert_state"] = STATE_NORMAL
    result["alert_hysteresis"] = False
    ordered = result.sort_values([group_col, time_col], kind="stable")
    for _, group in ordered.groupby(group_col, sort=False):
        if structural_threshold is None:
            means: Iterable[float] = repeat(math.nan)
            threshold = math.inf
        else:
            means, threshold = group[structural_mean_col], structural_threshold
        states, alerts = classify_states(
            group[prediction_col], means, t_high, t_low, threshold
        )
        result.loc[group.index, "alert_state"] = states
        result.loc[group.index, "alert_hysteresis"] = alerts
    return result


def apply_hysteresis(
    decisions: pd.DataFrame,
    t_high: float,
    t_low: float,
    *,
    prediction_col: str = "predicted_max",
    group_col: str = "system_id",
    time_col: str = "origin_pos",
) -> pd.DataFrame:
    """Histéresis sin segmentación estructural (política 2 de la Fase 8.3)."""
    return apply_alert_policy(
        decisions,
        t_high,
        t_low,
        structural_threshold=None,
        prediction_col=prediction_col,
        group_col=group_col,
        time_col=time_col,
    )
