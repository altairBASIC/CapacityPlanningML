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


# ---------------------------------------------------------------------------
# Evaluación comparativa de políticas sobre el backtest (Fase 8.3)
# ---------------------------------------------------------------------------


def add_structural_means(
    decisions: pd.DataFrame,
    raw_df: pd.DataFrame,
    window: int,
    *,
    target: str,
    date_col: str = "date",
    group_col: str = "system_id",
) -> pd.DataFrame:
    """
    Añade a las decisiones la columna `structural_mean`: la media móvil del
    uso REAL del sistema (últimos `window` períodos) en la fecha de origen de
    cada decisión. Solo usa información pasada al origen: es la entrada de la
    segmentación estructural, no una predicción.
    """
    raw = raw_df.sort_values([group_col, date_col])
    means = raw.groupby(group_col)[target].transform(rolling_structural_mean, window)
    lookup = pd.DataFrame(
        {
            group_col: raw[group_col],
            "origin_date": raw[date_col],
            "structural_mean": means,
        }
    )
    return decisions.merge(lookup, on=[group_col, "origin_date"], how="left")


def events_covered_by(
    events: pd.DataFrame,
    decisions: pd.DataFrame,
    mask: pd.Series,
    lead_time: int,
    *,
    group_col: str = "system_id",
) -> pd.Series:
    """
    Para cada evento real, ¿alguna decisión marcada por `mask` (booleana,
    alineada con `decisions`) cae en su ventana de anticipación
    [event_pos - lead_time, event_pos)?

    Es la misma regla de anticipación de run_backtest, generalizada a
    cualquier criterio: alerta emitida, estado de alarma activo o estado
    estructural. Devuelve una Series booleana alineada con `events`.
    """
    flagged = decisions[mask]
    covered = []
    for _, event in events.iterrows():
        hits = flagged[
            (flagged[group_col] == event[group_col])
            & (flagged["origin_pos"] >= event["event_pos"] - lead_time)
            & (flagged["origin_pos"] < event["event_pos"])
        ]
        covered.append(not hits.empty)
    return pd.Series(covered, index=events.index, dtype=bool)


def _policy_counts(
    decisions: pd.DataFrame,
    events: pd.DataFrame,
    emissions: pd.Series,
    active: pd.Series,
    structural: pd.Series | None,
    *,
    lead: int,
    group_col: str,
) -> dict[str, float]:
    """
    Conteos crudos de UNA política sobre el backtest.

    - Falsas alarmas: EMISIONES (períodos donde la política interrumpe a un
      humano con una alerta nueva) cuya ventana real no cruzó el umbral. El
      denominador de la tasa (ventanas sin cruce real) es el mismo para toda
      política, para que las tasas sean comparables. En la histéresis, el
      estado de alarma sostenido NO vuelve a interrumpir: por eso emite menos.
    - Cobertura de eventos: SIEMPRE desglosada en tres categorías EXCLUYENTES,
      nunca sumadas en un solo recall (decisión de reporte: el lector debe ver
      la cobertura total Y cómo se reparte):
        * eventos_cubiertos_alerta: la señal predictiva estaba ACTIVA en la
          ventana de anticipación (alerta emitida o estado "en alarma", que
          es una alerta vigente aún no desactivada).
        * eventos_cubiertos_estructural: sin señal predictiva activa, pero el
          sistema ya estaba encolado a remediación estructural en la ventana
          (si hubo ambas, cuenta como alerta: la categoría estructural es
          residual).
        * eventos_sin_cobertura: ninguna de las dos. Los eventos que la
          política realmente pierde.
    """
    n_calm_windows = int((~decisions["exceeded"]).sum())
    detected = events_covered_by(events, decisions, active, lead, group_col=group_col)
    if structural is None:
        covered_structural = pd.Series(False, index=events.index)
        n_structural_systems = 0
    else:
        covered_structural = (
            events_covered_by(events, decisions, structural, lead, group_col=group_col)
            & ~detected
        )
        n_structural_systems = int(decisions.loc[structural, group_col].nunique())
    n_false = int((emissions & ~decisions["exceeded"]).sum())
    return {
        "n_alertas_emitidas": int(emissions.sum()),
        "n_falsas_alarmas": n_false,
        "tasa_falsas_alarmas": n_false / n_calm_windows if n_calm_windows else math.nan,
        "eventos_cubiertos_alerta": int(detected.sum()),
        "eventos_cubiertos_estructural": int(covered_structural.sum()),
        "eventos_sin_cobertura": int((~detected & ~covered_structural).sum()),
        "n_eventos": len(events),
        "n_sistemas_estructurales": n_structural_systems,
    }


def compare_policies(
    decisions: pd.DataFrame,
    events: pd.DataFrame,
    raw_df: pd.DataFrame,
    config,
    *,
    target: str,
) -> pd.DataFrame:
    """
    Evalúa las tres políticas de alerta sobre un backtest ya corrido:

    1. "umbral unico": la política original de run_backtest (columna `alert`).
    2. "+ histeresis": doble umbral con estado (t_high/t_low de config).
    3. "+ segmentacion": histéresis más segmentación estructural
       (structural_threshold de config).

    Retorna un DataFrame con una columna por política y los conteos crudos
    además de las tasas (con pocos eventos, la tasa esconde el detalle). La
    cobertura de eventos viene desglosada en tres filas excluyentes — por
    alerta predictiva, por remediación estructural, sin cobertura — nunca
    sumadas (ver _policy_counts).
    """
    alerting = config.alerting
    lead, group_col = config.backtest.lead_time_periods, config.data.group_column

    with_means = add_structural_means(
        decisions,
        raw_df,
        alerting.structural_window_periods,
        target=target,
        date_col=config.data.date_column,
        group_col=group_col,
    )
    hysteresis = apply_hysteresis(decisions, alerting.t_high, alerting.t_low)
    full = apply_alert_policy(
        with_means, alerting.t_high, alerting.t_low, alerting.structural_threshold
    )

    return pd.DataFrame(
        {
            "umbral unico": _policy_counts(
                decisions, events, decisions["alert"], decisions["alert"], None,
                lead=lead, group_col=group_col,
            ),
            "+ histeresis": _policy_counts(
                decisions, events,
                hysteresis["alert_hysteresis"],
                hysteresis["alert_state"] == STATE_ALARM,
                None,
                lead=lead, group_col=group_col,
            ),
            "+ segmentacion": _policy_counts(
                decisions, events,
                full["alert_hysteresis"],
                full["alert_state"] == STATE_ALARM,
                full["alert_state"] == STATE_STRUCTURAL,
                lead=lead, group_col=group_col,
            ),
        }
    )


def structural_threshold_sensitivity(
    decisions: pd.DataFrame,
    events: pd.DataFrame,
    raw_df: pd.DataFrame,
    config,
    *,
    target: str,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """
    Barrido de structural_threshold para la política completa: una fila por
    umbral, con los mismos conteos crudos de _policy_counts.

    Muestra cómo el umbral gobierna el REPARTO entre pipeline predictivo y
    cola estructural: umbral bajo -> más sistemas a remediación (menos
    alertas, cobertura vía cola); umbral alto -> el pipeline predictivo
    recupera protagonismo (más alertas, con sus falsas alarmas). La función
    NO elige un umbral: es un valor de negocio y la tabla existe para
    decidirlo con números a la vista.

    `thresholds` por defecto viene de config.alerting.structural_threshold_sweep.
    """
    alerting = config.alerting
    lead, group_col = config.backtest.lead_time_periods, config.data.group_column
    sweep = list(thresholds) if thresholds is not None else alerting.structural_threshold_sweep

    with_means = add_structural_means(
        decisions,
        raw_df,
        alerting.structural_window_periods,
        target=target,
        date_col=config.data.date_column,
        group_col=group_col,
    )
    rows = []
    for threshold in sweep:
        full = apply_alert_policy(with_means, alerting.t_high, alerting.t_low, threshold)
        counts = _policy_counts(
            decisions, events,
            full["alert_hysteresis"],
            full["alert_state"] == STATE_ALARM,
            full["alert_state"] == STATE_STRUCTURAL,
            lead=lead, group_col=group_col,
        )
        rows.append({"structural_threshold": threshold, **counts})
    return pd.DataFrame(rows).set_index("structural_threshold")
