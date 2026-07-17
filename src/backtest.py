"""
Backtesting de negocio (Fase 7.1): validación en unidades de decisión.

El MAE valida el modelo; este modulo valida el SISTEMA. Simula como habría
operado en producción recorriendo la historia con origen movil (rolling
origin) y responde las preguntas que importan para capacity planning:

1. De las saturaciones que realmente ocurrieron, ¿qué porcentaje se habría
   anticipado con al menos `lead_time_periods` de aviso (el lead time que
   necesita una compra o reasignación)?
2. ¿Cuantas falsas alarmas (alertas que la realidad no justificó)?
3. ¿Qué costo total tiene la política del modelo contra dos políticas
   ingenuas: "reaccionar cuando satura" y "actuar siempre"?

Protocolo por cada origen de decisión t (cada `step_periods`):
- Se entrena un modelo cuantílico (el percentil MAS ALTO configurado, el
  escenario pesimista) para predecir el MAXIMO de uso en la ventana
  (t, t + lead_time]. Predecir el maximo de la ventana y no el valor puntual
  es deliberado: a la decisión de capacidad le importa si el sistema tocara
  el umbral en algun momento del lead time, no como estara el ultimo día.
- Se alerta si la predicción cruza el umbral de saturación.
- La verdad se mide contra el maximo REAL de esa ventana.

ANTI-FUGA (doble corte temporal): las features solo miran hacia atras, pero
el target del backtest (maximo futuro) mira `lead_time` hacia ADELANTE. Por
eso el set de entrenamiento del origen t solo incluye filas cuya ventana
futura cierra antes de t (fecha <= t - lead_time). Entrenar con filas mas
recientes filtraria al modelo información posterior al origen - exactamente
el error que el backtest existe para evitar. Verificado en tests.

Costos: son RELATIVOS (solo importa el cociente incidente/acción, definido en
config.backtest). Con los defaults (5:1), el nivel de servicio optimo tipo
newsvendor es 5/6 = 0.83, coherente con operar sobre el p90 (ver
arquitectura/arquitectura.md, seccion 2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.features import build_feature_matrix, get_feature_columns
from src.models import build_model


@dataclass(frozen=True)
class BacktestResult:
    """Resultado del backtest: decisiones, eventos reales y métricas agregadas."""

    decisions: pd.DataFrame  # una fila por (origen, sistema)
    events: pd.DataFrame  # una fila por saturación real en el span evaluado
    metrics: dict[str, float]


def forward_window_max(series: pd.Series, horizon: int) -> pd.Series:
    """
    Maximo de los proximos `horizon` valores, EXCLUYENDO el actual.

    Es el target del backtest: en la fila t responde "¿hasta donde llegara el
    uso dentro del lead time?". Filas sin `horizon` valores futuros completos
    quedan NaN (no son origenes de decisión validos).
    """
    # Truco estandar: invertir, rolling hacia atras, reinvertir.
    reversed_next = series.shift(-1)[::-1]
    return reversed_next.rolling(horizon, min_periods=horizon).max()[::-1]


def extract_saturation_events(
    values: pd.Series, threshold: float
) -> np.ndarray:
    """
    Posiciones (índices posicionales) donde la serie CRUZA el umbral hacia
    arriba: valor >= umbral con el valor anterior < umbral. Cada cruce es un
    evento de saturación; los períodos siguientes sobre el umbral pertenecen
    al mismo evento y no cuentan de nuevo.
    """
    above = values.to_numpy() >= threshold
    starts = above & ~np.concatenate([[False], above[:-1]])
    return np.flatnonzero(starts)


def run_backtest(
    raw_df: pd.DataFrame,
    config: ExperimentConfig,
    target: str = "cpu_avg",
    threshold: float | None = None,
) -> BacktestResult:
    """
    Ejecuta el backtest rolling-origin completo sobre un dataset crudo.

    Parámetros
    ----------
    raw_df : pd.DataFrame
        Datos crudos (date, system_id, targets), como los entrega load_data.
    target : str
        Variable objetivo a vigilar.
    threshold : float | None
        Umbral de saturación; por defecto config.inference.saturation_threshold.

    Retorna
    -------
    BacktestResult
        decisions: origen, sistema, predicción p-alto, maximo real, alerta,
        excedio (verdad), acierto/falsa alarma/no detectado.
        events: fecha de cada saturación real, si fue anticipada y con cuanto
        aviso (en períodos).
        metrics: agregados de ventana, de evento y de costos.
    """
    bt = config.backtest
    threshold = threshold if threshold is not None else config.inference.saturation_threshold
    date_col, group_col = config.data.date_column, config.data.group_column
    pessimistic_q = max(config.model.quantiles)

    features_df = build_feature_matrix(raw_df, config)
    feature_cols = get_feature_columns(features_df, config)

    # Target del backtest: maximo futuro por sistema dentro del lead time.
    features_df = features_df.copy()
    features_df["_fwdmax"] = features_df.groupby(group_col)[target].transform(
        forward_window_max, bt.lead_time_periods
    )

    # Mapa fecha -> posición temporal (períodos), para cortes por índice.
    # Se construye con Timestamps (no numpy.datetime64) para que el lookup
    # funcione igual desde features_df y desde raw_df.
    unique_dates = features_df[date_col].drop_duplicates().sort_values().reset_index(drop=True)
    date_pos = {d: i for i, d in enumerate(unique_dates)}
    features_df["_pos"] = features_df[date_col].map(date_pos)

    # Origenes de decisión: tras la historia minima, cada `step`, y dejando
    # una ventana futura completa dentro del dataset.
    last_valid_origin = len(unique_dates) - 1 - bt.lead_time_periods
    origin_positions = list(range(bt.min_train_periods, last_valid_origin + 1, bt.step_periods))
    if not origin_positions:
        raise ValueError(
            f"No hay origenes de decisión posibles: {len(unique_dates)} períodos "
            f"con min_train={bt.min_train_periods} y lead_time={bt.lead_time_periods}."
        )

    decision_rows = []
    for origin in origin_positions:
        # ANTI-FUGA: la ventana futura del target de entrenamiento debe cerrar
        # antes del origen (pos + lead_time <= origin).
        train_mask = features_df["_pos"] <= origin - bt.lead_time_periods
        train_rows = features_df[train_mask & features_df["_fwdmax"].notna()]

        model = build_model("lightgbm", config, quantile=pessimistic_q)
        model.fit(train_rows[feature_cols], train_rows["_fwdmax"])

        at_origin = features_df[features_df["_pos"] == origin]
        predictions = model.predict(at_origin[feature_cols])

        for (_, row), pred in zip(at_origin.iterrows(), predictions):
            decision_rows.append(
                {
                    "origin_date": row[date_col],
                    "origin_pos": origin,
                    "system_id": row[group_col],
                    "predicted_max": pred,
                    "actual_max": row["_fwdmax"],
                    "alert": pred >= threshold,
                    "exceeded": row["_fwdmax"] >= threshold,
                }
            )

    decisions = pd.DataFrame(decision_rows)

    # --- Eventos reales y anticipación ---
    # Span evaluable: períodos cubiertos por la ventana de algun origen.
    first_covered = origin_positions[0] + 1
    last_covered = origin_positions[-1] + bt.lead_time_periods

    raw_df = raw_df.sort_values([group_col, date_col])
    event_rows = []
    for system_id, system_df in raw_df.groupby(group_col):
        values = system_df[target].reset_index(drop=True)
        system_dates = system_df[date_col].reset_index(drop=True)
        for pos in extract_saturation_events(values, threshold):
            event_pos = date_pos.get(system_dates.iloc[pos])
            if event_pos is None or not (first_covered <= event_pos <= last_covered):
                continue
            # Alertas de este sistema cuya ventana cubre el evento:
            # origen en [evento - lead_time, evento).
            system_alerts = decisions[
                (decisions["system_id"] == system_id)
                & decisions["alert"]
                & (decisions["origin_pos"] >= event_pos - bt.lead_time_periods)
                & (decisions["origin_pos"] < event_pos)
            ]
            anticipated = not system_alerts.empty
            warning = float(event_pos - system_alerts["origin_pos"].min()) if anticipated else np.nan
            event_rows.append(
                {
                    "system_id": system_id,
                    "event_date": system_dates.iloc[pos],
                    "event_pos": event_pos,
                    "anticipated": anticipated,
                    "warning_periods": warning,
                }
            )
    events = pd.DataFrame(
        event_rows, columns=["system_id", "event_date", "event_pos", "anticipated", "warning_periods"]
    )

    metrics = _compute_metrics(decisions, events, bt)
    return BacktestResult(decisions=decisions, events=events, metrics=metrics)


def _compute_metrics(
    decisions: pd.DataFrame, events: pd.DataFrame, bt_config
) -> dict[str, float]:
    """Agrega métricas de ventana, de evento y de costos sobre el backtest."""
    alert, exceeded = decisions["alert"], decisions["exceeded"]
    true_pos = (alert & exceeded).sum()
    false_pos = (alert & ~exceeded).sum()
    n_events = len(events)
    n_missed = int((~events["anticipated"]).sum()) if n_events else 0

    # Costos relativos de cada política (ver docstring del modulo):
    # - modelo: paga cada alerta como acción planificada y cada evento no
    #   anticipado como incidente.
    # - reactiva: todos los eventos son incidentes.
    # - actuar siempre: paga una acción por cada decisión, sin incidentes.
    cost_model = float(alert.sum()) * bt_config.cost_planned_action + n_missed * bt_config.cost_incident
    cost_reactive = n_events * bt_config.cost_incident
    cost_always = float(len(decisions)) * bt_config.cost_planned_action

    return {
        "n_decisions": float(len(decisions)),
        "n_alerts": float(alert.sum()),
        "window_recall": float(true_pos / exceeded.sum()) if exceeded.sum() else np.nan,
        "window_precision": float(true_pos / alert.sum()) if alert.sum() else np.nan,
        "false_alarm_rate": float(false_pos / (~exceeded).sum()) if (~exceeded).sum() else np.nan,
        "n_events": float(n_events),
        "events_anticipated_pct": float(events["anticipated"].mean() * 100) if n_events else np.nan,
        "warning_median_periods": (
            float(events["warning_periods"].median())
            if n_events and events["warning_periods"].notna().any()
            else np.nan
        ),
        "cost_model": cost_model,
        "cost_reactive": float(cost_reactive),
        "cost_always": cost_always,
        "savings_vs_reactive_pct": (
            float((cost_reactive - cost_model) / cost_reactive * 100) if cost_reactive else np.nan
        ),
    }
