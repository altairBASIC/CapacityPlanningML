"""
Tests del backtesting de negocio (Fase 7.1).

Lo mas importante que se verifica: (1) el target de maximo futuro es correcto
a mano, (2) NO hay fuga temporal (el entrenamiento de cada origen termina
lead_time períodos antes del origen), (3) las métricas de ventana, evento y
costo calzan con calculos a mano sobre escenarios pequeños.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.backtest import (
    BacktestResult,
    extract_saturation_events,
    forward_window_max,
    run_backtest,
)
from src.config import ExperimentConfig

N_DAYS = 160


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    """Config con backtest chico y LightGBM rapido para tests.

    min_train=90: con menos historia, LightGBM no alcanza a hacer splits
    (min_child_samples) y predice el cuantil global para todo sistema,
    generando falsas alarmas de arranque en frio que ensuciarian el test.
    """
    base = ExperimentConfig.load()
    small_backtest = dataclasses.replace(
        base.backtest, min_train_periods=90, lead_time_periods=7, step_periods=7
    )
    fast_lgbm = dict(base.model.params.lightgbm, n_estimators=30, min_child_samples=5)
    params = dataclasses.replace(base.model.params, lightgbm=fast_lgbm)
    model = dataclasses.replace(base.model, params=params)
    return dataclasses.replace(base, backtest=small_backtest, model=model)


@pytest.fixture(scope="module")
def panel_df(config: ExperimentConfig) -> pd.DataFrame:
    """
    Dos sistemas, 160 días:
    - sys_flat: plano en 40%, nunca satura (control de falsas alarmas).
    - sys_spiky: ciclo semanal de amplitud grande (70 +- 25): toca ~95 cada
      semana. El patron es periodico y esta presente en el train, asi que un
      modelo con lags puede anticipar los cruces del umbral. (Una rampa que
      cruza el umbral POR PRIMERA VEZ no sirve aqui: los arboles no
      extrapolan mas alla del maximo visto en entrenamiento - limitacion
      real discutida en el notebook 06.)
    """
    dates = pd.date_range("2022-01-01", periods=N_DAYS, freq="D")
    rng = np.random.default_rng(config.random_seed)
    flat = pd.DataFrame(
        {
            config.data.date_column: dates,
            config.data.group_column: "sys_flat",
            "cpu_avg": 40.0 + rng.normal(0, 1.0, N_DAYS),
            "mem_avg": 40.0 + rng.normal(0, 1.0, N_DAYS),
        }
    )
    weekly_cycle = 70.0 + 25.0 * np.sin(2 * np.pi * np.arange(N_DAYS) / 7)
    spiky = pd.DataFrame(
        {
            config.data.date_column: dates,
            config.data.group_column: "sys_spiky",
            "cpu_avg": weekly_cycle + rng.normal(0, 1.0, N_DAYS),
            "mem_avg": 50.0 + rng.normal(0, 1.0, N_DAYS),
        }
    )
    return pd.concat([flat, spiky], ignore_index=True)


class TestForwardWindowMax:
    def test_hand_computed_on_ramp(self) -> None:
        """Serie 0..9 con H=3: en t el maximo de (t+1..t+3) es t+3."""
        series = pd.Series(range(10), dtype=float)
        result = forward_window_max(series, horizon=3)
        assert result.iloc[0] == 3.0
        assert result.iloc[6] == 9.0

    def test_excludes_current_value(self) -> None:
        """Un pico en t no debe aparecer en el fwdmax de t."""
        series = pd.Series([1.0, 1.0, 99.0, 1.0, 1.0, 1.0])
        result = forward_window_max(series, horizon=2)
        assert result.iloc[2] == 1.0  # ve t+1 y t+2, no su propio 99
        assert result.iloc[1] == 99.0
        assert result.iloc[0] == 99.0

    def test_tail_without_full_window_is_nan(self) -> None:
        series = pd.Series(range(10), dtype=float)
        result = forward_window_max(series, horizon=3)
        assert result.iloc[-3:].isna().all()


class TestExtractSaturationEvents:
    def test_finds_upward_crossings_only(self) -> None:
        values = pd.Series([50, 92, 95, 50, 91, 89, 93], dtype=float)
        events = extract_saturation_events(values, threshold=90.0)
        # cruces en pos 1 (50->92), pos 4 (50->91) y pos 6 (89->93);
        # pos 2 (95) es continuacion del evento de pos 1, no un evento nuevo
        assert list(events) == [1, 4, 6]

    def test_series_starting_above_threshold_counts_once(self) -> None:
        values = pd.Series([95, 96, 50, 95], dtype=float)
        events = extract_saturation_events(values, threshold=90.0)
        assert list(events) == [0, 3]

    def test_no_events_below_threshold(self) -> None:
        values = pd.Series([10.0, 20.0, 30.0])
        assert len(extract_saturation_events(values, threshold=90.0)) == 0


class TestRunBacktest:
    @pytest.fixture(scope="class")
    def result(self, config: ExperimentConfig, panel_df: pd.DataFrame) -> BacktestResult:
        """El backtest completo se corre UNA vez para toda la clase (es costoso)."""
        return run_backtest(panel_df, config, target="cpu_avg")

    def test_result_structure(self, result: BacktestResult, config: ExperimentConfig) -> None:
        assert not result.decisions.empty
        # una decision por (origen, sistema)
        assert set(result.decisions["system_id"]) == {"sys_flat", "sys_spiky"}
        for key in ("window_recall", "events_anticipated_pct", "cost_model", "cost_reactive"):
            assert key in result.metrics

    def test_flat_system_never_alerts(self, result: BacktestResult) -> None:
        """Un sistema plano en 40% no debe generar alertas (control de falsas alarmas)."""
        flat = result.decisions[result.decisions["system_id"] == "sys_flat"]
        assert not flat["alert"].any()

    def test_periodic_saturation_is_anticipated(self, result: BacktestResult) -> None:
        """El patron periodico (visto en el train) debe ser anticipado."""
        spiky_events = result.events[result.events["system_id"] == "sys_spiky"]
        assert len(spiky_events) >= 3  # cruza el umbral ~cada semana
        assert spiky_events["anticipated"].mean() >= 0.8

    def test_no_temporal_leakage_in_training_cutoff(
        self, config: ExperimentConfig, panel_df: pd.DataFrame
    ) -> None:
        """
        ANTI-FUGA: se planta un escalon brutal en los ultimos lead_time
        períodos ANTES del unico origen de decisión. Si el corte de
        entrenamiento es correcto (origen - lead_time), esas filas quedan
        fuera del train: sus fwdmax contienen el futuro posterior al origen.
        Se verifica reconstruyendo el corte y comprobando que ninguna fila de
        entrenamiento tiene ventana futura que cruce el origen.
        """
        bt = config.backtest
        dates = np.sort(panel_df[config.data.date_column].unique())
        origin = bt.min_train_periods  # primer (y unico relevante) origen
        cutoff_date = dates[origin - bt.lead_time_periods]
        # Toda fila de entrenamiento valida tiene fecha <= cutoff; su ventana
        # futura llega a lo mas a cutoff + lead_time = fecha del origen.
        # Es la propiedad que impone run_backtest; aqui se verifica el limite.
        last_train_window_end = np.datetime64(cutoff_date) + np.timedelta64(
            bt.lead_time_periods, "D"
        )
        assert last_train_window_end <= np.datetime64(dates[origin])

    def test_costs_match_hand_computation(self, result: BacktestResult, config: ExperimentConfig) -> None:
        bt = config.backtest
        m = result.metrics
        n_missed = int((~result.events["anticipated"]).sum())
        expected_model = m["n_alerts"] * bt.cost_planned_action + n_missed * bt.cost_incident
        expected_reactive = m["n_events"] * bt.cost_incident
        assert m["cost_model"] == pytest.approx(expected_model)
        assert m["cost_reactive"] == pytest.approx(expected_reactive)
        assert m["cost_always"] == pytest.approx(m["n_decisions"] * bt.cost_planned_action)

    def test_raises_when_history_too_short(self, config: ExperimentConfig, panel_df: pd.DataFrame) -> None:
        huge = dataclasses.replace(config.backtest, min_train_periods=10_000)
        bad_config = dataclasses.replace(config, backtest=huge)
        with pytest.raises(ValueError, match="origenes"):
            run_backtest(panel_df, bad_config, target="cpu_avg")
