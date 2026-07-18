"""
Tests de la política de alertas (Fase 8): histéresis + segmentación estructural.

Lo más importante que se verifica: (1) el flickering alrededor del umbral
genera UNA sola alerta (la razón de existir del módulo), (2) las transiciones
de estado entrada/salida/re-entrada, (3) los bordes exactos (== t_high activa,
== t_low NO desactiva, media móvil == umbral estructural clasifica
estructural), (4) la PRECEDENCIA de la segmentación (un sistema crónico con
predicción sobre t_high es estructural, no alarma), (5) sistemas
independientes y orden temporal respetado aunque el frame venga desordenado.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.alerting import (
    STATE_ALARM,
    STATE_NORMAL,
    STATE_STRUCTURAL,
    apply_alert_policy,
    apply_hysteresis,
    classify_states,
    hysteresis_states,
    rolling_structural_mean,
    suggest_structural_threshold,
)
from src.config import AlertingConfig, ExperimentConfig

T_HIGH, T_LOW = 95.0, 85.0
S_THRESHOLD = 90.0


class TestHysteresisStates:
    def test_flickering_produces_single_alert(self) -> None:
        """Oscilar entre t_low y t_high (el caso Alibaba: recurso crónico con
        ruido mayor que la distancia al umbral) emite UNA alerta, no una por
        período. Con umbral único serían 4 alertas."""
        values = [96.0, 90.0, 96.0, 90.0, 96.0]
        states, alerts = hysteresis_states(values, T_HIGH, T_LOW)
        assert alerts == [True, False, False, False, False]
        assert states == [STATE_ALARM] * 5

    def test_enter_exit_and_realert(self) -> None:
        """Salir por debajo de t_low rearma la política: un segundo cruce de
        t_high es una alerta nueva."""
        values = [50.0, 96.0, 90.0, 80.0, 96.0]
        states, alerts = hysteresis_states(values, T_HIGH, T_LOW)
        assert alerts == [False, True, False, False, True]
        assert states == [STATE_NORMAL, STATE_ALARM, STATE_ALARM, STATE_NORMAL, STATE_ALARM]

    def test_starts_already_saturated(self) -> None:
        """Serie que empieza sobre t_high: alerta en el primer período (no hay
        historia previa; el primer cruce observado es el primero)."""
        states, alerts = hysteresis_states([97.0, 96.0], T_HIGH, T_LOW)
        assert alerts == [True, False]
        assert states == [STATE_ALARM, STATE_ALARM]

    def test_never_crosses(self) -> None:
        values = [50.0, 80.0, 94.9, 60.0]
        states, alerts = hysteresis_states(values, T_HIGH, T_LOW)
        assert alerts == [False] * 4
        assert states == [STATE_NORMAL] * 4

    def test_dead_band_start_stays_normal(self) -> None:
        """Valores entre t_low y t_high sin haber cruzado t_high: la banda
        muerta no activa nada por sí sola."""
        states, alerts = hysteresis_states([90.0, 92.0, 88.0], T_HIGH, T_LOW)
        assert alerts == [False] * 3
        assert states == [STATE_NORMAL] * 3

    def test_boundary_semantics(self) -> None:
        """== t_high activa (coherente con `pred >= threshold` del backtest);
        == t_low NO desactiva (desactivar exige estrictamente < t_low)."""
        states, alerts = hysteresis_states([T_HIGH, T_LOW, T_LOW - 0.1], T_HIGH, T_LOW)
        assert alerts == [True, False, False]
        assert states == [STATE_ALARM, STATE_ALARM, STATE_NORMAL]

    def test_empty_series(self) -> None:
        assert hysteresis_states([], T_HIGH, T_LOW) == ([], [])

    @pytest.mark.parametrize("t_high,t_low", [(85.0, 95.0), (90.0, 90.0)])
    def test_invalid_thresholds_raise(self, t_high: float, t_low: float) -> None:
        with pytest.raises(ValueError, match="t_low"):
            hysteresis_states([50.0], t_high, t_low)


class TestClassifyStates:
    def test_three_categories_in_one_series(self) -> None:
        """Un sistema que pasa por las tres categorías: normal -> alarma ->
        estructural (la media móvil termina de subir) -> vuelve al pipeline."""
        values = [50.0, 96.0, 96.0, 96.0, 80.0]
        s_means = [40.0, 60.0, 91.0, 92.0, 85.0]
        states, alerts = classify_states(values, s_means, T_HIGH, T_LOW, S_THRESHOLD)
        assert states == [STATE_NORMAL, STATE_ALARM, STATE_STRUCTURAL, STATE_STRUCTURAL, STATE_NORMAL]
        assert alerts == [False, True, False, False, False]

    def test_structural_takes_precedence_over_alarm(self) -> None:
        """PRECEDENCIA: predicción sobre t_high pero media móvil sobre el
        umbral estructural -> remediación estructural, SIN alerta. El sistema
        crónico no pasa por la lógica predictiva."""
        values = [99.0, 99.0]
        s_means = [95.0, 95.0]
        states, alerts = classify_states(values, s_means, T_HIGH, T_LOW, S_THRESHOLD)
        assert states == [STATE_STRUCTURAL] * 2
        assert alerts == [False] * 2

    def test_structural_boundary_is_inclusive(self) -> None:
        """Media móvil EXACTAMENTE en el umbral estructural clasifica como
        estructural (>=, coherente con la activación de la histéresis)."""
        states, _ = classify_states([50.0], [S_THRESHOLD], T_HIGH, T_LOW, S_THRESHOLD)
        assert states == [STATE_STRUCTURAL]
        states, _ = classify_states([50.0], [S_THRESHOLD - 0.1], T_HIGH, T_LOW, S_THRESHOLD)
        assert states == [STATE_NORMAL]

    def test_exit_from_structural_rearms_hysteresis(self) -> None:
        """Al salir de remediación estructural el sistema re-entra al pipeline
        con la histéresis rearmada: predicción sobre t_high = alerta nueva."""
        values = [99.0, 99.0, 99.0]
        s_means = [95.0, 95.0, 80.0]
        states, alerts = classify_states(values, s_means, T_HIGH, T_LOW, S_THRESHOLD)
        assert states == [STATE_STRUCTURAL, STATE_STRUCTURAL, STATE_ALARM]
        assert alerts == [False, False, True]

    def test_nan_structural_mean_goes_through_hysteresis(self) -> None:
        """Ventana incompleta (media móvil NaN) nunca es estructural: la fila
        se evalúa con la histéresis normal."""
        values = [96.0, 96.0]
        s_means = [math.nan, math.nan]
        states, alerts = classify_states(values, s_means, T_HIGH, T_LOW, S_THRESHOLD)
        assert states == [STATE_ALARM, STATE_ALARM]
        assert alerts == [True, False]

    def test_all_nan_structural_equals_pure_hysteresis(self) -> None:
        values = [50.0, 96.0, 90.0, 80.0, 96.0]
        with_nan = classify_states(values, [math.nan] * 5, T_HIGH, T_LOW, S_THRESHOLD)
        assert with_nan == hysteresis_states(values, T_HIGH, T_LOW)


class TestRollingStructuralMean:
    def test_requires_full_window(self) -> None:
        values = pd.Series([90.0, 90.0, 90.0, 90.0])
        result = rolling_structural_mean(values, window=3)
        assert result.iloc[:2].isna().all()
        assert result.iloc[2] == pytest.approx(90.0)

    def test_hand_computed(self) -> None:
        values = pd.Series([80.0, 90.0, 100.0])
        result = rolling_structural_mean(values, window=3)
        assert result.iloc[2] == pytest.approx(90.0)


class TestSuggestStructuralThreshold:
    def test_percentile_of_cluster_ignoring_nan(self) -> None:
        means = pd.Series([math.nan, 50.0, 60.0, 70.0, 80.0, 90.0])
        assert suggest_structural_threshold(means, quantile=1.0) == pytest.approx(90.0)
        assert suggest_structural_threshold(means, quantile=0.5) == pytest.approx(70.0)


class TestApplyAlertPolicy:
    @pytest.fixture()
    def decisions(self) -> pd.DataFrame:
        """Tres sistemas: crónico-estructural, con flickering y sano."""
        rows = []
        for pos, (pred, s_mean) in enumerate(
            [(99.0, 95.0), (99.0, 95.0), (99.0, 95.0), (99.0, 95.0)]
        ):
            rows.append(
                {"origin_pos": pos, "system_id": "sys_structural", "predicted_max": pred, "structural_mean": s_mean}
            )
        for pos, (pred, s_mean) in enumerate(
            [(96.0, 60.0), (90.0, 60.0), (96.0, 60.0), (90.0, 60.0)]
        ):
            rows.append(
                {"origin_pos": pos, "system_id": "sys_chronic", "predicted_max": pred, "structural_mean": s_mean}
            )
        for pos, (pred, s_mean) in enumerate(
            [(40.0, 41.0), (42.0, 41.0), (41.0, 41.0), (43.0, 41.0)]
        ):
            rows.append(
                {"origin_pos": pos, "system_id": "sys_healthy", "predicted_max": pred, "structural_mean": s_mean}
            )
        df = pd.DataFrame(rows)
        df["alert"] = df["predicted_max"] >= T_HIGH  # política de umbral único
        return df

    def test_three_categories_across_systems(self, decisions: pd.DataFrame) -> None:
        result = apply_alert_policy(decisions, T_HIGH, T_LOW, S_THRESHOLD)
        by_system = result.groupby("system_id")["alert_state"]
        assert (by_system.get_group("sys_structural") == STATE_STRUCTURAL).all()
        assert (by_system.get_group("sys_chronic") == STATE_ALARM).all()
        assert (by_system.get_group("sys_healthy") == STATE_NORMAL).all()

    def test_structural_system_emits_no_alerts(self, decisions: pd.DataFrame) -> None:
        """El sistema estructural superaría t_high por predicción (99 > 95)
        pero NO pasa por la lógica de alertas: precedencia de la segmentación."""
        result = apply_alert_policy(decisions, T_HIGH, T_LOW, S_THRESHOLD)
        structural = result[result["system_id"] == "sys_structural"]
        assert not structural["alert_hysteresis"].any()

    def test_states_are_independent_per_system(self, decisions: pd.DataFrame) -> None:
        result = apply_alert_policy(decisions, T_HIGH, T_LOW, S_THRESHOLD)
        chronic = result[result["system_id"] == "sys_chronic"]
        assert chronic["alert_hysteresis"].sum() == 1  # flickering -> una alerta

    def test_unsorted_input_and_original_order_preserved(self, decisions: pd.DataFrame) -> None:
        shuffled = decisions.sample(frac=1.0, random_state=0)
        result = apply_alert_policy(shuffled, T_HIGH, T_LOW, S_THRESHOLD)
        assert list(result.index) == list(shuffled.index)
        first_chronic = result[
            (result["system_id"] == "sys_chronic") & (result["origin_pos"] == 0)
        ]
        assert first_chronic["alert_hysteresis"].item() is True

    def test_none_threshold_disables_segmentation(self, decisions: pd.DataFrame) -> None:
        """structural_threshold=None = histéresis pura: el sistema 'estructural'
        se comporta como uno saturado normal (una alerta al inicio)."""
        result = apply_alert_policy(decisions, T_HIGH, T_LOW, structural_threshold=None)
        structural = result[result["system_id"] == "sys_structural"]
        assert structural["alert_hysteresis"].sum() == 1
        assert (structural["alert_state"] == STATE_ALARM).all()

    def test_apply_hysteresis_matches_policy_without_segmentation(
        self, decisions: pd.DataFrame
    ) -> None:
        via_policy = apply_alert_policy(decisions, T_HIGH, T_LOW, structural_threshold=None)
        via_hysteresis = apply_hysteresis(decisions, T_HIGH, T_LOW)
        pd.testing.assert_frame_equal(via_policy, via_hysteresis)

    def test_never_more_alerts_than_single_threshold(self, decisions: pd.DataFrame) -> None:
        """Con t_high == umbral único, la política completa solo puede QUITAR
        alertas: toda alerta de histéresis es también alerta de umbral único."""
        result = apply_alert_policy(decisions, T_HIGH, T_LOW, S_THRESHOLD)
        assert (result["alert_hysteresis"] & ~result["alert"]).sum() == 0

    def test_original_alert_column_untouched(self, decisions: pd.DataFrame) -> None:
        result = apply_alert_policy(decisions, T_HIGH, T_LOW, S_THRESHOLD)
        pd.testing.assert_series_equal(result["alert"], decisions["alert"])


class TestAlertingConfig:
    def test_t_high_mirrors_saturation_threshold(self) -> None:
        """Una sola fuente de verdad: la histéresis activa donde el backtest
        mide saturación, por construcción."""
        config = ExperimentConfig.load()
        assert config.alerting.t_high == config.inference.saturation_threshold
        assert config.alerting.t_low < config.alerting.t_high

    def test_alibaba_config_coherent(self) -> None:
        config = ExperimentConfig.load("experiment_alibaba.yaml")
        assert config.alerting.t_high == config.inference.saturation_threshold == 95.0
        # ventana estructural <= historia mínima: todos los orígenes del
        # backtest tienen media móvil completa
        assert config.alerting.structural_window_periods <= config.backtest.min_train_periods

    def test_structural_params_loaded(self) -> None:
        config = ExperimentConfig.load()
        assert config.alerting.structural_threshold == 90.0
        assert config.alerting.structural_window_periods == 30

    def test_invalid_gap_raises(self) -> None:
        with pytest.raises(ValueError, match="t_low"):
            AlertingConfig(
                t_high=85.0, t_low=95.0, structural_threshold=90.0, structural_window_periods=30
            )

    def test_invalid_window_raises(self) -> None:
        with pytest.raises(ValueError, match="structural_window_periods"):
            AlertingConfig(
                t_high=95.0, t_low=85.0, structural_threshold=90.0, structural_window_periods=0
            )
