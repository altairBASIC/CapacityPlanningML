"""
Tests del generador de datos sintéticos.

Se testean por separado:
  1. Cada componente aditivo (tendencia, estacionalidad semanal/mensual,
     calendario de eventos), de forma aislada y con entradas controladas.
  2. El pipeline completo (`generate_dataset`): esquema, reproducibilidad,
     rango de valores y tamaño.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.synthetic_data import (
    _apply_event_schedule,
    _generate_event_schedule,
    _generate_monthly_seasonality,
    _generate_noise,
    _generate_trend,
    _generate_weekly_seasonality,
    generate_dataset,
)


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig.load()


class TestTrendComponent:
    """La tendencia debe ser exactamente lineal en el índice temporal."""

    def test_zero_slope_is_flat(self) -> None:
        t = np.arange(100)
        assert np.all(_generate_trend(t, slope=0.0) == 0.0)

    def test_positive_slope_increases(self) -> None:
        t = np.arange(100)
        trend = _generate_trend(t, slope=0.02)
        assert trend[-1] > trend[0]
        assert np.isclose(trend[-1] - trend[0], 0.02 * 99)

    def test_negative_slope_decreases(self) -> None:
        t = np.arange(100)
        trend = _generate_trend(t, slope=-0.02)
        assert trend[-1] < trend[0]


class TestWeeklySeasonality:
    """La oscilación debe repetirse con período 7 días y respetar la amplitud."""

    def test_amplitude_bounds(self) -> None:
        dates = pd.date_range("2022-01-01", periods=365, freq="D")
        signal = _generate_weekly_seasonality(dates, amplitude=6.0, phase=0.0)
        assert signal.max() <= 6.0 + 1e-9
        assert signal.min() >= -6.0 - 1e-9

    def test_repeats_every_7_days(self) -> None:
        dates = pd.date_range("2022-01-01", periods=21, freq="D")
        signal = _generate_weekly_seasonality(dates, amplitude=6.0, phase=0.5)
        assert np.allclose(signal[0:7], signal[7:14])
        assert np.allclose(signal[0:7], signal[14:21])

    def test_zero_amplitude_is_flat(self) -> None:
        dates = pd.date_range("2022-01-01", periods=30, freq="D")
        signal = _generate_weekly_seasonality(dates, amplitude=0.0, phase=0.0)
        assert np.all(signal == 0.0)


class TestMonthlySeasonality:
    """La oscilación debe repetirse con período ~30 días."""

    def test_repeats_every_30_days(self) -> None:
        t = np.arange(90)
        signal = _generate_monthly_seasonality(t, amplitude=4.0, phase=0.3)
        assert np.allclose(signal[0:30], signal[30:60])

    def test_amplitude_bounds(self) -> None:
        t = np.arange(365)
        signal = _generate_monthly_seasonality(t, amplitude=4.0, phase=0.0)
        assert signal.max() <= 4.0 + 1e-9
        assert signal.min() >= -4.0 - 1e-9


class TestNoise:
    def test_reproducible_with_same_seed(self) -> None:
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        assert np.array_equal(_generate_noise(100, 3.0, rng1), _generate_noise(100, 3.0, rng2))

    def test_zero_std_is_flat(self) -> None:
        rng = np.random.default_rng(42)
        assert np.all(_generate_noise(50, 0.0, rng) == 0.0)


class TestSaturationEvents:
    """Los eventos no deben solaparse y deben respetar el rango de duración configurado."""

    def test_no_overlapping_events(self) -> None:
        rng = np.random.default_rng(0)
        schedule = _generate_event_schedule(n_days=1000, avg_events=20, duration_range=(2, 5), rng=rng)
        occupied = np.zeros(1000, dtype=bool)
        for start, duration in schedule:
            assert not occupied[start : start + duration].any(), "eventos solapados"
            occupied[start : start + duration] = True

    def test_durations_within_range(self) -> None:
        rng = np.random.default_rng(0)
        schedule = _generate_event_schedule(n_days=1000, avg_events=20, duration_range=(2, 5), rng=rng)
        for _, duration in schedule:
            assert 2 <= duration <= 5

    def test_zero_avg_events_gives_empty_schedule(self) -> None:
        rng = np.random.default_rng(0)
        schedule = _generate_event_schedule(n_days=1000, avg_events=0, duration_range=(2, 5), rng=rng)
        assert schedule == []

    def test_applied_signal_is_zero_outside_events(self) -> None:
        rng = np.random.default_rng(0)
        schedule = [(10, 3), (50, 4)]
        signal = _apply_event_schedule(n_days=100, schedule=schedule, magnitude_range=(25.0, 45.0), rng=rng)
        assert signal[0] == 0.0
        assert signal[20] == 0.0
        assert signal[99] == 0.0

    def test_applied_signal_peaks_within_magnitude_range(self) -> None:
        rng = np.random.default_rng(0)
        schedule = [(10, 4)]
        signal = _apply_event_schedule(n_days=50, schedule=schedule, magnitude_range=(25.0, 45.0), rng=rng)
        assert 0.0 < signal[10:14].max() <= 45.0 + 1e-9


class TestGenerateDataset:
    """Tests de integración sobre el dataset completo."""

    def test_schema(self, config: ExperimentConfig) -> None:
        df = generate_dataset(config)
        expected = {config.data.date_column, config.data.group_column, "cpu_avg", "mem_avg"}
        assert expected.issubset(df.columns)

    def test_row_count(self, config: ExperimentConfig) -> None:
        df = generate_dataset(config)
        assert len(df) == config.synthetic_data.n_systems * config.synthetic_data.n_days

    def test_n_systems(self, config: ExperimentConfig) -> None:
        df = generate_dataset(config)
        assert df[config.data.group_column].nunique() == config.synthetic_data.n_systems

    def test_values_within_bounds(self, config: ExperimentConfig) -> None:
        df = generate_dataset(config)
        for col in ("cpu_avg", "mem_avg"):
            assert df[col].min() >= config.synthetic_data.value_min
            assert df[col].max() <= config.synthetic_data.value_max

    def test_no_nulls(self, config: ExperimentConfig) -> None:
        df = generate_dataset(config)
        assert df.isnull().sum().sum() == 0

    def test_reproducible_with_same_seed(self, config: ExperimentConfig) -> None:
        df1 = generate_dataset(config)
        df2 = generate_dataset(config)
        pd.testing.assert_frame_equal(df1, df2)

    def test_sorted_by_system_and_date(self, config: ExperimentConfig) -> None:
        df = generate_dataset(config)
        for _, group in df.groupby(config.data.group_column):
            assert group[config.data.date_column].is_monotonic_increasing
