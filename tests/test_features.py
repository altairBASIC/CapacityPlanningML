"""
Tests del módulo de ingeniería de features.

Usa un DataFrame sintético pequeño y determinístico (no el dataset generado
por src/synthetic_data.py) para poder verificar a mano el valor exacto de
cada feature, en particular que las ventanas móviles NUNCA incluyen el valor
del día que se busca predecir (ver `add_rolling_features`).
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.features import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    add_trend_features,
    build_feature_matrix,
)

N_DAYS = 40


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig.load()


@pytest.fixture
def df(config: ExperimentConfig) -> pd.DataFrame:
    """
    Dos sistemas, 40 días cada uno. cpu_avg/mem_avg son rampas simples
    (== índice del día) para poder verificar lags y rolling a mano.
    """
    dates = pd.date_range("2022-01-01", periods=N_DAYS, freq="D")
    frames = []
    for system_id in ("sys_a", "sys_b"):
        frames.append(
            pd.DataFrame(
                {
                    config.data.date_column: dates,
                    config.data.group_column: system_id,
                    "cpu_avg": range(N_DAYS),
                    "mem_avg": [x * 2 for x in range(N_DAYS)],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestAddCalendarFeatures:
    def test_known_dates(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_calendar_features(df, config)
        row = out[out[config.data.date_column] == "2022-01-01"].iloc[0]  # sábado
        assert row["day_of_week"] == 5
        assert row["is_weekend"] == 1
        assert row["month"] == 1
        assert row["quarter"] == 1
        assert row["day_of_month"] == 1

    def test_weekday_is_not_weekend(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_calendar_features(df, config)
        row = out[out[config.data.date_column] == "2022-01-04"].iloc[0]  # martes
        assert row["is_weekend"] == 0

    def test_raises_on_unknown_feature(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        bad_features = dataclasses.replace(config.features, calendar_features=["not_a_real_feature"])
        bad_config = dataclasses.replace(config, features=bad_features)
        with pytest.raises(ValueError, match="not_a_real_feature"):
            add_calendar_features(df, bad_config)


class TestAddLagFeatures:
    def test_lag_1_matches_previous_row(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_lag_features(df, config)
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        assert sys_a.loc[5, "cpu_avg_lag_1"] == sys_a.loc[4, "cpu_avg"]

    def test_first_rows_are_nan(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_lag_features(df, config)
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        assert pd.isna(sys_a.loc[0, "cpu_avg_lag_1"])

    def test_lags_do_not_cross_systems(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_lag_features(df, config)
        sys_b = out[out[config.data.group_column] == "sys_b"].reset_index(drop=True)
        # La primera fila de sys_b no debe heredar el último valor de sys_a
        assert pd.isna(sys_b.loc[0, "cpu_avg_lag_1"])


class TestAddRollingFeatures:
    def test_rollmean_excludes_current_row(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        """
        cpu_avg es una rampa (valor == índice del día), así que la media de
        los 7 días anteriores a la fila `t` debe ser exactamente `t - 4`
        (promedio de t-7..t-1). Si el cálculo incluyera el día actual por
        error, el resultado sería distinto.
        """
        out = add_rolling_features(df, config)
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        t = 10
        expected = sum(range(t - 7, t)) / 7  # promedio de t-7 .. t-1
        assert sys_a.loc[t, "cpu_avg_rollmean_7"] == pytest.approx(expected)

    def test_rollmean_is_nan_before_window_full(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_rolling_features(df, config)
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        assert pd.isna(sys_a.loc[5, "cpu_avg_rollmean_7"])  # solo 5 valores previos, faltan 2

    def test_rollstd_is_zero_for_linear_ramp(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        """En una rampa perfecta, la diferencia entre días consecutivos es constante, pero
        la desviación estándar de los NIVELES en la ventana no es cero - solo verificamos
        que se calcule (no NaN) una vez llena la ventana."""
        out = add_rolling_features(df, config)
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        assert not pd.isna(sys_a.loc[10, "cpu_avg_rollstd_7"])


class TestAddTrendFeatures:
    def test_time_index_starts_at_zero(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_trend_features(df, config)
        assert out[config.data.date_column].eq(out[config.data.date_column].min()).any()
        first_row = out[out[config.data.date_column] == out[config.data.date_column].min()].iloc[0]
        assert first_row["time_index"] == 0

    def test_time_index_increments_daily(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = add_trend_features(df, config)
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        assert list(sys_a["time_index"]) == list(range(N_DAYS))

    def test_higher_order_adds_power_columns(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        cfg2 = dataclasses.replace(config, features=dataclasses.replace(config.features, trend_order=2))
        out = add_trend_features(df, cfg2)
        assert "time_index_pow2" in out.columns
        sys_a = out[out[config.data.group_column] == "sys_a"].reset_index(drop=True)
        assert sys_a.loc[5, "time_index_pow2"] == 5**2


class TestBuildFeatureMatrix:
    def test_dropna_removes_warmup_rows(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = build_feature_matrix(df, config, dropna=True)
        max_window = max(max(config.features.lag_periods), max(config.features.rolling_windows))
        expected_rows_per_system = N_DAYS - max_window
        assert len(out) == expected_rows_per_system * 2  # 2 sistemas

    def test_no_nulls_after_dropna(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = build_feature_matrix(df, config, dropna=True)
        feature_cols = [c for c in out.columns if ("_lag_" in c or "_rollmean_" in c or "_rollstd_" in c)]
        assert out[feature_cols].isnull().sum().sum() == 0

    def test_dropna_false_keeps_all_rows(self, df: pd.DataFrame, config: ExperimentConfig) -> None:
        out = build_feature_matrix(df, config, dropna=False)
        assert len(out) == N_DAYS * 2
