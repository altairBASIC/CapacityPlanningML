"""
Tests de la capa de inferencia.

El requisito central de la Fase 4: las versiones vectorizadas (broadcasting /
forma cerrada) deben dar EXACTAMENTE el mismo resultado que una implementación
naive de referencia con loops explícitos. La naive es trivialmente correcta de
leer; si ambas coinciden, la vectorizada hereda esa confianza.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.features import build_feature_matrix, get_feature_columns
from src.inference import months_to_threshold, predict_batch, simulate_growth
from src.models import build_model

# ------------------------------------------------------------------
# Implementaciones naive de referencia (loops explícitos, sin numpy)
# ------------------------------------------------------------------


def naive_simulate_growth(
    base_usage: pd.Series, growth_rates: list[float], n_months: int, value_max: float = 100.0
) -> pd.DataFrame:
    """Crecimiento compuesto aplicado mes a mes, celda por celda (referencia)."""
    rows = []
    for system_id, base in base_usage.items():
        for rate in growth_rates:
            usage = base
            for month in range(1, n_months + 1):
                usage = usage * (1.0 + rate)  # recursión mes a mes
                rows.append(
                    {
                        "system_id": system_id,
                        "growth_rate": rate,
                        "month": month,
                        "projected_usage": min(usage, value_max),
                    }
                )
    return pd.DataFrame(rows)


def naive_months_to_threshold(
    base_usage: pd.Series, growth_rates: list[float], threshold: float
) -> pd.DataFrame:
    """Cuenta mes a mes hasta cruzar el umbral (referencia)."""
    rows = []
    for system_id, base in base_usage.items():
        for rate in growth_rates:
            if base >= threshold:
                months: float = 0.0
            elif rate <= 0:
                months = math.nan
            else:
                usage = base
                months = 0.0
                while usage < threshold:
                    usage = usage * (1.0 + rate)
                    months += 1
            rows.append({"system_id": system_id, "growth_rate": rate, "months_to_threshold": months})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig.load()


@pytest.fixture
def base_usage() -> pd.Series:
    """Usos base variados: bajo, medio, alto y ya saturado."""
    return pd.Series(
        [12.5, 47.3, 68.0, 95.0],
        index=["sys_low", "sys_mid", "sys_high", "sys_saturated"],
    )


# ------------------------------------------------------------------
# Tests de equivalencia vectorizado == naive
# ------------------------------------------------------------------


class TestSimulateGrowthEquivalence:
    def test_matches_naive_reference(self, base_usage: pd.Series) -> None:
        rates = [0.05, 0.10, 0.20]
        vectorized = simulate_growth(base_usage, rates, n_months=12)
        naive = naive_simulate_growth(base_usage, rates, n_months=12)
        # mismo orden (sistema, tasa, mes) por construcción en ambas
        pd.testing.assert_frame_equal(vectorized, naive, check_exact=False, rtol=1e-12)

    def test_matches_naive_with_zero_and_negative_rates(self, base_usage: pd.Series) -> None:
        rates = [-0.05, 0.0, 0.15]
        vectorized = simulate_growth(base_usage, rates, n_months=6)
        naive = naive_simulate_growth(base_usage, rates, n_months=6)
        pd.testing.assert_frame_equal(vectorized, naive, check_exact=False, rtol=1e-12)

    def test_clips_at_value_max(self, base_usage: pd.Series) -> None:
        result = simulate_growth(base_usage, [0.5], n_months=24)
        assert result["projected_usage"].max() <= 100.0

    def test_month_1_is_single_growth_step(self, base_usage: pd.Series) -> None:
        result = simulate_growth(base_usage, [0.10], n_months=3)
        first = result[(result["system_id"] == "sys_mid") & (result["month"] == 1)]
        assert first["projected_usage"].iloc[0] == pytest.approx(47.3 * 1.10)

    def test_shape_is_systems_x_rates_x_months(self, base_usage: pd.Series) -> None:
        result = simulate_growth(base_usage, [0.05, 0.10], n_months=12)
        assert len(result) == len(base_usage) * 2 * 12


class TestMonthsToThresholdEquivalence:
    def test_matches_naive_reference(self, base_usage: pd.Series) -> None:
        rates = [0.02, 0.05, 0.10, 0.20]
        vectorized = months_to_threshold(base_usage, rates, threshold=90.0)
        naive = naive_months_to_threshold(base_usage, rates, threshold=90.0)
        pd.testing.assert_frame_equal(vectorized, naive, check_exact=False, rtol=1e-12)

    def test_already_saturated_gives_zero(self, base_usage: pd.Series) -> None:
        result = months_to_threshold(base_usage, [0.05], threshold=90.0)
        saturated = result[result["system_id"] == "sys_saturated"]
        assert saturated["months_to_threshold"].iloc[0] == 0.0

    def test_non_positive_rate_gives_nan(self, base_usage: pd.Series) -> None:
        result = months_to_threshold(base_usage, [0.0, -0.05], threshold=90.0)
        not_saturated = result[result["system_id"] != "sys_saturated"]
        assert not_saturated["months_to_threshold"].isna().all()

    def test_projection_at_result_crosses_threshold(self, base_usage: pd.Series) -> None:
        """Coherencia entre ambas funciones: proyectar exactamente t meses cruza el umbral y t-1 no."""
        threshold, rate = 90.0, 0.10
        result = months_to_threshold(base_usage, [rate], threshold)
        for _, row in result.iterrows():
            t = row["months_to_threshold"]
            base = base_usage[row["system_id"]]
            if t > 0:
                assert base * (1 + rate) ** t >= threshold
                assert base * (1 + rate) ** (t - 1) < threshold


# ------------------------------------------------------------------
# Tests de predicción batch
# ------------------------------------------------------------------


@pytest.fixture
def small_feature_df(config: ExperimentConfig) -> pd.DataFrame:
    """Feature matrix pequeña real (2 sistemas, 60 días) para probar predict_batch."""
    dates = pd.date_range("2022-01-01", periods=60, freq="D")
    rng = np.random.default_rng(config.random_seed)
    frames = []
    for system_id in ("sys_a", "sys_b"):
        frames.append(
            pd.DataFrame(
                {
                    config.data.date_column: dates,
                    config.data.group_column: system_id,
                    "cpu_avg": rng.uniform(20, 80, size=len(dates)),
                    "mem_avg": rng.uniform(20, 80, size=len(dates)),
                }
            )
        )
    return build_feature_matrix(pd.concat(frames, ignore_index=True), config)


class TestPredictBatch:
    def test_single_call_matches_row_by_row_loop(
        self, config: ExperimentConfig, small_feature_df: pd.DataFrame
    ) -> None:
        """La llamada batch debe dar lo mismo que predecir fila por fila (naive)."""
        model = build_model("ridge", config)
        feature_cols = get_feature_columns(small_feature_df, config)
        model.fit(small_feature_df[feature_cols], small_feature_df["cpu_avg"])

        batch = predict_batch(model, small_feature_df, config)
        naive = [
            float(model.predict(small_feature_df[feature_cols].iloc[[i]])[0])
            for i in range(len(small_feature_df))
        ]
        assert np.allclose(batch.to_numpy(), naive)

    def test_preserves_index_alignment(
        self, config: ExperimentConfig, small_feature_df: pd.DataFrame
    ) -> None:
        model = build_model("ridge", config)
        feature_cols = get_feature_columns(small_feature_df, config)
        model.fit(small_feature_df[feature_cols], small_feature_df["cpu_avg"])

        subset = small_feature_df.iloc[10:20]
        preds = predict_batch(model, subset, config)
        assert preds.index.equals(subset.index)
