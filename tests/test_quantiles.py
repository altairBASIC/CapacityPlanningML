"""
Tests de la regresión cuantílica (Fase 6.1).

Cubre las tres piezas: construcción de modelos cuantílicos (models.py),
métricas de cuantiles (evaluation.py) y predicción por cuantiles con
corrección de cruce (inference.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.evaluation import empirical_coverage, pinball_loss
from src.features import build_feature_matrix, get_feature_columns
from src.inference import predict_quantiles
from src.models import build_model, build_quantile_models


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig.load()


@pytest.fixture
def feature_df(config: ExperimentConfig) -> pd.DataFrame:
    """Feature matrix pequeña real (2 sistemas, 120 días) con ruido heterocedástico."""
    dates = pd.date_range("2022-01-01", periods=120, freq="D")
    rng = np.random.default_rng(config.random_seed)
    frames = []
    for system_id in ("sys_a", "sys_b"):
        base = rng.uniform(30, 50)
        frames.append(
            pd.DataFrame(
                {
                    config.data.date_column: dates,
                    config.data.group_column: system_id,
                    "cpu_avg": base + rng.normal(0, 5, size=len(dates)),
                    "mem_avg": base + rng.normal(0, 5, size=len(dates)),
                }
            )
        )
    return build_feature_matrix(pd.concat(frames, ignore_index=True), config)


class TestBuildModelQuantile:
    def test_quantile_sets_objective_and_alpha(self, config: ExperimentConfig) -> None:
        model = build_model("lightgbm", config, quantile=0.9)
        regressor = model.named_steps["regressor"]
        assert regressor.objective == "quantile"
        assert regressor.alpha == 0.9

    def test_without_quantile_api_unchanged(self, config: ExperimentConfig) -> None:
        """La API existente no cambia: sin quantile, el objetivo es el de regresión normal."""
        model = build_model("lightgbm", config)
        assert model.named_steps["regressor"].objective is None  # default de LGBMRegressor

    def test_raises_for_non_lightgbm(self, config: ExperimentConfig) -> None:
        with pytest.raises(ValueError, match="lightgbm"):
            build_model("ridge", config, quantile=0.9)

    def test_raises_for_invalid_quantile(self, config: ExperimentConfig) -> None:
        with pytest.raises(ValueError, match="quantile"):
            build_model("lightgbm", config, quantile=1.5)

    def test_build_quantile_models_uses_config(self, config: ExperimentConfig) -> None:
        models = build_quantile_models(config)
        assert sorted(models) == sorted(config.model.quantiles)


class TestPinballLoss:
    def test_underestimation_costs_q(self) -> None:
        """Para q=0.9, quedarse 2 puntos corto cuesta 0.9*2."""
        loss = pinball_loss(np.array([10.0]), np.array([8.0]), quantile=0.9)
        assert loss == pytest.approx(0.9 * 2)

    def test_overestimation_costs_1_minus_q(self) -> None:
        """Para q=0.9, pasarse 2 puntos cuesta solo 0.1*2."""
        loss = pinball_loss(np.array([10.0]), np.array([12.0]), quantile=0.9)
        assert loss == pytest.approx(0.1 * 2)

    def test_perfect_prediction_is_zero(self) -> None:
        y = np.array([10.0, 20.0])
        assert pinball_loss(y, y, quantile=0.5) == 0.0

    def test_median_pinball_is_half_mae(self) -> None:
        """Para q=0.5 la pinball loss es exactamente MAE/2 (sanity check de la definición)."""
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 16.0, 33.0])
        mae = np.abs(y_true - y_pred).mean()
        assert pinball_loss(y_true, y_pred, quantile=0.5) == pytest.approx(mae / 2)


class TestEmpiricalCoverage:
    def test_all_inside_gives_one(self) -> None:
        y = np.array([5.0, 6.0, 7.0])
        assert empirical_coverage(y, y - 1, y + 1) == 1.0

    def test_none_inside_gives_zero(self) -> None:
        y = np.array([5.0, 6.0, 7.0])
        assert empirical_coverage(y, y + 1, y + 2) == 0.0

    def test_partial_coverage(self) -> None:
        y_true = np.array([1.0, 5.0, 10.0, 20.0])
        lower = np.array([0.0, 6.0, 8.0, 15.0])
        upper = np.array([2.0, 7.0, 12.0, 18.0])
        # dentro: 1.0 y 10.0; fuera: 5.0 (bajo lower) y 20.0 (sobre upper)
        assert empirical_coverage(y_true, lower, upper) == 0.5

    def test_boundary_counts_as_inside(self) -> None:
        y = np.array([5.0])
        assert empirical_coverage(y, np.array([5.0]), np.array([5.0])) == 1.0


class TestPredictQuantiles:
    @pytest.fixture
    def fitted_models(self, config: ExperimentConfig, feature_df: pd.DataFrame) -> dict:
        models = build_quantile_models(config)
        X = feature_df[get_feature_columns(feature_df, config)]
        for model in models.values():
            model.fit(X, feature_df["cpu_avg"])
        return models

    def test_columns_named_by_percentile(
        self, config: ExperimentConfig, feature_df: pd.DataFrame, fitted_models: dict
    ) -> None:
        preds = predict_quantiles(fitted_models, feature_df, config)
        assert list(preds.columns) == ["p10", "p50", "p90"]

    def test_rows_are_monotone_after_rearrangement(
        self, config: ExperimentConfig, feature_df: pd.DataFrame, fitted_models: dict
    ) -> None:
        """Nunca p10 > p50 ni p50 > p90 en ninguna fila (cruce corregido)."""
        preds = predict_quantiles(fitted_models, feature_df, config)
        assert (preds["p10"] <= preds["p50"]).all()
        assert (preds["p50"] <= preds["p90"]).all()

    def test_index_aligned_with_input(
        self, config: ExperimentConfig, feature_df: pd.DataFrame, fitted_models: dict
    ) -> None:
        subset = feature_df.iloc[5:15]
        preds = predict_quantiles(fitted_models, subset, config)
        assert preds.index.equals(subset.index)

    def test_band_is_wider_than_zero_on_noisy_data(
        self, config: ExperimentConfig, feature_df: pd.DataFrame, fitted_models: dict
    ) -> None:
        """Con datos ruidosos, el intervalo p10-p90 debe tener ancho positivo en promedio."""
        preds = predict_quantiles(fitted_models, feature_df, config)
        assert (preds["p90"] - preds["p10"]).mean() > 0
