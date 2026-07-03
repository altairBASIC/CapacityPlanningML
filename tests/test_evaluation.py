"""
Tests del módulo de evaluación.

Lo más importante que se verifica aquí es la propiedad temporal de los splits:
en todo fold y en el split train/test, TODAS las fechas de entrenamiento son
estrictamente anteriores a las de validación/test. Si esta propiedad se rompe,
las métricas del proyecto dejan de ser confiables (ver docstring de
src/evaluation.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.evaluation import (
    compute_metrics,
    temporal_cv_scores,
    temporal_cv_split,
    temporal_train_test_split,
)
from src.models import build_model

N_DAYS = 100
N_SYSTEMS = 3


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig.load()


@pytest.fixture
def panel_df(config: ExperimentConfig) -> pd.DataFrame:
    """Panel pequeño: 3 sistemas x 100 días, targets sintéticos simples."""
    dates = pd.date_range("2022-01-01", periods=N_DAYS, freq="D")
    frames = []
    for i in range(N_SYSTEMS):
        frames.append(
            pd.DataFrame(
                {
                    config.data.date_column: dates,
                    config.data.group_column: f"sys_{i}",
                    "cpu_avg": np.linspace(20 + i * 10, 40 + i * 10, N_DAYS),
                    "mem_avg": np.linspace(30 + i * 10, 50 + i * 10, N_DAYS),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestComputeMetrics:
    def test_perfect_prediction_gives_zero(self) -> None:
        y = np.array([10.0, 20.0, 30.0])
        metrics = compute_metrics(y, y)
        assert metrics["mae"] == 0.0
        assert metrics["rmse"] == 0.0
        assert metrics["mape"] == 0.0

    def test_known_values(self) -> None:
        y_true = np.array([10.0, 20.0])
        y_pred = np.array([12.0, 16.0])  # errores: 2 y 4
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["mae"] == pytest.approx(3.0)
        assert metrics["rmse"] == pytest.approx(np.sqrt((4 + 16) / 2))
        assert metrics["mape"] == pytest.approx((2 / 10 + 4 / 20) / 2 * 100)  # en %

    def test_returns_all_configured_metrics(self, config: ExperimentConfig) -> None:
        """Las métricas del YAML deben estar todas presentes en el resultado."""
        metrics = compute_metrics(np.array([1.0]), np.array([2.0]))
        for name in config.evaluation.metrics:
            assert name in metrics


class TestTemporalTrainTestSplit:
    def test_test_has_exactly_horizon_dates(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        train, test = temporal_train_test_split(panel_df, config)
        assert test[config.data.date_column].nunique() == config.model.test_horizon_days

    def test_all_train_dates_before_all_test_dates(
        self, panel_df: pd.DataFrame, config: ExperimentConfig
    ) -> None:
        train, test = temporal_train_test_split(panel_df, config)
        assert train[config.data.date_column].max() < test[config.data.date_column].min()

    def test_no_rows_lost(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        train, test = temporal_train_test_split(panel_df, config)
        assert len(train) + len(test) == len(panel_df)

    def test_raises_if_horizon_too_large(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        import dataclasses

        huge = dataclasses.replace(config.model, test_horizon_days=N_DAYS + 1)
        bad_config = dataclasses.replace(config, model=huge)
        with pytest.raises(ValueError, match="test_horizon_days"):
            temporal_train_test_split(panel_df, bad_config)


class TestTemporalCvSplit:
    def test_yields_n_splits_folds(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        folds = list(temporal_cv_split(panel_df[config.data.date_column], config.model.cv_n_splits))
        assert len(folds) == config.model.cv_n_splits

    def test_train_always_before_validation(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        """Propiedad central: nunca se valida con fechas que el fold ya vio en train."""
        dates = panel_df[config.data.date_column]
        for train_idx, val_idx in temporal_cv_split(dates, config.model.cv_n_splits):
            assert dates.iloc[train_idx].max() < dates.iloc[val_idx].min()

    def test_no_date_in_both_sides(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        """Una misma fecha (presente en varios sistemas) nunca queda repartida."""
        dates = panel_df[config.data.date_column]
        for train_idx, val_idx in temporal_cv_split(dates, config.model.cv_n_splits):
            train_dates = set(dates.iloc[train_idx])
            val_dates = set(dates.iloc[val_idx])
            assert train_dates.isdisjoint(val_dates)

    def test_training_window_grows(self, panel_df: pd.DataFrame, config: ExperimentConfig) -> None:
        """TimeSeriesSplit expande el train: cada fold entrena con más historia que el anterior."""
        dates = panel_df[config.data.date_column]
        sizes = [len(train_idx) for train_idx, _ in temporal_cv_split(dates, config.model.cv_n_splits)]
        assert sizes == sorted(sizes)


class TestTemporalCvScores:
    def test_returns_one_row_per_fold_with_metrics(
        self, panel_df: pd.DataFrame, config: ExperimentConfig
    ) -> None:
        X = panel_df[[config.data.group_column, "mem_avg"]]
        y = panel_df["cpu_avg"]
        scores = temporal_cv_scores(
            build_model("ridge", config), X, y, panel_df[config.data.date_column], config
        )
        assert len(scores) == config.model.cv_n_splits
        assert set(config.evaluation.metrics).issubset(scores.columns)
        assert scores.notna().all().all()
