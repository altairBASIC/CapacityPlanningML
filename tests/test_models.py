"""
Tests del módulo de modelos.

Verifica que la factory `build_model` produce, para los cuatro modelos, un
Pipeline intercambiable: mismo fit/predict, hiperparámetros tomados del YAML
y preprocesamiento correcto (one-hot de system_id, escalado donde corresponde).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.models import MODEL_NAMES, build_model


@pytest.fixture
def config() -> ExperimentConfig:
    return ExperimentConfig.load()


@pytest.fixture
def small_xy() -> tuple[pd.DataFrame, pd.Series]:
    """X pequeña pero realista: una categórica (system_id) y varias numéricas."""
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(
        {
            "system_id": rng.choice(["sys_a", "sys_b", "sys_c"], size=n),
            "cpu_avg_lag_1": rng.uniform(10, 90, size=n),
            "cpu_avg_rollmean_7": rng.uniform(10, 90, size=n),
            "day_of_week": rng.integers(0, 7, size=n),
            "time_index": np.arange(n),
        }
    )
    y = pd.Series(X["cpu_avg_lag_1"] * 0.8 + rng.normal(0, 2, size=n))
    return X, y


class TestBuildModel:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_fit_predict_uniform_api(
        self, name: str, config: ExperimentConfig, small_xy: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Los cuatro modelos deben poder entrenarse y predecir con la misma llamada."""
        X, y = small_xy
        model = build_model(name, config)
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)
        assert np.isfinite(preds).all()

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_handles_unseen_system(
        self, name: str, config: ExperimentConfig, small_xy: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Un system_id nunca visto en entrenamiento no debe romper la predicción."""
        X, y = small_xy
        model = build_model(name, config)
        model.fit(X, y)
        X_new = X.head(5).copy()
        X_new["system_id"] = "sys_nuevo"
        preds = model.predict(X_new)
        assert np.isfinite(preds).all()

    def test_raises_on_unknown_model(self, config: ExperimentConfig) -> None:
        with pytest.raises(ValueError, match="desconocido"):
            build_model("xgboost", config)

    def test_params_come_from_config(self, config: ExperimentConfig) -> None:
        """Los hiperparámetros del YAML deben llegar al estimador, no valores hardcodeados."""
        ridge = build_model("ridge", config)
        assert ridge.named_steps["regressor"].alpha == config.model.params.ridge["alpha"]

        rf = build_model("random_forest", config)
        assert rf.named_steps["regressor"].n_estimators == config.model.params.random_forest["n_estimators"]
        assert rf.named_steps["regressor"].random_state == config.model.random_seed

    def test_scaling_only_for_ridge_and_svr(self, config: ExperimentConfig) -> None:
        """Ridge/SVR escalan numéricas; los árboles no lo necesitan (passthrough)."""
        from sklearn.preprocessing import StandardScaler

        def numeric_transformer(model_name: str) -> object:
            pre = build_model(model_name, config).named_steps["preprocessor"]
            return {name: trans for name, trans, _ in pre.transformers}["numeric"]

        for name in ("ridge", "svr"):
            assert isinstance(numeric_transformer(name), StandardScaler)
        for name in ("random_forest", "lightgbm"):
            assert numeric_transformer(name) == "passthrough"

    def test_deterministic_with_seed(
        self, config: ExperimentConfig, small_xy: tuple[pd.DataFrame, pd.Series]
    ) -> None:
        """Con la misma semilla, dos entrenamientos dan predicciones idénticas."""
        X, y = small_xy
        preds = []
        for _ in range(2):
            model = build_model("random_forest", config)
            model.fit(X, y)
            preds.append(model.predict(X))
        # allclose y no array_equal: con n_jobs=-1 la agregación paralela de
        # árboles suma flotantes en orden no determinístico (~1e-15 de ruido).
        assert np.allclose(preds[0], preds[1], atol=1e-9)
