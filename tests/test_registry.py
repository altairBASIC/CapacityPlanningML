"""
Tests del model registry (Fase 6.3).

Todos los tests usan un registry temporal (tmp_path) inyectado via
dataclasses.replace sobre la config, para no tocar models/ real.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.models import build_model
from src.registry import list_models, load_latest, load_model, register_model


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    """Config real pero con el registry apuntando a un directorio temporal."""
    base = ExperimentConfig.load()
    paths = dataclasses.replace(base.paths, models=tmp_path / "models")
    return dataclasses.replace(base, paths=paths)


@pytest.fixture
def fitted_model_and_data(config: ExperimentConfig):
    """Modelo ridge pequeño entrenado sobre datos triviales."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "system_id": rng.choice(["sys_a", "sys_b"], size=100),
            "cpu_avg_lag_1": rng.uniform(10, 90, size=100),
        }
    )
    y = pd.Series(X["cpu_avg_lag_1"] * 0.9)
    model = build_model("ridge", config)
    model.fit(X, y)
    return model, X


def _register(model, X, config: ExperimentConfig, **overrides) -> str:
    """Registra con metadata de prueba; data_hash fijo para no requerir CSV."""
    kwargs = dict(
        target="cpu_avg",
        model_name="ridge",
        feature_columns=list(X.columns),
        metrics={"mae": 1.23},
        config=config,
        data_hash="abc123",
    )
    kwargs.update(overrides)
    return register_model(model, **kwargs)


class TestRegisterModel:
    def test_creates_artifact_and_card(self, config, fitted_model_and_data) -> None:
        model, X = fitted_model_and_data
        version = _register(model, X, config)
        version_dir = config.paths.models / version
        assert (version_dir / "model.joblib").exists()
        assert (version_dir / "card.json").exists()

    def test_version_encodes_target_model_and_quantile(self, config, fitted_model_and_data) -> None:
        model, X = fitted_model_and_data
        version = _register(model, X, config, quantile=0.9)
        assert version.startswith("cpu_avg-ridge-p90-")

    def test_card_contains_required_metadata(self, config, fitted_model_and_data) -> None:
        model, X = fitted_model_and_data
        version = _register(model, X, config)
        _, card = load_model(version, config)
        for key in ("version", "target", "model_name", "quantile", "trained_at",
                    "feature_columns", "metrics", "data_hash", "random_seed", "library_versions"):
            assert key in card, f"falta '{key}' en la model card"
        assert card["metrics"]["mae"] == 1.23
        assert card["data_hash"] == "abc123"


class TestLoadModel:
    def test_roundtrip_predicts_identically(self, config, fitted_model_and_data) -> None:
        """El modelo cargado del registry predice exactamente igual que el original."""
        model, X = fitted_model_and_data
        version = _register(model, X, config)
        loaded, _ = load_model(version, config)
        assert np.allclose(model.predict(X), loaded.predict(X))

    def test_unknown_version_raises_with_available_list(self, config) -> None:
        with pytest.raises(FileNotFoundError, match="no encontrada"):
            load_model("cpu_avg-ridge-19700101T000000Z", config)


class TestListModels:
    def test_empty_registry_returns_empty_frame(self, config) -> None:
        result = list_models(config)
        assert result.empty
        assert "version" in result.columns

    def test_lists_all_registered(self, config, fitted_model_and_data) -> None:
        model, X = fitted_model_and_data
        _register(model, X, config)
        _register(model, X, config, target="mem_avg")
        result = list_models(config)
        assert len(result) == 2
        assert set(result["target"]) == {"cpu_avg", "mem_avg"}


class TestLoadLatest:
    def test_selects_matching_target_and_quantile(self, config, fitted_model_and_data) -> None:
        model, X = fitted_model_and_data
        _register(model, X, config)  # central
        _register(model, X, config, quantile=0.9, metrics={"pinball_loss": 0.5})
        _, central_card = load_latest(config, target="cpu_avg")
        _, p90_card = load_latest(config, target="cpu_avg", quantile=0.9)
        assert central_card["quantile"] is None
        assert p90_card["quantile"] == 0.9

    def test_raises_when_nothing_matches(self, config) -> None:
        with pytest.raises(FileNotFoundError, match="No hay modelos"):
            load_latest(config, target="cpu_avg")
