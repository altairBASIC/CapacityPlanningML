"""
Tests de la API de serving (Fase 6.2).

La app se construye con `create_app` sobre un registry TEMPORAL poblado con
modelos pequeños entrenados aquí mismo: los tests no dependen de que exista
models/ real ni de un entrenamiento previo.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import ExperimentConfig
from src.features import build_feature_matrix, get_feature_columns
from src.models import build_model, build_quantile_models
from src.registry import register_model


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> ExperimentConfig:
    base = ExperimentConfig.load()
    paths = dataclasses.replace(base.paths, models=tmp_path_factory.mktemp("registry"))
    return dataclasses.replace(base, paths=paths)


@pytest.fixture(scope="module")
def feature_df(config: ExperimentConfig) -> pd.DataFrame:
    """Feature matrix pequeña (2 sistemas, 90 días) para entrenar y como payload."""
    dates = pd.date_range("2022-01-01", periods=90, freq="D")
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


@pytest.fixture(scope="module")
def client(config: ExperimentConfig, feature_df: pd.DataFrame) -> TestClient:
    """Registra modelos (central + cuantiles) por target y levanta la app."""
    feature_cols = get_feature_columns(feature_df, config)
    X = feature_df[feature_cols]
    for target in config.data.target_columns:
        y = feature_df[target]
        model = build_model("lightgbm", config)
        model.fit(X, y)
        register_model(
            model, target=target, model_name="lightgbm", feature_columns=feature_cols,
            metrics={"mae": 0.0}, config=config, data_hash="test",
        )
        for q, q_model in build_quantile_models(config).items():
            q_model.fit(X, y)
            register_model(
                q_model, target=target, model_name="lightgbm", feature_columns=feature_cols,
                metrics={}, config=config, quantile=q, data_hash="test",
            )
    return TestClient(create_app(config))


@pytest.fixture
def valid_records(config: ExperimentConfig, feature_df: pd.DataFrame) -> list[dict]:
    feature_cols = get_feature_columns(feature_df, config)
    return feature_df[feature_cols].head(3).to_dict(orient="records")


class TestHealth:
    def test_returns_ok_and_model_versions(self, client: TestClient, config: ExperimentConfig) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        for target in config.data.target_columns:
            assert target in body["models"]
            assert body["models"][target].startswith(f"{target}-lightgbm-")


class TestPredict:
    def test_response_schema(self, client: TestClient, valid_records: list[dict]) -> None:
        response = client.post("/predict", json={"target": "cpu_avg", "records": valid_records})
        assert response.status_code == 200
        body = response.json()
        assert body["target"] == "cpu_avg"
        assert body["model_version"].startswith("cpu_avg-lightgbm-")
        assert len(body["predictions"]) == len(valid_records)
        for row in body["predictions"]:
            assert set(row) == {"mean", "p10", "p50", "p90"}
            assert row["p10"] <= row["p50"] <= row["p90"]

    def test_default_target_is_cpu(self, client: TestClient, valid_records: list[dict]) -> None:
        response = client.post("/predict", json={"records": valid_records})
        assert response.status_code == 200
        assert response.json()["target"] == "cpu_avg"

    def test_unknown_target_is_400(self, client: TestClient, valid_records: list[dict]) -> None:
        response = client.post("/predict", json={"target": "disk_avg", "records": valid_records})
        assert response.status_code == 400
        assert "disk_avg" in response.json()["detail"]

    def test_missing_features_is_422(self, client: TestClient, valid_records: list[dict]) -> None:
        incomplete = [{"system_id": "sys_a", "day_of_week": 3}]
        response = client.post("/predict", json={"records": incomplete})
        assert response.status_code == 422
        assert "faltan features" in response.json()["detail"]

    def test_empty_records_rejected(self, client: TestClient) -> None:
        response = client.post("/predict", json={"records": []})
        assert response.status_code == 422  # validacion de pydantic (min_length=1)
