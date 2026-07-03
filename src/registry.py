"""
Model registry mínimo: versionado de modelos en disco con model card en JSON.

Diseño (Fase 6.3): un directorio por versión bajo models/, sin base de datos
ni servicios externos. MLflow o similares se justifican con multiples equipos,
tracking de experimentos masivo o UI compartida; para versionar y auditar los
modelos de este proyecto, un directorio con convención + JSON cumple lo mismo
con cero dependencias nuevas (joblib ya viene con scikit-learn).

Estructura en disco:

    models/
      cpu_avg-lightgbm-20260703T153000Z/
        model.joblib        artefacto serializado (pipeline completo)
        card.json           model card: metadata para auditar y reproducir

La model card registra lo necesario para responder, meses despues, "¿qué es
exactamente este modelo y puedo confiar en el?": target, tipo de modelo,
cuantil (si aplica), fecha de entrenamiento, features usadas, métricas de
test, hash SHA-256 de los datos de entrenamiento y versiones de las librerias
criticas. El hash de datos permite detectar si el dataset cambió desde el
entrenamiento sin guardar el dataset.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import ExperimentConfig

_CARD_FILENAME = "card.json"
_MODEL_FILENAME = "model.joblib"


def compute_data_hash(csv_path: Path) -> str:
    """SHA-256 del archivo de datos crudos, para fijar con qué datos se entrenó."""
    digest = hashlib.sha256()
    with open(csv_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _library_versions() -> dict[str, str]:
    """Versiones de las librerias que afectan la compatibilidad del artefacto."""
    import lightgbm
    import numpy
    import sklearn

    return {
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
    }


def register_model(
    model: Pipeline,
    *,
    target: str,
    model_name: str,
    feature_columns: list[str],
    metrics: dict[str, float],
    config: ExperimentConfig,
    quantile: float | None = None,
    data_hash: str | None = None,
) -> str:
    """
    Guarda un modelo entrenado junto a su model card y devuelve la versión asignada.

    La versión es `{target}-{model_name}[-p{NN}]-{timestamp UTC}`: legible,
    ordenable cronológicamente y única en la práctica (dos entrenamientos en
    el mismo segundo no ocurren en este flujo; si ocurrieran, el registro
    falla explicitamente en vez de sobreescribir).

    Parámetros
    ----------
    model : Pipeline
        Modelo YA entrenado (de `src.models.build_model`).
    target : str
        Variable objetivo que predice ("cpu_avg" o "mem_avg").
    model_name : str
        Nombre del tipo de modelo ("lightgbm", "ridge", ...).
    feature_columns : list[str]
        Columnas de entrada esperadas, en orden. La API de serving las usa
        para validar requests.
    metrics : dict[str, float]
        Métricas de evaluación en test (MAE, pinball, cobertura, etc.).
    quantile : float | None
        Percentil si es un modelo cuantílico; None para el modelo central.
    data_hash : str | None
        SHA-256 de los datos de entrenamiento. Si es None se calcula del CSV
        crudo configurado.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    quantile_tag = f"-p{int(round(quantile * 100))}" if quantile is not None else ""
    version = f"{target}-{model_name}{quantile_tag}-{timestamp}"

    version_dir = config.paths.models / version
    if version_dir.exists():
        raise FileExistsError(f"La versión {version} ya existe en el registry.")
    version_dir.mkdir(parents=True)

    if data_hash is None:
        data_hash = compute_data_hash(config.paths.data_raw / config.data.raw_filename)

    card: dict[str, Any] = {
        "version": version,
        "target": target,
        "model_name": model_name,
        "quantile": quantile,
        "trained_at": timestamp,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "data_hash": data_hash,
        "random_seed": config.random_seed,
        "library_versions": _library_versions(),
    }

    joblib.dump(model, version_dir / _MODEL_FILENAME)
    with open(version_dir / _CARD_FILENAME, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2, ensure_ascii=False)

    return version


def list_models(config: ExperimentConfig) -> pd.DataFrame:
    """
    Lista las model cards del registry como DataFrame, más reciente primero.

    Devuelve un DataFrame vacío (con columnas) si el registry no tiene modelos,
    para que el llamador no necesite un caso especial.
    """
    cards = []
    models_dir = config.paths.models
    if models_dir.is_dir():
        for card_path in sorted(models_dir.glob(f"*/{_CARD_FILENAME}")):
            with open(card_path, encoding="utf-8") as f:
                cards.append(json.load(f))
    columns = ["version", "target", "model_name", "quantile", "trained_at", "metrics"]
    if not cards:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(cards)[columns]
        .sort_values("trained_at", ascending=False)
        .reset_index(drop=True)
    )


def load_model(version: str, config: ExperimentConfig) -> tuple[Pipeline, dict[str, Any]]:
    """
    Carga un modelo del registry por versión exacta; devuelve (modelo, card).
    """
    version_dir = config.paths.models / version
    if not (version_dir / _MODEL_FILENAME).exists():
        available = list_models(config)["version"].tolist()
        raise FileNotFoundError(
            f"Versión '{version}' no encontrada en el registry. Disponibles: {available}"
        )
    model = joblib.load(version_dir / _MODEL_FILENAME)
    with open(version_dir / _CARD_FILENAME, encoding="utf-8") as f:
        card = json.load(f)
    return model, card


def load_latest(
    config: ExperimentConfig, *, target: str, quantile: float | None = None
) -> tuple[Pipeline, dict[str, Any]]:
    """
    Carga el modelo más reciente para un target (y cuantil, si se pide).

    Es lo que usa la capa de serving: "dame el ultimo modelo de cpu_avg" sin
    conocer timestamps. `quantile=None` selecciona el modelo central.
    """
    cards = list_models(config)
    same_target = cards["target"] == target
    same_quantile = cards["quantile"].isna() if quantile is None else cards["quantile"] == quantile
    matching = cards[same_target & same_quantile]
    if matching.empty:
        raise FileNotFoundError(
            f"No hay modelos registrados para target={target}, quantile={quantile}. "
            "Entrena y registra primero con: python -m src.train"
        )
    return load_model(matching.iloc[0]["version"], config)
