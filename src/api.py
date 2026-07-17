"""
API de serving (Fase 6.2): predicciones con incertidumbre sobre HTTP.

Alcance deliberadamente mínimo: dos endpoints y nada más. Sin auth, sin rate
limiting, sin metrics endpoint - eso es scope de un despliegue de producción
real (y en OpenShift buena parte lo resuelve la plataforma), no de este
proyecto.

Endpoints:
- GET  /health: liveness + qué modelos hay cargados. Es lo que un
  readinessProbe de Kubernetes/OpenShift consultaría.
- POST /predict: recibe filas de features y responde, por fila, la predicción
  central (mean) y los cuantiles (p10/p50/p90).

Diseño:
- Los modelos se cargan UNA vez al construir la app (patrón factory
  `create_app`), desde el model registry (src/registry.py): la API siempre
  sirve la ultima versión registrada y expone en /health qué versión es.
- `create_app(config)` en vez de un app global con estado: permite testear
  con un registry temporal y arrancar múltiples instancias con configs
  distintas sin variables globales.
- El payload trae las features ya construidas (mismas columnas que
  `get_feature_columns`). La construcción de features requiere historia (lags
  de hasta 28 días); mantener ese estado dentro del servicio lo convertiría
  en una base de datos. En el sistema completo (arquitectura/arquitectura.md) ese
  rol lo cumple un feature store; aquí el contrato es explícito: features
  entran, predicciones salen.

Ejecución local:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ExperimentConfig
from src.inference import predict_quantiles
from src.registry import load_latest

logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    """Filas de features para predecir. Cada record es {columna: valor}."""

    target: str = Field(default="cpu_avg", description="Variable objetivo a predecir")
    records: list[dict[str, Any]] = Field(min_length=1, description="Filas de features")


class PredictionRow(BaseModel):
    """Predicción de una fila: escenario central y cuantiles."""

    mean: float
    p10: float
    p50: float
    p90: float


class PredictResponse(BaseModel):
    target: str
    model_version: str
    predictions: list[PredictionRow]


def _load_models(config: ExperimentConfig) -> dict[str, dict[str, Any]]:
    """
    Carga desde el registry el modelo central y los cuantílicos por target.

    Estructura: {target: {"mean": model, "quantiles": {q: model},
    "card": card_del_central}}. Falla al arrancar (no al primer request) si el
    registry está vacío: un serving sin modelo no debe reportarse sano.
    """
    loaded: dict[str, dict[str, Any]] = {}
    for target in config.data.target_columns:
        mean_model, card = load_latest(config, target=target)
        quantile_models = {
            q: load_latest(config, target=target, quantile=q)[0]
            for q in config.model.quantiles
        }
        loaded[target] = {"mean": mean_model, "quantiles": quantile_models, "card": card}
        logger.info("Cargado %s para serving", card["version"])
    return loaded


def create_app(config: ExperimentConfig | None = None) -> FastAPI:
    """Construye la aplicación con los modelos ya cargados desde el registry."""
    config = config or ExperimentConfig.load()
    models = _load_models(config)

    app = FastAPI(title="Capacity Planning ML", version="1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": {target: bundle["card"]["version"] for target, bundle in models.items()},
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        if request.target not in models:
            raise HTTPException(
                status_code=400,
                detail=f"target '{request.target}' no disponible; opciones: {sorted(models)}",
            )
        bundle = models[request.target]
        expected = bundle["card"]["feature_columns"]

        X = pd.DataFrame(request.records)
        missing = [c for c in expected if c not in X.columns]
        if missing:
            raise HTTPException(status_code=422, detail=f"faltan features: {missing}")
        X = X[expected]  # mismo orden de columnas con que se entrenó

        # Reutiliza la capa de inferencia: batch + cuantiles con cruce corregido
        quantile_preds = predict_quantiles(bundle["quantiles"], X, config)
        mean_preds = bundle["mean"].predict(X)
        rows = [
            PredictionRow(
                mean=float(mean_preds[i]),
                p10=float(quantile_preds["p10"].iloc[i]),
                p50=float(quantile_preds["p50"].iloc[i]),
                p90=float(quantile_preds["p90"].iloc[i]),
            )
            for i in range(len(X))
        ]
        return PredictResponse(
            target=request.target,
            model_version=bundle["card"]["version"],
            predictions=rows,
        )

    return app


# Instancia para uvicorn (carga los modelos del registry por defecto):
#     uvicorn src.api:app
# Se crea de forma perezosa via __getattr__ para que importar src.api en tests
# no exija un registry poblado.
def __getattr__(name: str) -> Any:
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
