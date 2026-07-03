"""
Script de entrenamiento: entrena los modelos finales y los registra.

Uso:
    python -m src.train

Reproduce el protocolo de la Fase 2 y registra en models/ (Fase 6.3):
1. Construye features sobre el dataset completo y separa el test temporal.
2. Entrena el modelo central (LightGBM, ganador de la Fase 2) por target,
   con TODO el train, y lo evalua una vez en test.
3. Entrena los modelos cuantílicos (Fase 6.1) por target y los evalua con
   pinball loss y cobertura.
4. Registra cada modelo con su model card (métricas, features, hash de datos).

La API de serving (src/api.py) carga luego el mas reciente por target/cuantil.
"""

from __future__ import annotations

import logging

from src.config import ExperimentConfig
from src.data import load_data
from src.evaluation import (
    compute_metrics,
    empirical_coverage,
    pinball_loss,
    temporal_train_test_split,
)
from src.features import build_feature_matrix, get_feature_columns
from src.inference import predict_quantiles
from src.models import build_model, build_quantile_models
from src.registry import compute_data_hash, register_model

logger = logging.getLogger(__name__)

BEST_MODEL_NAME = "lightgbm"  # ganador de la Fase 2 por MAE de CV temporal


def train_and_register(config: ExperimentConfig | None = None) -> list[str]:
    """
    Entrena el modelo central y los cuantílicos por target y los registra.

    Retorna la lista de versiones registradas.
    """
    config = config or ExperimentConfig.load()

    df = build_feature_matrix(load_data(config), config)
    train_df, test_df = temporal_train_test_split(df, config)
    feature_cols = get_feature_columns(df, config)
    X_train, X_test = train_df[feature_cols], test_df[feature_cols]

    data_hash = compute_data_hash(config.paths.data_raw / config.data.raw_filename)
    versions: list[str] = []

    for target in config.data.target_columns:
        y_train, y_test = train_df[target], test_df[target]

        # --- Modelo central (media) ---
        model = build_model(BEST_MODEL_NAME, config)
        model.fit(X_train, y_train)
        metrics = compute_metrics(y_test, model.predict(X_test))
        version = register_model(
            model,
            target=target,
            model_name=BEST_MODEL_NAME,
            feature_columns=feature_cols,
            metrics=metrics,
            config=config,
            data_hash=data_hash,
        )
        versions.append(version)
        logger.info("Registrado %s (MAE test: %.3f)", version, metrics["mae"])

        # --- Modelos cuantílicos ---
        quantile_models = build_quantile_models(config)
        for q, q_model in quantile_models.items():
            q_model.fit(X_train, y_train)

        # La cobertura se evalua sobre el intervalo extremo (menor y mayor cuantil)
        quantile_preds = predict_quantiles(quantile_models, test_df, config)
        low_col, high_col = quantile_preds.columns[0], quantile_preds.columns[-1]
        coverage = empirical_coverage(y_test, quantile_preds[low_col], quantile_preds[high_col])

        for q, q_model in quantile_models.items():
            col = f"p{int(round(q * 100))}"
            q_metrics = {
                "pinball_loss": pinball_loss(y_test, quantile_preds[col], q),
                "interval_coverage_p10_p90": coverage,
            }
            version = register_model(
                q_model,
                target=target,
                model_name=BEST_MODEL_NAME,
                feature_columns=feature_cols,
                metrics=q_metrics,
                config=config,
                quantile=q,
                data_hash=data_hash,
            )
            versions.append(version)
            logger.info("Registrado %s (pinball: %.3f)", version, q_metrics["pinball_loss"])

    return versions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    registered = train_and_register()
    print(f"\n{len(registered)} modelos registrados:")
    for v in registered:
        print(f"  {v}")
