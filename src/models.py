"""
Módulo de modelos ML con interfaz uniforme.

Decisión de diseño: la "interfaz uniforme" es la propia API de scikit-learn
(`fit(X, y)` / `predict(X)`), no un wrapper propio. Cada modelo se construye
como un `Pipeline` que incluye su preprocesamiento, de modo que los cuatro son
intercambiables en validación cruzada y en inferencia sin ningún `if` según el
modelo. Escribir una clase wrapper propia sería duplicar lo que sklearn ya
resuelve (principio de minimalismo del proyecto).

Por qué estos cuatro modelos (comparativa de la Fase 2):
- Ridge: baseline lineal regularizado. Si un modelo complejo no le gana, el
  problema es (casi) lineal y no se justifica la complejidad extra.
- SVR (kernel RBF): no linealidad vía kernels, familia distinta a los árboles.
- RandomForest: ensamble de árboles por bagging; captura interacciones (p.ej.
  system_id × day_of_week) sin ingeniería manual y es robusto sin escalado.
- LightGBM: gradient boosting, estado del arte en tabular; contrasta boosting
  (árboles secuenciales que corrigen errores) contra bagging (árboles
  independientes promediados).

Preprocesamiento por modelo:
- Todos: one-hot de las columnas categóricas (system_id). Permite que el
  modelo global corrija el nivel de cada sistema y que los árboles aprendan
  interacciones sistema × calendario (la fase semanal por sistema del EDA).
  `handle_unknown="ignore"` hace que un sistema nuevo no rompa la predicción:
  cae al comportamiento "promedio" hasta tener historia propia.
- Ridge y SVR: StandardScaler en las numéricas. Ambos son sensibles a la
  escala (la regularización L2 y el kernel RBF penalizan/miden distancias
  mezclando unidades si no se escala). Los árboles no lo necesitan: parten
  por umbrales, invariantes a transformaciones monótonas.
"""

from __future__ import annotations

from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from src.config import ExperimentConfig

MODEL_NAMES = ["ridge", "svr", "random_forest", "lightgbm"]


def _build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """
    One-hot para columnas categóricas y, opcionalmente, escalado de las numéricas.

    El preprocesador emite DataFrames con nombres de columna (`set_output`),
    no arrays anónimos: los nombres son necesarios para la interpretabilidad
    de la Fase 3 (importancias y SHAP por feature) y evitan los warnings de
    LightGBM por features sin nombre. Exige `sparse_output=False` en el
    one-hot; con ~20 sistemas la matriz densa es barata.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_include=object),
            ),
            (
                "numeric",
                StandardScaler() if scale_numeric else "passthrough",
                make_column_selector(dtype_include="number"),
            ),
        ],
        # Sin prefijos "categorical__"/"numeric__" en los nombres de salida:
        # los gráficos de interpretabilidad (Fase 3) muestran el nombre real.
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_model(name: str, config: ExperimentConfig, quantile: float | None = None) -> Pipeline:
    """
    Construye un modelo listo para `fit`/`predict`, con su preprocesamiento incluido.

    Parámetros
    ----------
    name : str
        Uno de `MODEL_NAMES`: "ridge", "svr", "random_forest", "lightgbm".
    config : ExperimentConfig
        Los hiperparámetros salen de `config.model.params.<name>` (YAML) y la
        semilla de `config.model.random_seed` - nada hardcodeado aquí.
    quantile : float | None
        Si se indica (solo para "lightgbm"), el modelo se entrena con regresión
        cuantílica (`objective="quantile"`, `alpha=quantile`): en vez de la
        media condicional, predice el percentil pedido. Un modelo p90 responde
        "el valor que solo se supera el 10% de las veces" - el peor caso
        razonable que interesa para decisiones de compra de hardware (Fase 6.1).
        La API existente no cambia: sin `quantile`, el comportamiento es
        idéntico al de siempre.

    Retorna
    -------
    Pipeline
        Pipeline sklearn (preprocesamiento + regresor), intercambiable con
        cualquier otro modelo de esta factory.
    """
    if quantile is not None and name != "lightgbm":
        raise ValueError(
            f"Regresión cuantílica solo está soportada para 'lightgbm', no para '{name}'. "
            "LightGBM optimiza la pinball loss de forma nativa via objective='quantile'."
        )
    if quantile is not None and not 0 < quantile < 1:
        raise ValueError(f"quantile debe estar en (0, 1); se recibió {quantile}")

    params = config.model.params
    seed = config.model.random_seed

    if name == "ridge":
        estimator = Ridge(**params.ridge)
        scale_numeric = True
    elif name == "svr":
        estimator = SVR(**params.svr)
        scale_numeric = True
    elif name == "random_forest":
        estimator = RandomForestRegressor(**params.random_forest, random_state=seed, n_jobs=-1)
        scale_numeric = False
    elif name == "lightgbm":
        extra = {"objective": "quantile", "alpha": quantile} if quantile is not None else {}
        estimator = LGBMRegressor(**params.lightgbm, **extra, random_state=seed, n_jobs=-1, verbose=-1)
        scale_numeric = False
    else:
        raise ValueError(f"Modelo desconocido: '{name}'. Disponibles: {MODEL_NAMES}")

    return Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor(scale_numeric)),
            ("regressor", estimator),
        ]
    )


def build_quantile_models(config: ExperimentConfig) -> dict[float, Pipeline]:
    """
    Construye un modelo LightGBM cuantílico por cada percentil de
    `config.model.quantiles` (por defecto p10, p50 y p90).

    Cada cuantil es un modelo independiente porque LightGBM optimiza UNA
    pinball loss por entrenamiento; el juego completo entrega, para cada
    predicción, un intervalo (p10-p90) y un escenario central (p50).
    """
    return {q: build_model("lightgbm", config, quantile=q) for q in config.model.quantiles}
