"""
Módulo de configuración centralizada.

Diseño:
  1. Carga configs/experiment.yaml como fuente primaria de verdad.
  2. Lee .env (si existe) para overrides de entorno (rutas, logging, seed).
  3. Expone una dataclass inmutable `ExperimentConfig` con paths resueltos.

Jerarquía de precedencia:  variable de entorno > .env > YAML > default.
Esto permite que CI o un orquestador inyecte valores sin tocar archivos.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def _find_project_root() -> Path:
    """Busca la raíz del proyecto subiendo desde este archivo hasta encontrar configs/."""
    current = Path(__file__).resolve().parent  # src/
    for ancestor in [current, current.parent, *current.parents]:
        if (ancestor / "configs").is_dir():
            return ancestor
    raise FileNotFoundError(
        "No se encontró la raíz del proyecto (directorio con configs/). "
        "Asegúrate de ejecutar desde dentro del proyecto."
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    """Carga un archivo YAML y devuelve su contenido como diccionario."""
    if not path.exists():
        raise FileNotFoundError(f"Archivo de configuración no encontrado: {path}")
    with open(path, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)
    if not isinstance(content, dict):
        raise ValueError(f"Se esperaba un diccionario en {path}, se obtuvo {type(content)}")
    return content


def _get_env_or(key: str, default: str | None = None) -> str | None:
    """Lee variable de entorno; cadenas vacías se tratan como None."""
    value = os.getenv(key, default)
    if value is not None and value.strip() == "":
        return default
    return value


@dataclass(frozen=True)
class PathConfig:
    """Rutas resueltas del proyecto (todas como Path absolutos)."""

    project_root: Path
    data_raw: Path
    data_processed: Path
    configs: Path
    notebooks: Path
    informe: Path
    models: Path


@dataclass(frozen=True)
class DataConfig:
    """Parámetros de carga y estructura de datos."""

    raw_filename: str
    date_column: str
    target_columns: list[str]
    group_column: str
    cache_format: str


@dataclass(frozen=True)
class SyntheticDataConfig:
    """
    Parámetros del generador de datos sintéticos (src/synthetic_data.py).

    Solo se usa en Fase 1 mientras no hay dataset real. Ver docstring de
    src/synthetic_data.py para el detalle de qué patrón inyecta cada campo.
    """

    n_systems: int
    start_date: str
    n_days: int
    cpu_base_range: list[float]
    mem_base_range: list[float]
    trend_slope_range: list[float]
    weekly_amplitude: float
    monthly_amplitude: float
    noise_std: float
    saturation_avg_events_per_system: float
    saturation_duration_range: list[int]
    saturation_magnitude_range: list[float]
    value_min: float
    value_max: float


@dataclass(frozen=True)
class FeatureConfig:
    """Parámetros de ingeniería de features."""

    lag_periods: list[int]
    rolling_windows: list[int]
    calendar_features: list[str]
    trend_order: int


@dataclass(frozen=True)
class ModelParams:
    """Hiperparámetros de cada modelo."""

    ridge: dict[str, Any]
    svr: dict[str, Any]
    random_forest: dict[str, Any]
    lightgbm: dict[str, Any]


@dataclass(frozen=True)
class ModelConfig:
    """Configuración general de modelado."""

    random_seed: int
    test_horizon_days: int
    cv_n_splits: int
    quantiles: list[float]
    params: ModelParams


@dataclass(frozen=True)
class EvalConfig:
    """Configuración de evaluación."""

    primary_metric: str
    metrics: list[str]


@dataclass(frozen=True)
class InferenceConfig:
    """Configuración de inferencia y simulación."""

    forecast_horizon_days: int
    growth_rates: list[float]
    whatif_horizon_months: int
    saturation_threshold: float


@dataclass(frozen=True)
class BacktestConfig:
    """
    Configuración del backtesting de negocio (ver src/backtest.py).

    Los periodos son la unidad temporal del dataset (días en el sintético,
    horas en Alibaba). Los costos son RELATIVOS: solo importa el cociente
    cost_incident / cost_planned_action (ver docstring de src/backtest.py).
    """

    lead_time_periods: int
    step_periods: int
    min_train_periods: int
    cost_incident: float
    cost_planned_action: float


@dataclass(frozen=True)
class AlertingConfig:
    """
    Política de alertas: histéresis + segmentación estructural (src/alerting.py).

    t_high NO viene del YAML: espeja inference.saturation_threshold por
    construcción. Una sola fuente de verdad para el punto de activación: la
    histéresis activa exactamente donde el backtest mide saturación, así la
    comparación de políticas es limpia (la histéresis solo quita alertas por
    flickering, no cambia el criterio de activación).

    t_low sí es un campo YAML y define el gap (trade-off estabilidad/latencia;
    gap 0 degenera en umbral único). structural_threshold y
    structural_window_periods controlan la segmentación estructural
    pre-inferencia (media móvil del uso real).
    """

    t_high: float
    t_low: float
    structural_threshold: float
    structural_window_periods: int
    structural_threshold_sweep: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.t_low < self.t_high:
            raise ValueError(
                f"Histéresis mal configurada: t_low ({self.t_low}) debe ser "
                f"estrictamente menor que t_high ({self.t_high})."
            )
        if self.structural_window_periods < 1:
            raise ValueError(
                f"structural_window_periods debe ser >= 1 "
                f"(recibido: {self.structural_window_periods})."
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """
    Configuración completa del experimento.

    Uso:
        config = ExperimentConfig.load()          # carga por defecto
        config = ExperimentConfig.load("otra.yaml")  # config alternativa
    """

    paths: PathConfig
    data: DataConfig
    synthetic_data: SyntheticDataConfig
    features: FeatureConfig
    model: ModelConfig
    evaluation: EvalConfig
    inference: InferenceConfig
    backtest: BacktestConfig
    alerting: AlertingConfig
    random_seed: int
    log_level: str

    @classmethod
    def load(
        cls,
        config_filename: str = "experiment.yaml",
        project_root: Path | None = None,
    ) -> ExperimentConfig:
        """
        Carga la configuración completa del experimento.

        Parámetros
        ----------
        config_filename : str
            Nombre del archivo YAML dentro de configs/.
        project_root : Path | None
            Raíz del proyecto. Si es None, se detecta automáticamente.

        Retorna
        -------
        ExperimentConfig
            Instancia inmutable con toda la configuración.
        """
        root = project_root or _find_project_root()
        root = Path(root).resolve()

        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(env_path)
            logger.debug("Cargado .env desde %s", env_path)

        raw = _load_yaml(root / "configs" / config_filename)

        env_root = _get_env_or("PROJECT_ROOT")
        if env_root:
            root = Path(env_root).resolve()

        random_seed = int(_get_env_or("RANDOM_SEED", str(raw.get("reproducibility", {}).get("random_seed", 42))))
        log_level = _get_env_or("LOG_LEVEL", raw.get("reproducibility", {}).get("log_level", "INFO"))

        data_raw_path = Path(_get_env_or("DATA_RAW_PATH") or (root / "data" / "raw"))
        data_processed_path = Path(_get_env_or("DATA_PROCESSED_PATH") or (root / "data" / "processed"))

        paths = PathConfig(
            project_root=root,
            data_raw=data_raw_path.resolve(),
            data_processed=data_processed_path.resolve(),
            configs=(root / "configs").resolve(),
            notebooks=(root / "notebooks").resolve(),
            informe=(root / "informe").resolve(),
            models=(root / "models").resolve(),
        )

        data_raw_cfg = raw.get("data", {})
        data_cfg = DataConfig(
            raw_filename=data_raw_cfg.get("raw_filename", "capacity_data.csv"),
            date_column=data_raw_cfg.get("date_column", "date"),
            target_columns=data_raw_cfg.get("target_columns", ["cpu_avg", "mem_avg"]),
            group_column=data_raw_cfg.get("group_column", "system_id"),
            cache_format=data_raw_cfg.get("cache_format", "parquet"),
        )

        synth_raw = raw.get("synthetic_data", {})
        synth_cfg = SyntheticDataConfig(
            n_systems=synth_raw.get("n_systems", 20),
            start_date=synth_raw.get("start_date", "2022-01-01"),
            n_days=synth_raw.get("n_days", 1095),
            cpu_base_range=synth_raw.get("cpu_base_range", [20.0, 50.0]),
            mem_base_range=synth_raw.get("mem_base_range", [30.0, 60.0]),
            trend_slope_range=synth_raw.get("trend_slope_range", [-0.01, 0.03]),
            weekly_amplitude=synth_raw.get("weekly_amplitude", 6.0),
            monthly_amplitude=synth_raw.get("monthly_amplitude", 4.0),
            noise_std=synth_raw.get("noise_std", 3.0),
            saturation_avg_events_per_system=synth_raw.get("saturation_avg_events_per_system", 8),
            saturation_duration_range=synth_raw.get("saturation_duration_range", [2, 5]),
            saturation_magnitude_range=synth_raw.get("saturation_magnitude_range", [25.0, 45.0]),
            value_min=synth_raw.get("value_min", 0.0),
            value_max=synth_raw.get("value_max", 100.0),
        )

        feat_raw = raw.get("features", {})
        feat_cfg = FeatureConfig(
            lag_periods=feat_raw.get("lag_periods", [1, 3, 7, 14, 28]),
            rolling_windows=feat_raw.get("rolling_windows", [7, 14, 30]),
            calendar_features=feat_raw.get("calendar_features", ["day_of_week", "month", "quarter", "is_weekend"]),
            trend_order=feat_raw.get("trend_order", 1),
        )

        model_raw = raw.get("model", {})
        model_params = ModelParams(
            ridge=model_raw.get("ridge", {"alpha": 1.0}),
            svr=model_raw.get("svr", {"kernel": "rbf", "C": 1.0, "epsilon": 0.1}),
            random_forest=model_raw.get("random_forest", {"n_estimators": 200, "max_depth": 15}),
            lightgbm=model_raw.get("lightgbm", {"n_estimators": 300, "learning_rate": 0.05}),
        )
        model_cfg = ModelConfig(
            random_seed=random_seed,
            test_horizon_days=model_raw.get("test_horizon_days", 30),
            cv_n_splits=model_raw.get("cv_n_splits", 5),
            quantiles=model_raw.get("quantiles", [0.10, 0.50, 0.90]),
            params=model_params,
        )

        eval_raw = raw.get("evaluation", {})
        eval_cfg = EvalConfig(
            primary_metric=eval_raw.get("primary_metric", "mae"),
            metrics=eval_raw.get("metrics", ["mae", "rmse", "mape"]),
        )

        inf_raw = raw.get("inference", {})
        inf_cfg = InferenceConfig(
            forecast_horizon_days=inf_raw.get("forecast_horizon_days", 30),
            growth_rates=inf_raw.get("growth_rates", [0.05, 0.10, 0.20]),
            whatif_horizon_months=inf_raw.get("whatif_horizon_months", 12),
            saturation_threshold=inf_raw.get("saturation_threshold", 90.0),
        )

        bt_raw = raw.get("backtest", {})
        bt_cfg = BacktestConfig(
            lead_time_periods=bt_raw.get("lead_time_periods", 14),
            step_periods=bt_raw.get("step_periods", 14),
            min_train_periods=bt_raw.get("min_train_periods", 365),
            cost_incident=bt_raw.get("cost_incident", 5.0),
            cost_planned_action=bt_raw.get("cost_planned_action", 1.0),
        )

        alert_raw = raw.get("alerting", {})
        alert_cfg = AlertingConfig(
            # t_high espeja el umbral de saturación a propósito (ver docstring).
            t_high=inf_cfg.saturation_threshold,
            t_low=alert_raw.get("t_low", 80.0),
            structural_threshold=alert_raw.get("structural_threshold", 90.0),
            structural_window_periods=alert_raw.get("structural_window_periods", 30),
            structural_threshold_sweep=alert_raw.get(
                "structural_threshold_sweep", [90.0, 91.0, 92.0, 93.0, 94.0]
            ),
        )

        config = cls(
            paths=paths,
            data=data_cfg,
            synthetic_data=synth_cfg,
            features=feat_cfg,
            model=model_cfg,
            evaluation=eval_cfg,
            inference=inf_cfg,
            backtest=bt_cfg,
            alerting=alert_cfg,
            random_seed=random_seed,
            log_level=log_level,
        )

        logging.basicConfig(level=getattr(logging, log_level, logging.INFO))
        logger.info("Configuración cargada desde %s (seed=%d)", config_filename, random_seed)

        return config
