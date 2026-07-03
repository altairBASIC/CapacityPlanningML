"""
Módulo de carga y caché de datos.

Estrategia de caché: el CSV crudo (data/raw/capacity_data.csv) es la fuente de
verdad; se cachea una copia en Parquet (data/processed/) para acelerar cargas
repetidas desde notebooks. El caché se invalida automáticamente si el CSV
crudo tiene una fecha de modificación más reciente que el Parquet (por
ejemplo, al reemplazar los datos sintéticos por datos reales).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import ExperimentConfig

logger = logging.getLogger(__name__)


def _validate_schema(df: pd.DataFrame, config: ExperimentConfig) -> None:
    """Verifica que estén presentes las columnas mínimas que el resto del pipeline asume."""
    required = {config.data.date_column, config.data.group_column, *config.data.target_columns}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el dataset: {sorted(missing)}")


def _cache_path(config: ExperimentConfig) -> Path:
    """Ruta del archivo de caché Parquet, derivada del nombre del CSV crudo."""
    stem = Path(config.data.raw_filename).stem
    return config.paths.data_processed / f"{stem}.{config.data.cache_format}"


def _read_raw_csv(config: ExperimentConfig) -> pd.DataFrame:
    """Lee el CSV crudo, parsea la columna de fecha y valida el esquema mínimo."""
    raw_path = config.paths.data_raw / config.data.raw_filename
    if not raw_path.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset crudo en {raw_path}. "
            "Genera datos sintéticos con `python -m src.synthetic_data` o coloca "
            "el CSV real con el mismo esquema (ver README)."
        )
    df = pd.read_csv(raw_path, parse_dates=[config.data.date_column])
    _validate_schema(df, config)
    return df


def load_data(config: ExperimentConfig, force_refresh: bool = False) -> pd.DataFrame:
    """
    Carga el dataset completo, usando caché Parquet cuando es válida.

    El caché se considera válida solo si existe y su fecha de modificación es
    posterior a la del CSV crudo; así, reemplazar el CSV (p.ej. por datos
    reales) invalida automáticamente el caché sin intervención manual.

    Parámetros
    ----------
    config : ExperimentConfig
        Configuración cargada del experimento.
    force_refresh : bool
        Si True, ignora el caché existente y relee el CSV crudo.

    Retorna
    -------
    pd.DataFrame
        Datos ordenados por [group_column, date_column].
    """
    raw_path = config.paths.data_raw / config.data.raw_filename
    cache_path = _cache_path(config)

    cache_is_valid = (
        not force_refresh
        and cache_path.exists()
        and raw_path.exists()
        and cache_path.stat().st_mtime >= raw_path.stat().st_mtime
    )

    if cache_is_valid:
        logger.info("Cargando datos desde caché: %s", cache_path)
        df = pd.read_parquet(cache_path)
    else:
        logger.info("Cargando datos desde CSV crudo: %s", raw_path)
        df = _read_raw_csv(config)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        logger.info("Caché Parquet actualizado: %s", cache_path)

    return df.sort_values([config.data.group_column, config.data.date_column]).reset_index(drop=True)
