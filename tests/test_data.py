"""
Tests del módulo de carga y caché de datos.

Usa un CSV crudo mínimo escrito en un directorio temporal (vía las variables
de entorno DATA_RAW_PATH / DATA_PROCESSED_PATH que `config.py` ya soporta),
para no depender del dataset sintético real ni escribir caché en el proyecto.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.data import _validate_schema, load_data


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ExperimentConfig:
    """Configuración con data_raw/data_processed apuntando a un directorio temporal aislado."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    processed_dir.mkdir()
    monkeypatch.setenv("DATA_RAW_PATH", str(raw_dir))
    monkeypatch.setenv("DATA_PROCESSED_PATH", str(processed_dir))
    return ExperimentConfig.load()


def _write_minimal_csv(config: ExperimentConfig) -> Path:
    """Escribe un CSV crudo mínimo (2 sistemas, 3 días) con el esquema esperado."""
    df = pd.DataFrame(
        {
            config.data.date_column: ["2022-01-03", "2022-01-01", "2022-01-02"] * 2,
            config.data.group_column: ["sys_a"] * 3 + ["sys_b"] * 3,
            "cpu_avg": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "mem_avg": [15.0, 25.0, 35.0, 45.0, 55.0, 65.0],
        }
    )
    path = config.paths.data_raw / config.data.raw_filename
    df.to_csv(path, index=False)
    return path


class TestValidateSchema:
    def test_passes_with_all_required_columns(self, config: ExperimentConfig) -> None:
        df = pd.DataFrame(columns=[config.data.date_column, config.data.group_column, "cpu_avg", "mem_avg"])
        _validate_schema(df, config)  # no debe lanzar

    def test_raises_when_missing_column(self, config: ExperimentConfig) -> None:
        df = pd.DataFrame(columns=[config.data.date_column, config.data.group_column, "cpu_avg"])
        with pytest.raises(ValueError, match="mem_avg"):
            _validate_schema(df, config)


class TestLoadData:
    def test_raises_when_raw_csv_missing(self, config: ExperimentConfig) -> None:
        with pytest.raises(FileNotFoundError):
            load_data(config)

    def test_loads_and_sorts_by_system_and_date(self, config: ExperimentConfig) -> None:
        _write_minimal_csv(config)
        df = load_data(config)
        assert list(df[config.data.group_column]) == ["sys_a", "sys_a", "sys_a", "sys_b", "sys_b", "sys_b"]
        assert df[df[config.data.group_column] == "sys_a"][config.data.date_column].is_monotonic_increasing

    def test_creates_parquet_cache(self, config: ExperimentConfig) -> None:
        _write_minimal_csv(config)
        load_data(config)
        cache_path = config.paths.data_processed / f"{Path(config.data.raw_filename).stem}.parquet"
        assert cache_path.exists()

    def test_second_call_uses_cache_not_raw_csv(self, config: ExperimentConfig) -> None:
        """
        Verifica que la segunda carga lee del Parquet y no vuelve a parsear el CSV:
        se sobrescribe el caché con un contenido distinguible (sin tocar el CSV
        crudo, que debe seguir existiendo - es la fuente de verdad) y se comprueba
        que `load_data` devuelve el contenido del caché, no el del CSV original.
        """
        _write_minimal_csv(config)
        load_data(config)  # crea el caché

        cache_path = config.paths.data_processed / f"{Path(config.data.raw_filename).stem}.parquet"
        marker_df = pd.DataFrame(
            {
                config.data.date_column: pd.to_datetime(["2099-01-01"]),
                config.data.group_column: ["from_cache"],
                "cpu_avg": [1.0],
                "mem_avg": [1.0],
            }
        )
        marker_df.to_parquet(cache_path, index=False)

        df = load_data(config)
        assert set(df[config.data.group_column]) == {"from_cache"}

    def test_force_refresh_rereads_csv(self, config: ExperimentConfig) -> None:
        raw_path = _write_minimal_csv(config)
        load_data(config)

        # Modifica el CSV y adelanta su mtime para asegurar que sea "más nuevo" que el caché
        df_updated = pd.DataFrame(
            {
                config.data.date_column: ["2022-01-01"],
                config.data.group_column: ["sys_c"],
                "cpu_avg": [99.0],
                "mem_avg": [99.0],
            }
        )
        df_updated.to_csv(raw_path, index=False)
        future = time.time() + 5
        import os

        os.utime(raw_path, (future, future))

        df = load_data(config, force_refresh=True)
        assert "sys_c" in set(df[config.data.group_column])

    def test_stale_cache_is_invalidated_by_newer_csv(self, config: ExperimentConfig) -> None:
        """El caché se invalida automáticamente si el CSV crudo es más nuevo (sin pasar force_refresh)."""
        raw_path = _write_minimal_csv(config)
        load_data(config)

        df_updated = pd.DataFrame(
            {
                config.data.date_column: ["2022-01-01"],
                config.data.group_column: ["sys_c"],
                "cpu_avg": [99.0],
                "mem_avg": [99.0],
            }
        )
        df_updated.to_csv(raw_path, index=False)
        future = time.time() + 5
        import os

        os.utime(raw_path, (future, future))

        df = load_data(config)  # sin force_refresh
        assert "sys_c" in set(df[config.data.group_column])
