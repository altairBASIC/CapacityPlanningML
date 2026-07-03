"""
Tests del módulo de configuración.

Verifica que config.py carga correctamente el YAML
y aplica los overrides de entorno.
"""

import os
from pathlib import Path

import pytest

from src.config import ExperimentConfig, _find_project_root, _load_yaml


@pytest.fixture
def project_root() -> Path:
    """Raíz del proyecto detectada automáticamente."""
    return _find_project_root()


class TestFindProjectRoot:
    """Verifica detección automática de la raíz del proyecto."""

    def test_finds_root_with_configs_dir(self, project_root: Path) -> None:
        assert (project_root / "configs").is_dir()

    def test_root_contains_src(self, project_root: Path) -> None:
        assert (project_root / "src").is_dir()


class TestLoadYaml:
    """Verifica la carga de archivos YAML."""

    def test_loads_experiment_yaml(self, project_root: Path) -> None:
        cfg = _load_yaml(project_root / "configs" / "experiment.yaml")
        assert isinstance(cfg, dict)
        assert "data" in cfg
        assert "model" in cfg

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            _load_yaml(tmp_path / "no_existe.yaml")


class TestExperimentConfig:
    """Verifica la carga completa de configuración."""

    def test_load_default(self, project_root: Path) -> None:
        config = ExperimentConfig.load(project_root=project_root)
        assert config.random_seed == 42
        assert config.data.date_column == "date"
        assert "cpu_avg" in config.data.target_columns
        assert len(config.features.lag_periods) > 0

    def test_paths_are_absolute(self, project_root: Path) -> None:
        config = ExperimentConfig.load(project_root=project_root)
        assert config.paths.project_root.is_absolute()
        assert config.paths.data_raw.is_absolute()
        assert config.paths.data_processed.is_absolute()

    def test_env_override_seed(self, project_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verifica que RANDOM_SEED del entorno tiene precedencia sobre YAML."""
        monkeypatch.setenv("RANDOM_SEED", "123")
        config = ExperimentConfig.load(project_root=project_root)
        assert config.random_seed == 123

    def test_model_params_loaded(self, project_root: Path) -> None:
        config = ExperimentConfig.load(project_root=project_root)
        assert "alpha" in config.model.params.ridge
        assert config.model.cv_n_splits == 5

    def test_config_is_frozen(self, project_root: Path) -> None:
        """Las dataclasses son frozen=True: no se pueden modificar post-creación."""
        config = ExperimentConfig.load(project_root=project_root)
        with pytest.raises(AttributeError):
            config.random_seed = 99  # type: ignore[misc]
