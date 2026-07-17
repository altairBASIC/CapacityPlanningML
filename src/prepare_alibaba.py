"""
Descarga y preprocesa el Alibaba Cluster Trace 2018 (machine_usage).

Fuente: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018
Paper: "Who Limits the Resource Efficiency of My Datacenter: An Analysis of
Alibaba Datacenter Traces" (IWQOS 2019).

El trace contiene telemetría real de ~4000 máquinas de un cluster de producción
de Alibaba durante 8 días, con muestreo cada ~10 segundos. Este script:

  1. Descarga machine_usage.tar.gz (1.7 GB) desde el mirror público de Alibaba.
  2. Extrae y lee el CSV (sin header; columnas según schema.txt del trace).
  3. Resamplea a promedios por hora por máquina.
  4. Filtra máquinas con cobertura temporal suficiente (>= 90% de las horas).
  5. Selecciona un subconjunto representativo de ~25 máquinas.
  6. Escribe data/raw/capacity_data_alibaba.csv con el esquema del proyecto
     (date, system_id, cpu_avg, mem_avg).

El resultado se consume con `ExperimentConfig.load("experiment_alibaba.yaml")`.

Uso:
    python -m src.prepare_alibaba
"""

from __future__ import annotations

import io
import logging
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

DOWNLOAD_URL = "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/machine_usage.tar.gz"

MACHINE_USAGE_COLUMNS = [
    "machine_id",
    "time_stamp",
    "cpu_util_percent",
    "mem_util_percent",
    "mem_gps",
    "mkpi",
    "net_in",
    "net_out",
    "disk_io_percent",
]

TRACE_ORIGIN = pd.Timestamp("2018-01-01")

N_MACHINES = 25
MIN_COVERAGE = 0.90


def _download_if_missing(dest: Path) -> Path:
    """Descarga el tarball si no existe ya en disco."""
    if dest.exists():
        logger.info("Tarball ya existe: %s, saltando descarga", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Descargando %s → %s (1.7 GB, puede tardar unos minutos)...", DOWNLOAD_URL, dest)
    urlretrieve(DOWNLOAD_URL, dest)
    logger.info("Descarga completa: %s", dest)
    return dest


def _read_machine_usage(tarball_path: Path) -> pd.DataFrame:
    """
    Lee machine_usage.csv desde el tarball sin extraerlo a disco.

    Solo carga las columnas que necesitamos (machine_id, time_stamp,
    cpu_util_percent, mem_util_percent) para minimizar uso de RAM.
    """
    logger.info("Leyendo machine_usage.csv desde %s...", tarball_path)
    use_cols = ["machine_id", "time_stamp", "cpu_util_percent", "mem_util_percent"]
    col_indices = [MACHINE_USAGE_COLUMNS.index(c) for c in use_cols]

    with tarfile.open(tarball_path, "r:gz") as tar:
        for member in tar:
            if "machine_usage" in member.name and member.name.endswith(".csv"):
                f = tar.extractfile(member)
                if f is None:
                    continue
                df = pd.read_csv(
                    f,
                    header=None,
                    names=MACHINE_USAGE_COLUMNS,
                    usecols=col_indices,
                    dtype={"machine_id": str},
                )
                logger.info("Leídas %d filas de %s", len(df), member.name)
                return df

    raise FileNotFoundError("No se encontró machine_usage.csv dentro del tarball")


def _to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte registros de ~10 segundos a promedios por hora por máquina.

    El timestamp del trace es "segundos desde el inicio del período de
    muestreo". Se ancla a una fecha arbitraria (2018-01-01) para que las
    funciones de calendario del pipeline funcionen correctamente.
    """
    df["date"] = TRACE_ORIGIN + pd.to_timedelta(df["time_stamp"], unit="s")
    df = df.drop(columns=["time_stamp"])

    df = df.set_index("date")
    hourly = (
        df.groupby("machine_id")
        .resample("1h")
        .agg({"cpu_util_percent": "mean", "mem_util_percent": "mean"})
    )
    hourly = hourly.dropna().reset_index()

    hourly = hourly.rename(columns={
        "cpu_util_percent": "cpu_avg",
        "mem_util_percent": "mem_avg",
        "machine_id": "system_id",
    })
    return hourly


def _select_machines(df: pd.DataFrame, n_machines: int, min_coverage: float) -> pd.DataFrame:
    """
    Selecciona máquinas con buena cobertura temporal y variedad de uso.

    Criterios:
    - Al menos `min_coverage` fracción de las horas totales del trace presentes.
    - Diversidad de niveles de uso: se estratifica por cuartiles de cpu_avg
      medio y se muestrea de cada estrato.
    """
    total_hours = df["date"].nunique()
    hours_per_machine = df.groupby("system_id")["date"].nunique()
    coverage = hours_per_machine / total_hours
    eligible = coverage[coverage >= min_coverage].index
    logger.info(
        "%d máquinas con >= %.0f%% cobertura (de %d totales)",
        len(eligible), min_coverage * 100, df["system_id"].nunique(),
    )

    candidates = df[df["system_id"].isin(eligible)]
    mean_cpu = candidates.groupby("system_id")["cpu_avg"].mean()

    rng = np.random.default_rng(42)
    quartile_labels = pd.qcut(mean_cpu, q=4, labels=False, duplicates="drop")
    selected: list[str] = []
    per_quartile = max(1, n_machines // quartile_labels.nunique())

    for q_label in sorted(quartile_labels.unique()):
        pool = quartile_labels[quartile_labels == q_label].index.tolist()
        take = min(per_quartile, len(pool))
        chosen = rng.choice(pool, size=take, replace=False).tolist()
        selected.extend(chosen)

    remaining = n_machines - len(selected)
    if remaining > 0:
        leftover = [m for m in eligible if m not in selected]
        extra = rng.choice(leftover, size=min(remaining, len(leftover)), replace=False).tolist()
        selected.extend(extra)

    selected = selected[:n_machines]
    logger.info("Seleccionadas %d máquinas", len(selected))
    return df[df["system_id"].isin(selected)].reset_index(drop=True)


def prepare_alibaba_dataset(config: ExperimentConfig | None = None) -> Path:
    """
    Pipeline completo: descarga, preprocesa y escribe el dataset de Alibaba.

    Retorna la ruta del CSV generado.
    """
    config = config or ExperimentConfig.load("experiment_alibaba.yaml")

    tarball_path = config.paths.data_raw / "machine_usage.tar.gz"
    _download_if_missing(tarball_path)

    raw = _read_machine_usage(tarball_path)
    hourly = _to_hourly(raw)
    selected = _select_machines(hourly, N_MACHINES, MIN_COVERAGE)

    selected = selected.sort_values(["system_id", "date"]).reset_index(drop=True)

    output_path = config.paths.data_raw / config.data.raw_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)

    n_systems = selected["system_id"].nunique()
    n_hours = selected["date"].nunique()
    logger.info(
        "Dataset Alibaba escrito en %s (%d filas, %d máquinas, %d horas)",
        output_path, len(selected), n_systems, n_hours,
    )
    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = prepare_alibaba_dataset()
    print(f"\nDataset Alibaba preparado: {path}")
