"""
Generador de datos sintéticos de capacity planning.

Este módulo NO reemplaza datos reales: existe para poder construir y testear el
resto del pipeline (carga, features, modelos) antes de contar con el dataset
real. El esquema generado (date, system_id, cpu_avg, mem_avg) es exactamente
el que espera src/data.py - basta con reemplazar data/raw/capacity_data.csv
por el CSV real con ese mismo esquema para que el resto del pipeline funcione
sin cambios.

Cada serie (una por sistema y por métrica) se construye como la suma de cinco
componentes, pensados para que después se pueda verificar -en el EDA o con el
modelo entrenado- que efectivamente se recuperan:

    valor(t) = base + tendencia(t) + estacionalidad_semanal(t)
               + estacionalidad_mensual(t) + ruido(t) + evento_saturación(t)

- base: nivel medio de uso del sistema (uniforme por sistema; rango en config
  `cpu_base_range` / `mem_base_range`).
- tendencia(t): pendiente lineal por sistema (`trend_slope_range`). Es el
  patrón central del problema de capacity planning: sistemas que crecen (o
  decrecen) en el tiempo y hay que anticipar cuándo llegan a su límite.
- estacionalidad_semanal(t): oscilación senoidal de período 7 días
  (`weekly_amplitude`), p.ej. menor uso los fines de semana.
- estacionalidad_mensual(t): oscilación senoidal de período ~30 días
  (`monthly_amplitude`), p.ej. ciclos de batch o facturación mensual.
- ruido(t): ruido gaussiano i.i.d. (`noise_std`).
- evento_saturación(t): picos transitorios ocasionales (`saturation_*`) que
  empujan el uso cerca del límite de capacidad, simulando incidentes (picos de
  tráfico, fugas de recursos). cpu_avg y mem_avg comparten el mismo calendario
  de eventos (un incidente real afecta a ambas métricas a la vez) pero con
  magnitud independiente.

Todos los parámetros numéricos viven en configs/experiment.yaml, sección
`synthetic_data` - nunca hardcodeados en este archivo.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ExperimentConfig

logger = logging.getLogger(__name__)


def _generate_trend(t: np.ndarray, slope: float) -> np.ndarray:
    """Tendencia lineal: `slope` puntos porcentuales por día."""
    return slope * t


def _generate_weekly_seasonality(dates: pd.DatetimeIndex, amplitude: float, phase: float) -> np.ndarray:
    """
    Oscilación senoidal de período 7 días.

    Se usa una senoidal continua (no un flag binario de fin de semana) para que
    el patrón sea detectable tanto por modelos lineales, a través de las
    features de calendario, como visualmente en el EDA.
    """
    day_of_week = dates.dayofweek.to_numpy()
    return amplitude * np.sin(2 * np.pi * day_of_week / 7 + phase)


def _generate_monthly_seasonality(t: np.ndarray, amplitude: float, phase: float) -> np.ndarray:
    """Oscilación senoidal de período ~30 días (ciclos mensuales de batch/facturación)."""
    return amplitude * np.sin(2 * np.pi * t / 30 + phase)


def _generate_noise(n: int, std: float, rng: np.random.Generator) -> np.ndarray:
    """Ruido gaussiano i.i.d."""
    return rng.normal(loc=0.0, scale=std, size=n)


def _generate_event_schedule(
    n_days: int,
    avg_events: float,
    duration_range: tuple[int, int],
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """
    Sortea un calendario de eventos de saturación (inicio, duración), sin solapes.

    El número de eventos sigue una Poisson de media `avg_events`, de modo que
    el parámetro se interpreta directamente como "eventos esperados en todo
    el período" en vez de una probabilidad diaria poco intuitiva.
    """
    n_events = int(rng.poisson(avg_events))
    if n_events == 0:
        return []

    max_duration = duration_range[1]
    n_candidates = min(n_events, n_days - max_duration)
    if n_candidates <= 0:
        return []

    candidate_starts = rng.choice(n_days - max_duration, size=n_candidates, replace=False)

    schedule: list[tuple[int, int]] = []
    occupied = np.zeros(n_days, dtype=bool)
    for start in sorted(candidate_starts.tolist()):
        duration = int(rng.integers(duration_range[0], duration_range[1] + 1))
        end = start + duration
        if occupied[start:end].any():
            continue  # evita solapar eventos
        schedule.append((start, duration))
        occupied[start:end] = True

    return schedule


def _apply_event_schedule(
    n_days: int,
    schedule: list[tuple[int, int]],
    magnitude_range: tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Convierte un calendario de eventos en una señal de saturación.

    Cada evento se modela como medio período de seno: sube desde 0 hasta
    `magnitude` en la mitad del evento y vuelve a 0 al final, con forma de
    campana, simulando un incidente que se resuelve solo.
    """
    signal = np.zeros(n_days)
    for start, duration in schedule:
        magnitude = rng.uniform(*magnitude_range)
        bump = magnitude * np.sin(np.pi * np.arange(duration) / duration)
        signal[start : start + duration] += bump
    return signal


def _generate_series(
    dates: pd.DatetimeIndex,
    base: float,
    slope: float,
    weekly_amplitude: float,
    monthly_amplitude: float,
    noise_std: float,
    saturation_signal: np.ndarray,
    value_min: float,
    value_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Combina los cinco componentes aditivos y recorta al rango físico válido [value_min, value_max]."""
    n = len(dates)
    t = np.arange(n)
    phase = rng.uniform(0, 2 * np.pi)

    values = (
        base
        + _generate_trend(t, slope)
        + _generate_weekly_seasonality(dates, weekly_amplitude, phase)
        + _generate_monthly_seasonality(t, monthly_amplitude, phase)
        + _generate_noise(n, noise_std, rng)
        + saturation_signal
    )
    return np.clip(values, value_min, value_max)


def generate_dataset(config: ExperimentConfig) -> pd.DataFrame:
    """
    Genera el dataset sintético completo (todos los sistemas, todas las fechas).

    Parámetros
    ----------
    config : ExperimentConfig
        Se usa `config.synthetic_data` para los parámetros del generador,
        `config.data` para los nombres de columnas y `config.random_seed`
        como semilla maestra (reproducibilidad).

    Retorna
    -------
    pd.DataFrame
        Columnas [date_column, group_column, "cpu_avg", "mem_avg"], ordenado
        por sistema y fecha.
    """
    sd = config.synthetic_data
    dates = pd.date_range(start=sd.start_date, periods=sd.n_days, freq="D")

    master_rng = np.random.default_rng(config.random_seed)
    frames = []

    for i in range(sd.n_systems):
        system_id = f"sys_{i:03d}"
        # RNG independiente por sistema, derivado del seed maestro: reproducible
        # y no correlacionado entre sistemas.
        rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))

        cpu_base = rng.uniform(*sd.cpu_base_range)
        mem_base = rng.uniform(*sd.mem_base_range)
        cpu_slope = rng.uniform(*sd.trend_slope_range)
        mem_slope = rng.uniform(*sd.trend_slope_range)

        # Un mismo calendario de incidentes para cpu y mem (afectan al sistema
        # a la vez), pero cada métrica sortea su propia magnitud.
        schedule = _generate_event_schedule(
            sd.n_days, sd.saturation_avg_events_per_system, tuple(sd.saturation_duration_range), rng
        )
        cpu_events = _apply_event_schedule(sd.n_days, schedule, tuple(sd.saturation_magnitude_range), rng)
        mem_events = _apply_event_schedule(sd.n_days, schedule, tuple(sd.saturation_magnitude_range), rng)

        cpu_avg = _generate_series(
            dates, cpu_base, cpu_slope, sd.weekly_amplitude, sd.monthly_amplitude,
            sd.noise_std, cpu_events, sd.value_min, sd.value_max, rng,
        )
        mem_avg = _generate_series(
            dates, mem_base, mem_slope, sd.weekly_amplitude, sd.monthly_amplitude,
            sd.noise_std, mem_events, sd.value_min, sd.value_max, rng,
        )

        frames.append(
            pd.DataFrame(
                {
                    config.data.date_column: dates,
                    config.data.group_column: system_id,
                    "cpu_avg": cpu_avg,
                    "mem_avg": mem_avg,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    return df.sort_values([config.data.group_column, config.data.date_column]).reset_index(drop=True)


def write_dataset(config: ExperimentConfig, output_path: Path | None = None) -> Path:
    """Genera el dataset y lo escribe como CSV (por defecto en data/raw/capacity_data.csv)."""
    df = generate_dataset(config)
    path = output_path or (config.paths.data_raw / config.data.raw_filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(
        "Dataset sintético escrito en %s (%d filas, %d sistemas)", path, len(df), config.synthetic_data.n_systems
    )
    return path


if __name__ == "__main__":
    cfg = ExperimentConfig.load()
    written_path = write_dataset(cfg)
    print(f"Dataset sintético generado: {written_path}")
