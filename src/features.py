"""
Módulo de ingeniería de features.

Incluye:
- Features de calendario (día de la semana, mes, trimestre, etc.)
- Lags temporales de cada variable objetivo
- Medias y desviaciones móviles (rolling), calculadas SOLO con información
  pasada para evitar fuga de información (ver docstring de `add_rolling_features`)
- Tendencia: índice temporal numérico (y sus potencias, según `trend_order`)

Todas las funciones agrupan por `config.data.group_column` para no mezclar
información entre sistemas distintos.
"""

from __future__ import annotations

import pandas as pd

from src.config import ExperimentConfig

# Cada feature de calendario, con qué patrón de consumo captura:
#
# - day_of_week (0=lunes..6=domingo): el uso de recursos sigue el ritmo de la
#   actividad humana y de los jobs programados semanalmente; un servidor de
#   aplicaciones corporativo carga distinto un martes que un domingo.
# - month (1..12): estacionalidad anual - cierres contables, campañas,
#   períodos académicos. Con ~3 años de historia hay suficientes repeticiones
#   para que un modelo la aproveche.
# - quarter (1..4): versión más gruesa de month; útil para ciclos de negocio
#   trimestrales (cierres de quarter) con menos riesgo de sobreajuste que
#   12 niveles de month cuando la historia es corta.
# - is_weekend (0/1): caso particular de day_of_week tan común que merece su
#   propio flag binario - los modelos lineales lo aprovechan directamente sin
#   tener que reconstruirlo a partir del entero day_of_week.
# - day_of_month (1..31): procesos batch mensuales (facturación, respaldos,
#   reportes) suelen anclarse a días fijos del mes (el 1, el 15, fin de mes).
# - hour_of_day (0..23): para datos con granularidad sub-diaria, captura el
#   ciclo intradiario (carga nocturna de batch vs. actividad diurna de
#   usuarios). Solo útil cuando el dataset tiene timestamps con hora.
_CALENDAR_FEATURE_BUILDERS = {
    "day_of_week": lambda dates: dates.dt.dayofweek,
    "month": lambda dates: dates.dt.month,
    "quarter": lambda dates: dates.dt.quarter,
    "is_weekend": lambda dates: (dates.dt.dayofweek >= 5).astype(int),
    "day_of_month": lambda dates: dates.dt.day,
    "hour_of_day": lambda dates: dates.dt.hour,
}


def add_calendar_features(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """
    Añade las columnas de calendario listadas en `config.features.calendar_features`.

    Qué capturan: los ciclos de consumo ligados al calendario (semana laboral,
    mes contable, trimestre de negocio) que se repiten independientemente del
    nivel histórico de la serie. Son las únicas features conocidas de antemano
    para cualquier fecha futura, por lo que no pierden precisión al predecir
    horizontes largos - a diferencia de lags y rolling, que dependen de
    observaciones recientes. Ver el detalle por feature en el comentario de
    `_CALENDAR_FEATURE_BUILDERS`.
    """
    df = df.copy()
    dates = df[config.data.date_column]
    for name in config.features.calendar_features:
        if name not in _CALENDAR_FEATURE_BUILDERS:
            raise ValueError(
                f"Feature de calendario desconocida: '{name}'. "
                f"Disponibles: {sorted(_CALENDAR_FEATURE_BUILDERS)}"
            )
        df[name] = _CALENDAR_FEATURE_BUILDERS[name](dates)
    return df


def add_lag_features(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """
    Añade columnas rezagadas (lag) de cada variable objetivo.

    `{col}_lag_{k}` es el valor de `col` hace k días para el mismo sistema.

    Qué capturan: la autocorrelación de la serie - el uso de recursos de un
    sistema es fuertemente persistente (el mejor predictor simple del consumo
    de mañana es el de hoy). Cada horizonte de lag aporta información distinta:
    lag 1 captura el nivel inmediato; lag 7 y 14, el mismo día de semanas
    anteriores (refuerza el ciclo semanal); lag 28, el mismo punto del ciclo
    mensual. Los períodos exactos vienen de `config.features.lag_periods`.

    Un lag es seguro por construcción respecto a fuga de información (k >= 1
    días atrás nunca incluye el valor que se busca predecir), a diferencia de
    las ventanas móviles - ver `add_rolling_features`.
    """
    df = df.copy()
    group_col = config.data.group_column
    for col in config.data.target_columns:
        for lag in config.features.lag_periods:
            df[f"{col}_lag_{lag}"] = df.groupby(group_col)[col].shift(lag)
    return df


def _shifted_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """Media móvil de `window` días usando solo información pasada."""
    return series.shift(1).rolling(window).mean()


def _shifted_rolling_std(series: pd.Series, window: int) -> pd.Series:
    """Desviación estándar móvil de `window` días usando solo información pasada."""
    return series.shift(1).rolling(window).std()


def add_rolling_features(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """
    Añade medias y desviaciones móviles de cada variable objetivo.

    Qué capturan:
    - `{col}_rollmean_{w}`: el nivel reciente de la serie promediando los `w`
      días anteriores. A diferencia de un lag puntual, suaviza el ruido diario:
      es la estimación robusta de "cuánto está consumiendo este sistema
      últimamente", que es la base sobre la que se proyecta el crecimiento.
    - `{col}_rollstd_{w}`: la volatilidad reciente. Un sistema estable y uno
      errático pueden tener la misma media, pero su riesgo de saturación es
      distinto; la desviación móvil también sube cuando hubo eventos de
      saturación recientes, señal relevante para capacity planning.
    Las ventanas (`config.features.rolling_windows`) mezclan corto plazo (7d)
    y mediano plazo (14d, 30d) para dar contexto a distintas escalas.

    FUGA DE INFORMACIÓN (leakage) - por qué se usa `shift(1)` antes de `rolling`:
    si la ventana móvil en la fila `t` incluyera el valor de `t`, el modelo
    vería en entrenamiento una estadística que en producción no puede calcular
    sin conocer ya el target que intenta predecir (el valor de hoy formaría
    parte del promedio que "predice" hoy). Es el error de fuga más común en
    series de tiempo y produce métricas de validación optimistas que no se
    replican en producción. Por eso `{col}_rollmean_{w}` en la fila `t` es el
    promedio de los `w` días *anteriores* a `t`, nunca incluye `t`.
    """
    df = df.copy()
    group_col = config.data.group_column
    for col in config.data.target_columns:
        for window in config.features.rolling_windows:
            df[f"{col}_rollmean_{window}"] = df.groupby(group_col)[col].transform(_shifted_rolling_mean, window)
            df[f"{col}_rollstd_{window}"] = df.groupby(group_col)[col].transform(_shifted_rolling_std, window)
    return df


def add_trend_features(df: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
    """
    Añade un índice temporal numérico (`time_index`) y sus potencias hasta
    `config.features.trend_order`.

    Qué captura: la tendencia de largo plazo. Es LA feature del problema de
    capacity planning: un sistema cuyo uso crece sostenidamente agotará su
    capacidad en algún momento, y esa deriva es distinta de la autocorrelación
    de corto plazo que capturan lags y rolling (que solo "arrastran" el nivel
    reciente). Con `time_index` un modelo lineal puede extrapolar crecimiento
    hacia adelante; `trend_order > 1` añade potencias (t², ...) para capturar
    aceleración o desaceleración del crecimiento si la hubiera.

    `time_index` cuenta los días transcurridos desde la fecha mínima de TODO
    el dataset (no por sistema), de modo que sea comparable entre sistemas.
    """
    df = df.copy()
    origin = df[config.data.date_column].min()
    time_index = (df[config.data.date_column] - origin).dt.days
    for order in range(1, config.features.trend_order + 1):
        col_name = "time_index" if order == 1 else f"time_index_pow{order}"
        df[col_name] = time_index**order
    return df


def get_feature_columns(df: pd.DataFrame, config: ExperimentConfig) -> list[str]:
    """
    Devuelve las columnas de `df` que pueden usarse como features (matriz X).

    Excluye la columna de fecha (los modelos consumen features de calendario,
    no el timestamp crudo) y las variables objetivo SIN rezago: al predecir
    cpu_avg del día t, ni cpu_avg(t) ni mem_avg(t) pueden ser features - ambos
    son valores del mismo día que en producción aún no se han observado. Las
    versiones rezagadas (lags, rolling) sí quedan incluidas, para ambas
    métricas: el pasado de mem_avg es información legítima para predecir
    cpu_avg. `group_column` (system_id) se incluye; los modelos la codifican
    one-hot (ver src/models.py).
    """
    excluded = {config.data.date_column, *config.data.target_columns}
    return [c for c in df.columns if c not in excluded]


def build_feature_matrix(df: pd.DataFrame, config: ExperimentConfig, dropna: bool = True) -> pd.DataFrame:
    """
    Orquesta la ingeniería de features completa: calendario, lags, rolling y tendencia.

    Parámetros
    ----------
    dropna : bool
        Si True (default), elimina las filas iniciales de cada sistema que no
        alcanzan a tener suficiente historia para calcular todos los lags y
        ventanas móviles (quedan en NaN). Esas filas no deben usarse para
        entrenar ni evaluar modelos; `dropna=False` solo sirve para inspección.
    """
    df = add_calendar_features(df, config)
    df = add_lag_features(df, config)
    df = add_rolling_features(df, config)
    df = add_trend_features(df, config)

    if dropna:
        feature_cols = [c for c in df.columns if ("_lag_" in c or "_rollmean_" in c or "_rollstd_" in c)]
        df = df.dropna(subset=feature_cols).reset_index(drop=True)

    return df
