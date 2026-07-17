# Capacity Planning ML - Sistema de Predicción de Recursos

Proyecto de Machine Learning supervisado para predecir el uso futuro de recursos
(CPU y memoria promedio) por sistema, utilizando features temporales.

## Estructura del proyecto

```
proyecto-ml/
├── configs/
│   ├── experiment.yaml           # configuración: datos sintéticos (diarios)
│   └── experiment_alibaba.yaml   # configuración: datos reales Alibaba (horarios)
├── data/
│   ├── raw/                 # datos crudos (no versionados)
│   └── processed/           # datos procesados / caché Parquet
├── arquitectura/
│   └── arquitectura.md      # sistema completo y capa de decisión (Fase 6.4)
├── models/                  # model registry: versiones + model cards (no versionado)
├── notebooks/
│   ├── 01_eda.ipynb         # exploración de datos
│   ├── 02_modelado.ipynb    # comparativa de modelos
│   ├── 03_interpretabilidad.ipynb  # SHAP y feature importance
│   ├── 04_incertidumbre.ipynb      # cuantiles, cobertura y decision p90
│   ├── 05_datos_reales.ipynb       # validación con datos reales (Alibaba)
│   └── 06_backtest_negocio.ipynb   # backtesting rolling-origin en unidades de negocio
├── src/
│   ├── config.py            # carga de configuración (YAML + .env)
│   ├── synthetic_data.py    # generador de datos sintéticos (reemplazable, ver más abajo)
│   ├── prepare_alibaba.py   # descarga y preprocesa datos reales de Alibaba
│   ├── data.py              # carga y caché de datos
│   ├── features.py          # ingeniería de features
│   ├── models.py            # interfaz uniforme de modelos (media + cuantiles)
│   ├── evaluation.py        # métricas y validación temporal
│   ├── inference.py         # predicción batch y simulación what-if
│   ├── backtest.py          # backtesting de negocio (rolling-origin)
│   ├── registry.py          # model registry: versionado + model cards
│   ├── train.py             # entrena y registra los modelos finales
│   └── api.py               # API de serving (FastAPI)
├── tests/                   # tests unitarios
├── Containerfile            # imagen de serving para Podman
├── requirements.txt         # dependencias de desarrollo
├── requirements-serving.txt # subconjunto minimo para la imagen de serving
├── .env.example             # plantilla de variables de entorno
└── README.md
```



## Configuración rápida



### Requisitos previos

- Python 3.12+
- WSL (Ubuntu) recomendado en Windows



### Instalación

```bash
# 1. Clonar / navegar al proyecto
cd proyecto-ml

# 2. Crear entorno virtual
python3 -m venv .venv
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Configurar variables de entorno
cp .env.example .env
# Editar .env según sea necesario

# 5. Generar datos (ver sección "Datos sintéticos vs. reales" más abajo)
python -m src.synthetic_data
```



### Ejecución

```bash
# Ejecutar tests
pytest tests/ -v

# Abrir notebooks
jupyter lab notebooks/
```



## Diseño de configuración

Toda la parametrización del experimento vive en `configs/experiment.yaml`.
Las variables sensibles o de entorno se leen de `.env`. La jerarquía de
precedencia es: **variable de entorno > .env > YAML > default**.

Esto permite:

- Reproducibilidad: el YAML es versionado en git.
- Flexibilidad: CI o un orquestador puede inyectar overrides sin modificar archivos.
- Seguridad: secretos nunca tocan el repositorio.



## Fases del proyecto


| Fase | Descripción                                | Estado      |
| ---- | ------------------------------------------ | ----------- |
| 0    | Configuración                              | Completada  |
| 1    | Datos y features                           | Completada  |
| 2    | Modelado comparativo                       | Completada  |
| 3    | Interpretabilidad                          | Completada  |
| 4    | Capa de inferencia                         | Completada  |
| 6.1  | Incertidumbre (regresión cuantílica)       | Completada  |
| 6.2  | Serving contenedorizado (FastAPI + Podman) | Completada  |
| 6.3  | Model registry                             | Completada  |
| 6.4  | Capa de decisión (diseño)                  | Documentada |
| 5    | Tests y cierre                             | Completada  |
| 7    | Validación con datos reales (Alibaba)      | Completada  |
| 7.1  | Backtesting de negocio (rolling-origin)    | Completada  |




## Resultados principales (datos sintéticos)

- Mejor modelo: **LightGBM** en ambos targets, seleccionado por MAE de
validación cruzada temporal (5 folds, `TimeSeriesSplit` sobre fechas únicas).
- MAE de test final (30 días reservados): ~3.6 puntos porcentuales en `cpu_avg`
y `mem_avg`, consistente con la CV (sin señal de sobreajuste).
- Interpretabilidad (SHAP): el consumo de mañana se explica sobre todo por el
lag de 28 días (nivel + fase semanal + fase mensual en una sola feature) y el
valor de ayer. Detalle en `notebooks/03_interpretabilidad.ipynb`.
- Incertidumbre: modelos cuantílicos p10/p50/p90 (LightGBM con
`objective="quantile"`); cobertura empírica del intervalo p10-p90 en test:
72.5% contra 80% nominal, reportada y discutida en
`notebooks/04_incertidumbre.ipynb`. Para decisiones de compra, el numero
relevante es el p90 (peor caso razonable), no la media.
- Backtesting de negocio (`notebooks/06_backtest_negocio.ipynb`): validación
rolling-origin en unidades de decisión, no de ML. Hallazgo central: el
mismo modelo con MAE excelente anticipa solo el 10% de las saturaciones del
sintético (eventos aleatorios: no anticipables por diseño) y el 100% de las
del trace real de Alibaba con 18h de aviso mediano - pero ahí la memoria
vive tan pegada al umbral que la política degenera en "actuar siempre"
(76% falsas alarmas). El backtest cuantifica lo que el MAE oculta.



## Capa de inferencia

`src/inference.py` expone tres funciones, todas vectorizadas:

- `predict_batch(model, feature_df, config)`: predicción sobre la matriz
completa en UNA llamada a `predict`, sin loops por fila.
- `simulate_growth(base_usage, growth_rates, n_months)`: proyección what-if de
crecimiento compuesto en forma cerrada (`uso(t) = base * (1+g)^t`) con
broadcasting de numpy sobre el cubo sistemas x tasas x meses.
- `months_to_threshold(base_usage, growth_rates, threshold)`: meses hasta cruzar
el umbral de saturación, despejado en forma cerrada (sin simular mes a mes).

La equivalencia numérica entre las versiones vectorizadas y una implementación
naive de referencia (loops explícitos) está garantizada por tests
(`tests/test_inference.py`). Parámetros (tasas, horizonte, umbral) en
`configs/experiment.yaml`, sección `inference`.

## Model registry y entrenamiento

Los modelos no se guardan como .pkl sueltos: `src/registry.py` versiona cada
modelo en `models/<version>/` junto a una model card en JSON con la metadata
para auditarlo (fecha, features, métricas de test, hash SHA-256 de los datos,
versiones de librerias). Sin MLflow: para un solo proyecto, un directorio
versionado mas JSON cumple lo mismo con cero dependencias nuevas.

```bash
# Entrena el modelo central + cuantiles por target y los registra
python -m src.train

# Inspeccionar el registry desde Python
from src.registry import list_models, load_latest
```



## API de serving

`src/api.py` expone dos endpoints (FastAPI):

- `GET /health`: estado + versión exacta de los modelos cargados.
- `POST /predict`: recibe filas de features y responde media + p10/p50/p90
por fila. Valida las features del request contra la model card.

```bash
# Local (requiere modelos registrados: python -m src.train)
uvicorn src.api:app --host 0.0.0.0 --port 8000

curl -s localhost:8000/health
```



### Contenedor (Podman)

El `Containerfile` empaqueta la API: multi-stage (la imagen final no lleva
pip cache ni toolchain), usuario no root con permisos de grupo 0 (compatible
con el modelo de UID arbitrario de OpenShift) y los modelos del registry
horneados en la imagen (la versión del modelo queda atada a la versión de la
imagen, auditable via `/health`).

```bash
python -m src.train                              # poblar models/
podman build -t capacity-planning-api .
podman run --rm -p 8000:8000 capacity-planning-api
curl -s localhost:8000/health
```

Nota: si el DNS del host esta roto o restringido (comun en WSL o redes
corporativas), agregar `--dns 8.8.8.8` tanto al `build` como al `run`.

## Datos: estrategia dual (sintéticos + reales)

El proyecto usa **dos datasets** para validar el pipeline:

### Dataset sintético (3 años, diario)

`src/synthetic_data.py` genera un CSV con el esquema del proyecto:


| Columna     | Descripción                                           |
| ----------- | ----------------------------------------------------- |
| `date`      | fecha (diaria)                                        |
| `system_id` | identificador del sistema (`sys_000`, `sys_001`, ...) |
| `cpu_avg`   | uso promedio de CPU (%)                               |
| `mem_avg`   | uso promedio de memoria (%)                           |


El generador construye cada serie como la suma de cinco componentes -base,
tendencia, estacionalidad semanal, estacionalidad mensual, ruido y eventos de
saturación ocasionales- todos parametrizados en `configs/experiment.yaml`
(sección `synthetic_data`) y con semilla fija (`reproducibility.random_seed`)
para reproducibilidad. El detalle de qué patrón inyecta cada parámetro está
documentado en el docstring de `src/synthetic_data.py`, y se verifica
numéricamente en `tests/test_synthetic_data.py` y visualmente en
`notebooks/01_eda.ipynb`.

### Dataset real: Alibaba Cluster Trace 2018 (8 días, horario)

Telemetría real de producción de un cluster de Alibaba (~4000 máquinas, 8 días,
muestreo cada ~10 segundos). El script `src/prepare_alibaba.py` descarga,
resamplea a promedios por hora y selecciona 25 máquinas representativas.

```bash
python -m src.prepare_alibaba
```

La config correspondiente (`configs/experiment_alibaba.yaml`) adapta lags y
ventanas a horas en vez de días. El mismo pipeline corre sin cambios de código.
La comparativa completa está en `notebooks/05_datos_reales.ipynb`.

**Fuente y citación:**

> Lu, C., Ye, K., Xu, G., Xu, C., & Bai, T. (2019). *"Who Limits the Resource
> Efficiency of My Datacenter: An Analysis of Alibaba Datacenter Traces."*
> IEEE/ACM International Symposium on Quality of Service (IWQoS).
> [https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018)



### Arquitectura config-driven

Basta con cambiar `raw_filename` y los parámetros de features en el YAML para
apuntar a cualquier dataset con el esquema `(date, system_id, cpu_avg, mem_avg)`.
Ningún archivo de `src/` necesita cambiar.

## Puesta en producción

Lo que ya existe (Fases 6.1-6.3): incertidumbre cuantificada (p10/p50/p90 con
cobertura verificada), model registry con model cards auditables, y una API
contenedorizada que sirve predicciones con la versión del modelo trazable
desde `/health`. El diseño del sistema completo, incluida la capa de decisión que traduce el forecast en ordenes de compra/reasignación y el backtesting en unidades de negocio, se encuentra en [arquitectura/arquitectura.md](arquitectura/arquitectura.md).

Los siguientes pasos reales, en orden de valor:

1. **Datos reales**: hecho - validado con Alibaba Cluster Trace 2018
  (`notebooks/05_datos_reales.ipynb`) y backtesteado en unidades de negocio
   (`notebooks/06_backtest_negocio.ipynb`).
2. **Capa de decisión**: implementar el diseño de arquitectura.md cuando
  existan los inputs de costos (USD por nodo, penalizaciones SLA, lead
   times). Es donde el sistema empieza a pagar por si mismo.
3. **Backtesting de negocio**: hecho - implementado en `src/backtest.py` y
  ejecutado sobre ambos datasets en `notebooks/06_backtest_negocio.ipynb`
   (protocolo y hallazgos en arquitectura/arquitectura.md, seccion 5).
4. **Calibración de intervalos**: conformal prediction sobre un bloque
  temporal de calibración para cerrar la brecha de cobertura (72.5% vs 80%).
5. **Operación**: reentrenamiento programado (el registry ya versiona),
  monitoreo de drift (el hash de datos de la model card detecta cambios de
   dataset), y despliegue en OpenShift (la imagen ya cumple los requisitos de
   UID arbitrario).

---

> **Nota**: Los datos crudos (sintéticos y reales) no se incluyen en el
> repositorio. Para generarlos: `python -m src.synthetic_data` (sintéticos)
> y `python -m src.prepare_alibaba` (reales, descarga automática ~1.7 GB).

