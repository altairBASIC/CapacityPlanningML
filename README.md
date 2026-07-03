# Capacity Planning ML - Sistema de Predicción de Recursos

Proyecto de Machine Learning supervisado para predecir el uso futuro de recursos
(CPU y memoria promedio) por sistema, utilizando features temporales.

## Estructura del proyecto

```
proyecto-ml/
├── configs/
│   └── experiment.yaml      # configuración central del experimento
├── data/
│   ├── raw/                 # datos crudos (no versionados)
│   └── processed/           # datos procesados / caché Parquet
├── informe/                 # informe final del proyecto
├── notebooks/
│   ├── 01_eda.ipynb         # exploración de datos
│   ├── 02_modelado.ipynb    # comparativa de modelos
│   └── 03_interpretabilidad.ipynb  # SHAP y feature importance
├── src/
│   ├── config.py            # carga de configuración (YAML + .env)
│   ├── synthetic_data.py    # generador de datos sintéticos (reemplazable, ver más abajo)
│   ├── data.py              # carga y caché de datos
│   ├── features.py          # ingeniería de features
│   ├── models.py            # interfaz uniforme de modelos
│   ├── evaluation.py        # métricas y validación temporal
│   └── inference.py         # predicción batch y simulación what-if
├── tests/                   # tests unitarios
├── .env.example             # plantilla de variables de entorno
├── requirements.txt         # dependencias del proyecto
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

| Fase | Descripción | Estado |
|------|------------|--------|
| 0 | Configuración | Completada |
| 1 | Datos y features | Completada |
| 2 | Modelado comparativo | Completada |
| 3 | Interpretabilidad | Completada |
| 4 | Capa de inferencia | Completada |
| 5 | Tests y cierre | Pendiente |

## Resultados principales (datos sintéticos)

- Mejor modelo: **LightGBM** en ambos targets, seleccionado por MAE de
  validación cruzada temporal (5 folds, `TimeSeriesSplit` sobre fechas únicas).
- MAE de test final (30 días reservados): ~3.6 puntos porcentuales en `cpu_avg`
  y `mem_avg`, consistente con la CV (sin señal de sobreajuste).
- Interpretabilidad (SHAP): el consumo de mañana se explica sobre todo por el
  lag de 28 días (nivel + fase semanal + fase mensual en una sola feature) y el
  valor de ayer. Detalle en `notebooks/03_interpretabilidad.ipynb`.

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

## Datos sintéticos vs. reales

Todavía no existe el dataset real de producción. Mientras tanto, `src/synthetic_data.py`
genera un CSV con el mismo esquema que se espera del dataset real:

| Columna | Descripción |
|---------|-------------|
| `date` | fecha (diaria) |
| `system_id` | identificador del sistema (`sys_000`, `sys_001`, ...) |
| `cpu_avg` | uso promedio de CPU (%) |
| `mem_avg` | uso promedio de memoria (%) |

El generador construye cada serie como la suma de cinco componentes -base,
tendencia, estacionalidad semanal, estacionalidad mensual, ruido y eventos de
saturación ocasionales- todos parametrizados en `configs/experiment.yaml`
(sección `synthetic_data`) y con semilla fija (`reproducibility.random_seed`)
para reproducibilidad. El detalle de qué patrón inyecta cada parámetro está
documentado en el docstring de `src/synthetic_data.py`, y se verifica
numéricamente en `tests/test_synthetic_data.py` y visualmente en
`notebooks/01_eda.ipynb`.

**Para reemplazar por datos reales**: basta con colocar el CSV real (mismo
esquema de columnas) en `data/raw/capacity_data.csv` - ningún otro archivo de
`src/` necesita cambiar, porque `src/data.py` no sabe ni le importa si el CSV
vino del generador o de producción.

## Trabajo futuro: puesta en producción

*(Se completará en Fase 5)*

---

> **Nota**: Los datos reales no se incluyen en el repositorio. El CSV
> versionado (si lo hay) es siempre sintético; ver sección anterior.
