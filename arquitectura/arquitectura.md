# Arquitectura del sistema y capa de decisión

Este documento describe el sistema completo de capacity planning: qué está
implementado en este repositorio y qué es diseño futuro. La pieza central es
la capa de decisión (seccion 3), que NO está implementada a propósito: es
donde el forecast se convierte en dinero, y articularla bien vale más que
implementarla a medias.

## 1. El sistema completo

```mermaid
flowchart LR
    subgraph implementado [Implementado en este repo]
        A[Telemetria diaria<br/>cpu_avg, mem_avg por sistema] --> B[Features temporales<br/>src/features.py]
        B --> C[Modelo central<br/>LightGBM, MAE 3.6 pts]
        B --> D[Modelos cuantilicos<br/>p10 / p50 / p90]
        C --> E[Model registry<br/>models/ + card.json]
        D --> E
        E --> F[API de serving<br/>FastAPI + Podman]
        C --> G[Proyeccion what-if<br/>crecimiento compuesto]
        D --> G
        K[Backtesting de negocio<br/>src/backtest.py]
        D --> K
    end
    subgraph futuro [Diseño futuro]
        G --> H[Capa de decision<br/>optimizacion de costos]
        F --> H
        H --> I[Accion: comprar,<br/>reasignar, apagar]
        J[Costos por tipo de nodo<br/>+ penalizaciones SLA] --> H
        K -.valida.-> H
    end
```

Estado por componente:

| Componente | Estado | Donde |
|-----------|--------|-------|
| Ingesta y cache de datos | Implementado | src/data.py |
| Features temporales | Implementado | src/features.py |
| Modelo central + comparativa | Implementado | src/models.py, notebook 02 |
| Incertidumbre (cuantiles) | Implementado | src/models.py, notebook 04 |
| Interpretabilidad | Implementado | notebook 03 |
| Proyeccion what-if | Implementado | src/inference.py |
| Model registry | Implementado | src/registry.py |
| API de serving contenedorizada | Implementado | src/api.py, Containerfile |
| Backtesting de negocio | Implementado | src/backtest.py, notebook 06 |
| Feature store online | Diseño futuro | seccion 4 |
| Capa de decision | Diseño futuro | seccion 3 |

## 2. El trade-off de aprovisionamiento

Todo el sistema existe para optimizar una sola tension:

- **Sobre-aprovisionar** cuesta infraestructura ociosa: capital inmovilizado,
  energia y licencias de capacidad que nadie usa. Es un costo continuo,
  proporcional al exceso, y silencioso (nadie abre un incidente por un
  servidor al 30%).
- **Sub-aprovisionar** cuesta incidentes: degradacion de servicio, SLA
  incumplidos con penalizacion contractual, ingenieros apagando fuegos y
  compras de emergencia a peor precio y sin negociacion. Es un costo puntual,
  alto y visible.

El optimo no es "nunca saturar" (eso es sobre-aprovisionamiento infinito) ni
"comprar justo" (eso ignora la incertidumbre del forecast y los tiempos de
entrega). El optimo es el punto donde el costo marginal de una unidad extra de
capacidad iguala al costo esperado del incidente que esa unidad evita. Para
encontrarlo se necesita exactamente lo que este repo produce: una distribucion
de demanda futura (cuantiles), no un numero puntual. Con la distribucion, el
calculo es el clasico "newsvendor": el nivel de servicio optimo es
`Cu / (Cu + Co)`, donde Cu es el costo unitario de quedarse corto y Co el de
sobrar. Si un incidente cuesta 9 veces mas que la capacidad ociosa
equivalente, el nivel optimo es el percentil 90 - por eso la Fase 6.1
entrena un modelo p90 y no solo la media.

## 3. La capa de decision (diseño, no implementada)

### Inputs que necesitaria

| Input | Ejemplo | Fuente tipica |
|-------|---------|---------------|
| Forecast con incertidumbre por sistema | p50/p90 a 1-12 meses | este repo |
| Costo por unidad de capacidad | USD/mes por nodo de 32 vCPU | finanzas / cloud billing |
| Costo de incidente por saturacion | penalizacion SLA + horas de ingenieria | contratos + postmortems |
| Lead time de aprovisionamiento | 6-12 semanas hardware fisico, minutos en cloud | procurement |
| Restricciones | presupuesto trimestral, capacidad de datacenter | negocio |
| Granularidad de accion | se compra por nodo, no por punto de CPU | infraestructura |

### Que decidiria

- **Cuando comprar**: si el p90 proyectado cruza el umbral de saturacion
  dentro del lead time de compra mas un margen, emitir la orden ahora. La
  "pista de aterrizaje" de `months_to_threshold` con base p90 es exactamente
  este disparador; falta atarlo al lead time y al calendario de presupuesto.
- **Cuanto comprar**: la cantidad que lleva la probabilidad de saturacion en
  el horizonte al nivel de servicio objetivo (newsvendor con los costos de la
  tabla), redondeada a la granularidad de nodo.
- **Cuando reasignar en vez de comprar**: si un sistema tiene pista corta y
  otro va sobrado (p90 muy bajo el umbral por meses), mover carga o capacidad
  es gratis comparado con comprar. Requiere el forecast de TODOS los sistemas
  a la vez - otra razon para el modelo global.
- **Cuando apagar**: sistemas cuyo p90 lleva meses bajo un umbral de
  subutilizacion son candidatos a consolidacion. El mismo forecast que
  anticipa saturacion identifica desperdicio.

### Por que no se implementa aqui

Los costos (columna "fuente tipica") son datos de negocio que este proyecto no
tiene y no puede inventar sin convertir el ejercicio en ficcion. La interfaz
si queda definida: la capa consume el output de `predict_quantiles` y
`months_to_threshold`, ambos ya implementados y testeados.

## 4. Feature store (diseño futuro)

La API actual recibe las features ya construidas: el cliente debe conocer los
lags. En el sistema completo, un feature store online mantendria la ventana
movil de telemetria por sistema (los ultimos 30 dias bastan para todos los
lags configurados) y la API construiria las features server-side con el MISMO
codigo de `src/features.py` - la unica forma de garantizar que entrenamiento
y serving no diverjan (training-serving skew).

## 5. Backtesting como validacion de negocio (implementado)

El MAE valida el modelo; no valida el sistema. La pregunta de negocio es:
"si este sistema hubiera estado en produccion, ¿que habria pasado?". El
protocolo, implementado en `src/backtest.py` y ejecutado en
`notebooks/06_backtest_negocio.ipynb`:

1. Rolling origin: en cada origen de decision t se entrena SOLO con historia
   que termina lead_time periodos antes de t (el target del backtest, maximo
   de uso en la ventana futura, mira hacia adelante: entrenar mas cerca del
   origen filtraria futuro - propiedad verificada en tests/test_backtest.py).
2. En cada origen, el modelo cuantilico pesimista (p90) predice el maximo de
   uso dentro del lead time y alerta si cruza el umbral de saturacion.
3. Se mide en unidades de negocio, no de ML:
   - De las saturaciones reales, ¿que porcentaje se anticipo con al menos el
     lead time de aviso? ¿Con cuanto aviso mediano?
   - ¿Cuantas falsas alarmas (alertas que la realidad no justifico)?
   - Costo total de la politica del modelo (alertas como acciones
     planificadas + incidentes no anticipados) contra dos politicas ingenuas:
     "reaccionar cuando satura" y "actuar en cada decision".

Los costos son relativos (config `backtest`: incidente = 5x accion
planificada, coherente con operar al p90 por el criterio newsvendor de la
seccion 2). Los resultados numericos sobre el dataset sintetico y sobre el
trace real de Alibaba estan en el notebook 06, incluidas dos limitaciones
honestas: los eventos puramente aleatorios no son anticipables por ningun
modelo, y los arboles no extrapolan por encima del maximo historico (una
rampa que cruza el umbral por primera vez se detecta tarde).
