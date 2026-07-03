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
    end
    subgraph futuro [Diseño futuro]
        G --> H[Capa de decision<br/>optimizacion de costos]
        F --> H
        H --> I[Accion: comprar,<br/>reasignar, apagar]
        J[Costos por tipo de nodo<br/>+ penalizaciones SLA] --> H
        K[Backtesting de negocio] -.valida.-> H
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
| Feature store online | Diseño futuro | seccion 4 |
| Capa de decision | Diseño futuro | seccion 3 |
| Backtesting de negocio | Diseño futuro | seccion 5 |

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

## 5. Backtesting como validacion de negocio

El MAE valida el modelo; no valida el sistema. La pregunta de negocio es:
"si este sistema hubiera estado en produccion el año pasado, ¿que habria
pasado?". El protocolo:

1. Recorrer la historia con ventana movil: entrenar solo con datos hasta el
   mes M, congelar, y decidir (con la capa de decision) que se compraria.
2. Avanzar al mes M+1 y repetir hasta agotar la historia.
3. Medir en unidades de negocio, no de ML:
   - De las saturaciones reales, ¿que porcentaje se anticipo con al menos N
     semanas de aviso (el lead time de compra)?
   - ¿Cuantas falsas alarmas (compras que la demanda real no justifico)?
   - Costo total de la politica (capacidad + incidentes) contra las politicas
     ingenuas: "comprar cuando satura" y "sobre-aprovisionar 2x siempre".

El resultado que justifica el sistema no es "MAE de 3.6 puntos" sino
"habria anticipado el 85% de las saturaciones con 8 semanas de aviso, con un
15% de falsas alarmas, ahorrando X% contra la politica actual". La
infraestructura para este backtest ya existe en parte: el split temporal de
`src/evaluation.py` es la version de un solo corte; el backtest es ese mismo
corte repetido en ventana movil.
