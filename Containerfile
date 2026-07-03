# Containerfile de la API de serving (Fase 6.2). Build con Podman:
#
#   python -m src.train        # primero: poblar models/ (el registry)
#   podman build -t capacity-planning-api .
#   podman run --rm -p 8000:8000 capacity-planning-api
#
# Decisiones:
# - Multi-stage: el stage de build compila/instala dependencias en un venv;
#   la imagen final solo copia el venv resultante (sin pip cache ni toolchain).
# - Los modelos entrenados (models/) se hornean en la imagen: la hace
#   autocontenida e inmutable (la version del modelo va atada a la version de
#   la imagen, auditable via /health). La alternativa (montar models/ como
#   volumen) desacopla despliegues de reentrenos, pero pierde esa trazabilidad.
# - Usuario no root con archivos en grupo 0 y permisos de grupo: compatible
#   con el modelo de OpenShift de UID arbitrario en runtime.

FROM docker.io/library/python:3.12-slim AS builder

COPY requirements-serving.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements-serving.txt

FROM docker.io/library/python:3.12-slim

# libgomp1: runtime de OpenMP que LightGBM necesita y la imagen slim no trae
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY src/ src/
COPY configs/ configs/
COPY models/ models/

# Permisos aptos para UID arbitrario (OpenShift): dueño de grupo 0, g=u
RUN chgrp -R 0 /app && chmod -R g=u /app
USER 1001

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
