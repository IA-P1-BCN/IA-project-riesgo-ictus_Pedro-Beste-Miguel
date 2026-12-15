# Imagen de la app de riesgo de ictus con el paquete del modelo dentro (RF-15, #24).
# Construir:  docker build -t riesgo-ictus .
# Ejecutar:   docker run --rm -p 8501:8501 riesgo-ictus
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencias primero: la capa se reutiliza mientras no cambie requirements-app.txt.
COPY requirements-app.txt ./
RUN pip install -r requirements-app.txt

# Código de la app y paquete del modelo (ver .dockerignore: no entran datos ni secretos).
COPY src/ ./src/
COPY app/ ./app/
COPY modelos/ ./modelos/

# Valores no sensibles que exige src/config.py. Se pueden sobrescribir con -e en docker run.
# El CSV del dataset y MLflow no se usan en la app; las rutas apuntan a sitios válidos.
ENV DATA_PATH=data/stroke_dataset.csv \
    MODEL_DIR=modelos \
    DATABASE_PATH=data/predicciones.db \
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db \
    MLFLOW_EXPERIMENT_NAME=riesgo_ictus \
    RANDOM_SEED=42

# Usuario sin privilegios. Solo data/ es escribible (base SQLite de predicciones).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data \
    && chown -R app:app /app/data
USER app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
