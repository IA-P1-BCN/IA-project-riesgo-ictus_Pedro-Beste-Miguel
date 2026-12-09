## Resumen del cambio
<!-- Explica en 2-3 líneas qué hiciste en esta PR y por qué -->

Closes #

## Tipo de cambio
- [ ] Datos / EDA (`notebooks/`, `src/datos.py`)
- [ ] Preprocesado (`src/preprocesado.py`)
- [ ] Modelos y entrenamiento (`src/modelos.py`, `src/train.py`, `src/config.py`)
- [ ] Evaluación e informe (`src/evaluacion.py`, `specs/`)
- [ ] Paquete del modelo (`src/paquete.py`, `modelos/`)
- [ ] App Streamlit (`app/`)
- [ ] Tests (`tests/`)
- [ ] Docker / despliegue
- [ ] Documentación (`README.md`, `AGENTS.md`)
- [ ] Otro:

## Validaciones realizadas
- [ ] No se usa el conjunto de test para elegir modelo, hiperparámetros ni umbral
- [ ] Sin fuga de datos: el preprocesado y el sobremuestreo se ajustan solo con train
- [ ] El preprocesado sigue en `src/preprocesado.py` y lo usan tanto train como la app
- [ ] Semillas fijas y sin rutas absolutas ni secretos en el código
- [ ] Las métricas de los experimentos son las mismas (recall, precisión, F1, AUC-ROC)
- [ ] `pytest` pasa sin errores *(si aplica)*
- [ ] `python src/train.py` ejecutado sin errores y run registrado en MLflow *(si aplica)*
- [ ] `streamlit run app/streamlit_app.py` probado: validación de rangos y predicción *(si aplica)*

## Evidencia rápida
<!-- Pega la salida de pytest, las métricas de validación (y test solo si el cambio lo exige), el run_id de MLflow o capturas de la app -->
