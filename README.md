# Riesgo de ictus: redes neuronales y MLOps

Prototipo que recibe los datos de un paciente y lo clasifica (ictus sí / no) antes de la consulta médica,
con un informe de rendimiento que justifica si el modelo se puede dar por bueno.

> El dataset indica si el paciente **tuvo** un ictus, no un riesgo futuro. Es un problema de clasificación,
> no de pronóstico.

## Métrica principal

Solo un 5 % de los pacientes tiene ictus. Un modelo que diga siempre «no» acierta el 95 % de las veces, así que
**la accuracy no sirve para decidir**. La métrica principal es el **recall de la clase positiva**, sin que la
precisión se hunda. También se reportan precisión, F1 y AUC-ROC.

## Requisitos

- Python **3.12** (probado con 3.12.x en Windows).
- Git.
- Docker (solo para la versión dockerizada).

## Instalación

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copiar `.env.example` a `.env` y ajustar las rutas si hace falta. El fichero `.env` no se sube a Git.

## Datos

El CSV del dataset debe estar en `data/stroke_dataset.csv`. No se versiona (ver `.gitignore`).
Descripción de las columnas: [Stroke Prediction Dataset en Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## Estructura

```
data/          CSV del dataset (no versionado)
notebooks/     EDA y exploración (01_eda_y_modelos.ipynb)
src/           preprocesado.py (preprocesado único), train.py (entrenamiento y MLflow)
app/           streamlit_app.py (formulario de paciente y predicción)
modelos/       modelo final, preprocesado y configuración (versionado)
tests/         pytest (preprocesado y app)
specs/         requisitos y criterios de evaluación
```

## Uso

```powershell
python -m src.train --modelo modulo:fabrica --config .env                       # entrenar y registrar un candidato en MLflow
mlflow ui                                 # ver experimentos (http://127.0.0.1:5000)
streamlit run app/streamlit_app.py        # lanzar la app en local
pytest                                    # tests
```

## Informe de rendimiento

_Pendiente: se completará con los resultados en test (recall, precisión, F1, AUC-ROC, matriz de confusión,
variables más influyentes y diferencia train/test)._

## Regla de elección del modelo

_Pendiente: se acordará por el equipo antes de los experimentos finales. Ver `specs/evaluacion.md`._

## Tratamiento del desbalance

Se usa `class_weight` en el entrenamiento y ajuste del umbral de decisión sobre validación (precisión mínima del 20 %).
Sin sobremuestreo. Decisión, alternativas descartadas y riesgos en [ADR-001](specs/adr-001-tratamiento-desbalance.md).

## Despliegue

_Pendiente: versión dockerizada y despliegue en Render, a definir._

## Equipo

_Pendiente: nombres y reparto de tareas._
