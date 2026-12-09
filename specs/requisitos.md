# Requisitos del proyecto

Fuente: `INSTRUCCIONES.md`. Este documento traduce el encargo a requisitos verificables.
Alcance de esta entrega: **hasta el nivel avanzado** (esencial + medio + avanzado).

## Hitos

| # | Hito | Criterio de cumplimiento |
|---|------|--------------------------|
| 1 | Repositorio, Kanban, EDA corto, baseline scikit-learn | Repo con ramas y commits; tablero creado; EDA con distribución del target, nulos y variables relacionadas; métricas del baseline en test |
| 2 | Red neuronal densa con Keras | Modelo entrenado con validación; tabla comparativa con el baseline |
| 3 | Experimentos en MLflow (>= 5) | 5 runs con parámetros, métricas comunes y paquete del modelo |
| 4 | Modelo usable | App Streamlit funcionando en local, con persistencia en SQLite |
| 5 | README, informe, demo y nivel avanzado | README con regla de elección del modelo; informe; demo ensayada; Docker y despliegue |

## Requisitos funcionales (nivel esencial, obligatorios)

- **RF-01** EDA: distribución del target, nulos, variables más relacionadas con el ictus.
- **RF-02** Baseline scikit-learn (p. ej. regresión logística) con métricas.
- **RF-03** Red neuronal densa Keras, comparada con el baseline en una tabla.
- **RF-04** Tratamiento de desbalance (`class_weight`, sobremuestreo o ajuste de umbral) justificado.
- **RF-05** Validación: curvas de pérdida, EarlyStopping, Dropout. Modelo y umbral elegidos con validación; test usado una vez.
- **RF-06** Diferencia train/test documentada en el informe (alarma si > 5 puntos).
- **RF-07** MLflow: >= 5 experimentos, mismas métricas, paquete del modelo (modelo, preprocesado, configuración).
- **RF-08** Regla de elección del modelo final escrita en el README.
- **RF-09** Informe en test: recall, precisión, F1, AUC-ROC, matriz de confusión, variables más influyentes.
- **RF-10** Modelo usable: app Streamlit que pide datos del paciente y devuelve la predicción.
- **RF-11** Repositorio con ramas, commits claros, README y tablero Kanban.

## Requisitos funcionales (nivel medio)

- **RF-12** Ajuste de hiperparámetros (Optuna, KerasTuner o búsqueda propia registrada en MLflow).
- **RF-13** Validación cruzada para el baseline.
- **RF-14** Tests con pytest: preprocesado y la app/lógica de predicción.

## Requisitos funcionales (nivel avanzado)

- **RF-15** Versión dockerizada de la aplicación (`Dockerfile`, con el modelo dentro de la imagen).
- **RF-16** Persistencia en SQLite de cada entrada y predicción (`DATABASE_PATH`).
- **RF-17** Despliegue en servidor público (Render). *Pendiente de definir.*

## Requisitos no funcionales

- **RNF-01** Reproducibilidad: semillas fijas, `requirements.txt` completo, datos fuera de Git.
- **RNF-02** Preprocesado compartido entre entrenamiento y app (una sola implementación en `src/preprocesado.py`).
- **RNF-03** Configuración sensible por variables de entorno (`.env`, plantilla en `.env.example`).
- **RNF-04** Entrega reproducible en Windows con entorno virtual Python 3.12.

## Entradas del modelo

Columnas del dataset (`data/stroke_dataset.csv`): `gender`, `age`, `hypertension`, `heart_disease`,
`ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`. Objetivo: `stroke`.
La app debe validar tipos y rangos de cada campo antes de predecir.

## Preguntas abiertas

Ver `specs/evaluacion.md`.
