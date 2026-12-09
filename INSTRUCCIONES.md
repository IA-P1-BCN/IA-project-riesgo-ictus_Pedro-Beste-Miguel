# Proyecto Data Science: riesgo de ictus con redes neuronales y MLOps

## Planteamiento

El hospital F5 ha recogido datos de salud de sus pacientes y sabe cuáles han sufrido un ictus.
Quiere un prototipo que, antes de la consulta con el médico, reciba los datos de un paciente y lo clasifique.
Para darlo por bueno necesita también un informe de su rendimiento.

Un aviso: el dataset dice si cada paciente **tuvo** un ictus, no lo que le pasó después.
Es un ejercicio de clasificación; demostrar un riesgo futuro necesitaría otros datos y otra validación.

**Ojo:** solo un 5 % de los pacientes del dataset ha tenido un ictus. Un modelo que diga siempre «no»
acierta el 95 % de las veces y no sirve para nada. La métrica que importa es el **recall** de la clase
positiva (de los que sí tuvieron un ictus, cuántos detectamos), sin que la precisión se hunda.

## Datos

[Stroke Dataset](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2).
La descripción de cada columna está en [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## Cómo se organiza

Se trabaja en equipo.

El proyecto avanza por hitos. Cada uno se apoya en el anterior:

1. Repositorio, tablero Kanban, EDA corto y un baseline con scikit-learn.
2. Una primera red neuronal con Keras, comparada con el baseline.
3. Experimentos registrados en MLflow (al menos cinco).
4. El modelo se puede usar: una API con FastAPI o una app de Streamlit funcionando en local.
5. README e informe completos, y la demo ensayada.

El **nivel esencial es la entrega**. Los niveles medio y avanzado suman, pero solo una vez
que el esencial está terminado.

## Niveles de entrega

### 🟢 Nivel esencial (obligatorio)

- EDA corto: distribución del target, nulos y variables más relacionadas con el ictus.
- Un **baseline con scikit-learn** (por ejemplo, una regresión logística) con sus métricas.
- Una **red neuronal densa con Keras**, comparada con el baseline en una tabla.
- Tratamiento del desbalance (`class_weight`, sobremuestreo o ajuste del umbral), con su justificación.
- Overfitting controlado con validación (curvas de pérdida, EarlyStopping, Dropout). El modelo y el umbral
  se eligen con validación; el test se mira una sola vez. En el informe se da la diferencia entre train y test:
  si supera 5 puntos, es una señal de alarma que hay que explicar, no un número para ajustar mirando el test.
- **MLflow**: al menos cinco experimentos registrados con sus parámetros, sus métricas (siempre las mismas)
  y el paquete del modelo (modelo, preprocesado y configuración). En el README, la regla con la que eligen el modelo final.
- Informe de rendimiento: recall, precisión, F1 y AUC-ROC en test, matriz de confusión y qué variables pesan más.
- El modelo se puede usar: una API con FastAPI **o** una app de Streamlit que pide los datos del paciente
  y devuelve la predicción.
- Repositorio con ramas, commits claros, README y tablero Kanban.

### 🟡 Nivel medio

- Ajuste de hiperparámetros (Optuna, KerasTuner o una búsqueda propia registrada en MLflow).
- Validación cruzada para el baseline.
- Tests unitarios con pytest (preprocesado y endpoint).

### 🟠 Nivel avanzado

- Versión dockerizada de la API.
- Guardar en una base de datos los datos introducidos y las predicciones.
- Despliegue en un servidor público (por ejemplo, Render).

## Estructura sugerida

```
proyecto-ictus/
├── data/                  # el CSV (no se sube a Git si pesa mucho)
├── notebooks/
│   └── 01_eda_y_modelos.ipynb
├── src/
│   ├── preprocesado.py    # una función que recibe un DataFrame y devuelve X listo
│   └── train.py           # entrena, evalúa, guarda el modelo y lo registra en MLflow
├── api/
│   └── app.py             # FastAPI: /health y /predict (o la app de Streamlit)
├── modelos/               # el modelo, el preprocesado y la configuración guardados
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Qué se entrega

- Repositorio en GitHub con el código documentado.
- Informe de resultados (puede ser una sección del README).
- Tablero Kanban actualizado.
- Presentación técnica con demo en vivo.

## Evaluación

Competencia principal: **Optimizar parámetros de IA** (modificar parámetros y componentes de la IA para mejorar su rendimiento).

- Optimización de hiperparámetros.
- Técnicas de regularización (dropout, early stopping, L2).
- Métricas adecuadas al problema (recall, F1, AUC).
- Tratamiento de datos desbalanceados.
- Elección del modelo justificada.
- Visualización de resultados y métricas.

También se valoran: **Aplicar algoritmos de aprendizaje automático**, **Evaluar conjuntos de datos** y,
en el nivel avanzado, **Despliegue de aplicaciones**.

Se evalúa a cada persona: en la presentación, cada miembro del equipo responde preguntas, y se tiene en
cuenta el historial de commits.
