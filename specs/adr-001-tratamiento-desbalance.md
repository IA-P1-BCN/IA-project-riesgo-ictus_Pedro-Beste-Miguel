# ADR-001: Tratamiento del desbalance de clases

- **Estado:** Propuesto (pasa a Aceptado cuando lo apruebe el equipo).
- **Issue:** #6
- **Fuente de los datos:** [Stroke Prediction Dataset (fedesoriano) en Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).
  La página no documenta en detalle el método de muestreo, así que la causa del desbalance que se describe abajo es una hipótesis.

## Contexto

El dataset (`data/stroke_dataset.csv`) tiene 4.981 pacientes. De ellos, 248 (4,98 %) tienen ictus (`stroke=1`) y 4.733 (95,02 %) no.

**Por qué se produce el desbalance (hipótesis):**
- El ictus es un evento poco frecuente en la población adulta. Una prevalencia baja es lo esperable para este evento.
- El dataset se ha construido a partir de registros de pacientes, no de un estudio diseñado para equilibrar la clase positiva. Si la muestra no es representativa de la población, la proporción 5 % no se puede extrapolar sin más. Esta parte está sin verificar: hay que confirmarla con la documentación de la fuente.
- El desbalance no es uniforme: se concentra en algunos perfiles. La tasa de ictus es 17,1 % con cardiopatía frente a 4,3 % sin ella, 13,8 % con hipertensión frente a 4,0 % sin ella, y 0,3 % (2 casos) en `work_type=children`. Las estimaciones de los subgrupos con pocos positivos son inestables.

**Consecuencias para el proyecto:**
- La accuracy no sirve: un modelo que predice siempre «no ictus» alcanza 95 % con recall 0.
- La métrica principal es el recall de la clase positiva, sin que la precisión se hunda. Se reportan también precisión, F1 y AUC-ROC (AGENTS.md, RF-09).

## Decisión

Se combinan dos métodos:

1. **`class_weight` en el entrenamiento.** Durante el entrenamiento, el error sobre un positivo pesa más que el error sobre un negativo. Los datos no se modifican.
   - Regresión logística (baseline): `class_weight='balanced'` o un peso explícito para la clase positiva.
   - Red Keras: `class_weight` en `fit`, o `pos_weight` equivalente en la función de pérdida.
2. **Ajuste del umbral de decisión.** El modelo devuelve una probabilidad. El umbral que la convierte en «ictus» se elige con validación (o validación cruzada) según este criterio:
   **maximizar el recall de la clase positiva con una precisión mínima del 20 %.**
   - **Por qué 20 %:** la prevalencia es 4,98 %, así que un clasificador sin información tendría precisión ~5 %. Exigir 20 % significa que al menos 1 de cada 5 pacientes marcados tiene ictus, cuatro veces la prevalencia base. Por cada positivo real marcado se aceptan como máximo 4 falsas alarmas, un coste razonable para un cribado previo a la consulta. Es un valor de partida: si la validación muestra que no se alcanza con un recall útil, el equipo puede revisarlo, pero el cambio debe documentarse en este ADR antes de mirar el test.
   - Si ningún umbral cumple la precisión mínima en validación, el modelo no se da por bueno con este criterio.
   - El test se usa una sola vez, al final, sin tocar el umbral.

**Reglas de implementación:**
- Los pesos y el preprocesado viven en `src/preprocesado.py` y `src/train.py`.
- No hay sobremuestreo ni submuestreo.
- Modelo, hiperparámetros y umbral se eligen con validación. El test no interviene en ninguna decisión.

## Alternativas descartadas y riesgos

- **Sobremuestreo (SMOTE o duplicación de positivos):**
  - **Riesgo de fuga de datos:** si se aplica antes del split, o fuera del pipeline de validación, las métricas de validación quedan infladas y no reflejan el rendimiento real. Es el riesgo más grave, porque el error no se ve en el informe.
  - **Ejemplos sintéticos poco realistas:** con unos 200 positivos en train, SMOTE interpola entre pocos casos. Con variables categóricas (`work_type`, `smoking_status`) genera perfiles que no existen.
  - **Sobreajuste:** duplicar positivos hace que el modelo memorice casos repetidos, con menor generalización.
- **Submuestreo de negativos:** descarta alrededor de 4.500 pacientes sin ictus. Hay pérdida de información y alta varianza en las métricas, porque los positivos son pocos. No es viable como estrategia principal.
- **Pérdida focal (Keras):** añade hiperparámetros (`gamma`, `alpha`) que hay que ajustar. Complica la reproducibilidad y la comparación entre experimentos de MLflow, y queda fuera del alcance esencial.

## Consecuencias

- `class_weight` tiende a sobrepredecir ictus (más falsos positivos). El ajuste del umbral corrige ese desplazamiento.
- Con pocos positivos en validación, el umbral es inestable. Se reporta la incertidumbre (intervalos o variación entre pliegues) y se usa validación cruzada.
- Se documenta la diferencia train/test. Si supera 5 puntos en métricas clave, se explica en el informe (RF-06).
- El umbral elegido se guarda en la configuración del paquete del modelo (`modelos/`), para que la app use el mismo valor.
