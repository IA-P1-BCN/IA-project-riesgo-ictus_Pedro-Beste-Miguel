# ADR-001: Tratamiento del desbalance de clases

- **Estado:** Aceptado (PR #39 aprobada y fusionada en `dev`).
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

## Registro post-test: resultado en validación y test frente al criterio de precisión

**Estado:** decisión post-test propuesta, pendiente de aprobación. Se tomó **después** de evaluar el test (#25) y no modifica el criterio ni el umbral congelados.
**Fecha:** 2026-12-16. **Aprobada por:** pendiente; se completa con la review aprobatoria de la PR #64 (nombre, fecha y referencia a la review). **Revisión:** PR #64.
*Se propone que el equipo acepte la limitación descrita en esta sección. La aceptación se formaliza con la review aprobatoria de la PR #64.*

### 1. Criterio y modelo
- Criterio de este ADR: precisión mínima del 20 % en validación, con el umbral elegido para maximizar el recall.
- Modelo: `baseline` (regresión logística, `class_weight='balanced'`, semilla 42).
- Umbral congelado: 0,6898 (#22). Se mantiene sin cambios.

### 2. Resultados comparados

| Partición | Umbral | Recall | Precisión | F1 | AUC-ROC | Positivos |
|---|---|---|---|---|---|---|
| Validación | 0,6898 | 0,568 | 0,200 | 0,296 | 0,838 | 37 |
| Test | 0,6898 | 0,560 | 0,167 | 0,257 | 0,843 | 50 |

- Test: TP 28, FP 140, FN 22, TN 807.
- IC 95 % bootstrap de la precisión en test: [0,111; 0,221].

### 3. Interpretación
- **Validación:** la precisión es 0,200, justo en el mínimo. La regla «≥ 20 %» se cumple, pero sin margen: cualquier pequeña variación lo dejaría por debajo.
- **Test:** la precisión es 0,167, por debajo de 0,20. Sin embargo, el IC incluye 0,20, así que los datos no permiten afirmar que la precisión real esté por debajo del objetivo. Con 50 positivos y 168 predicciones positivas, la estimación es muy incierta.
- **Recall:** se mantiene prácticamente igual (0,568 en validación, 0,560 en test), lo que indica que el umbral se transfiere bien en esa métrica.
- La caída de precisión entre validación y test es compatible con la variabilidad muestral. Con este tamaño muestral no se puede separar de un efecto del umbral elegido en validación.

### 4. Divergencia respecto al criterio preestablecido
- Este ADR fija el criterio para validación y no define qué ocurre si falla en test. Esa parte queda abierta y se documenta aquí.
- En test, la precisión puntual queda 3,3 puntos porcentuales por debajo del objetivo (0,167 frente a 0,20).
- El criterio de selección sí se aplicó tal como estaba definido: el baseline cumple en validación y es el candidato elegido.

### 5. Decisión
- Se mantienen el modelo `baseline` y el umbral 0,6898. No se ha modificado ningún parámetro después de ver el test.
- La precisión se considera **cumplida en validación** (0,200) y **no verificada en test** (0,167, IC [0,111; 0,221]).
- Se propone que el equipo acepte que el paquete se publique con esta limitación documentada. La aceptación se formaliza con la review aprobatoria de la PR #64.
- El conjunto de test queda **agotado** para decisiones de modelo. Cualquier mejora posterior requiere un nuevo conjunto de evaluación.
- El informe y la app deben mostrar la precisión de test con su intervalo, sin presentarla como garantizada.

### 6. Limitaciones
- 50 positivos en test: intervalos amplios en precisión y F1.
- La selección usa un único split con semilla 42. En validación cruzada la precisión del baseline varía (0,212 ± 0,011), y en la variante anidada varía más (0,231 ± 0,064).
- El umbral se elige en validación y no garantiza calibración en datos nuevos.
