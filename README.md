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
python -m src.train --modelo baseline --config .env                       # entrenar y registrar un candidato en MLflow
mlflow ui                                 # ver experimentos (http://127.0.0.1:5000)
streamlit run app/streamlit_app.py        # lanzar la app en local
pytest                                    # tests
```

## Informe de rendimiento

### Baseline: regresión logística (E-04)

Ejecución: `python src/train.py` (split estratificado 65 / 15 / 20 %, semilla 42, `class_weight='balanced'`,
umbral 0,6898 elegido en validación con precisión mínima del 20 %, según [ADR-001](specs/adr-001-tratamiento-desbalance.md)).

| Partición | Recall | Precisión | F1 | AUC-ROC | Positivos |
|---|---|---|---|---|---|
| train | 0,615 | 0,176 | 0,274 | 0,847 | 161 |
| validación | 0,568 | 0,200 | 0,296 | 0,838 | 37 |
| test (una sola evaluación) | 0,560 | 0,167 | 0,257 | 0,843 | 50 |

Matriz de confusión en test: TN 807, FP 140, FN 22, TP 28.

**Intervalos de confianza (bootstrap, 95 %, 2.000 remuestreos) en test:**
- Recall: [0,420; 0,698].
- Precisión: [0,111; 0,221].

**Diferencia train/test (alarma RF-06).** El recall de test es 5,5 puntos inferior al de train, por encima del
umbral de 5 puntos. Para cuantificarla, se calcula el IC 95 % bootstrap de la diferencia recall train − recall test
(2.000 remuestreos, cada partición remuestreada por separado): **[−0,095; +0,212]**. El intervalo incluye el 0, así que
la diferencia es compatible con el ruido muestral, pero no puede descartarse. Explicación:
- Test tiene solo 50 positivos. Su IC de recall tiene unos 28 puntos de ancho, así que la muestra no permite
  afirmar que la brecha sea real ni que no lo sea.
- El recall de train es *in-sample* (el modelo se ajustó con esos mismos datos), por lo que está sesgado al alza.
  El IC no corrige ese sesgo: la comparación es orientativa.
- La brecha no es un indicio claro de sobreajuste: el modelo tiene 10 variables clínicas que tras el one-hot son
  19 entradas, con poca capacidad frente a las 3.236 filas de train, y el AUC-ROC apenas cambia (0,847 frente a 0,843).
  Esto sugiere poca señal de sobreajuste, pero no lo demuestra.
- Se reevaluará con validación cruzada (M-02), que dará más muestra de positivos para comparar particiones.
- Validación (0,568) y test (0,560) están prácticamente igual, lo que indica que el umbral se transfiere bien a datos no vistos.

**Precisión en test.** La precisión de test (0,167) queda por debajo del 20 % del ADR, pero su intervalo
[0,111; 0,221] incluye ese valor. El criterio se fijó en validación y se cumple ahí (0,200). Con tan pocos
positivos, la precisión es la métrica más inestable del informe.

**Limitaciones y siguientes pasos:**
- Validación tiene 37 positivos y el umbral depende de esa muestra. La validación cruzada (M-02) lo estabilizará.
- Las variables más influyentes y la comparación con la red neuronal quedan para los siguientes hitos.

_Pendiente: resultados de la red neuronal (E-05) y comparación con el baseline para elegir el modelo final._

## Regla de elección del modelo

La regla se fija **antes de mirar el test** y se decide solo con métricas de validación. Se aplica a todos los
candidatos (baseline, red densa y sus variantes de hiperparámetros registradas en MLflow):

1. **Filtro de precisión.** Se descarta el candidato si, con su umbral elegido en validación, no alcanza una
   **precisión mínima del 20 %** en validación. El valor sale de la prevalencia (4,98 %): exige al menos 4 veces la
   precisión de un clasificador sin información y admite como máximo 4 falsas alarmas por positivo real.
2. **Selección por recall.** Entre los que pasan el filtro, se elige el de **mayor recall de validación**, porque es
   la métrica principal: interesa no dejar pasar pacientes con ictus.
3. **Desempate.** A igualdad de recall, gana el de **mayor AUC-ROC de validación**. Si aún empatan, se prefiere el
   modelo más simple (menos hiperparámetros y más fácil de explicar).
4. **Umbral de decisión.** Para cada candidato, el umbral se elige en validación maximizando recall con precisión
   ≥ 20 %. El umbral del modelo elegido se congela y se guarda en la configuración del paquete (`modelos/`), para
   que la app use exactamente el mismo valor.
5. **Evaluación final.** El modelo y el umbral elegidos se evalúan **una sola vez** en test, y ese resultado es el
   que se publica en el informe. Después del test no se cambia el modelo ni el umbral.

Si ningún candidato alcanza el 20 % de precisión en validación, no se elige modelo: se revisan el preprocesado y los
hiperparámetros, y el cambio se documenta antes de volver a mirar validación. El razonamiento del 20 % y las
alternativas descartadas están en [ADR-001](specs/adr-001-tratamiento-desbalance.md); el detalle de métricas y del
protocolo de datos, en [`specs/evaluacion.md`](specs/evaluacion.md).

## Tratamiento del desbalance

Se usa `class_weight` en el entrenamiento y ajuste del umbral de decisión sobre validación (precisión mínima del 20 %).
Sin sobremuestreo. Decisión, alternativas descartadas y riesgos en [ADR-001](specs/adr-001-tratamiento-desbalance.md).

## Despliegue

_Pendiente: versión dockerizada y despliegue en Render, a definir._

## Equipo

_Pendiente: nombres y reparto de tareas._
