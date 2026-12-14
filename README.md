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
python src/train.py                                   # informe del baseline
python -m src.train --modelo baseline --config .env   # entrenar y registrar un candidato en MLflow
python -m src.validacion_cruzada                      # validación cruzada del baseline (M-02)
python -m src.validacion_cruzada --anidado            # la misma, con umbral elegido por pliegues internos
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
- Se reevaluó con validación cruzada (M-02): ver la sección siguiente.
- Validación (0,568) y test (0,560) están prácticamente igual, lo que indica que el umbral se transfiere bien a datos no vistos.

**Precisión en test.** La precisión de test (0,167) queda por debajo del 20 % del ADR, pero su intervalo
[0,111; 0,221] incluye ese valor. El criterio se fijó en validación y se cumple ahí (0,200). Con tan pocos
positivos, la precisión es la métrica más inestable del informe.

**Limitaciones y siguientes pasos:**
- Validación tiene 37 positivos y el umbral depende de esa muestra. La validación cruzada (M-02) analiza esa
  estabilidad (ver abajo): la precisión se mantiene, pero el umbral y el recall varían bastante entre pliegues.
- Las variables más influyentes y la comparación con la red neuronal quedan para los siguientes hitos.

_Pendiente: resultados de la red neuronal (E-05) y comparación con el baseline para elegir el modelo final._

### Validación cruzada del baseline (M-02)

Ejecución: `python -m src.validacion_cruzada` (sin argumentos lee `.env`; admite `--config` y `--n-splits`).
La validación cruzada usa **solo el conjunto de desarrollo (train + validación, 3.984 filas y 198 positivos)**
y deja el test reservado. Son 5 pliegues estratificados; en cada pliegue el preprocesado se ajusta únicamente con
las filas de entrenamiento del pliegue y el umbral se elige con las de validación, con la misma regla del modelo
final (máximo recall con precisión ≥ 20 %, [ADR-001](specs/adr-001-tratamiento-desbalance.md)). El protocolo está
en [`specs/evaluacion.md`](specs/evaluacion.md).

| Pliegue | Train | Val | Positivos (val) | Umbral | Recall | Precisión | F1 | AUC-ROC |
|---|---|---|---|---|---|---|---|---|
| 1 | 3187 | 797 | 39 | 0,7360 | 0,590 | 0,215 | 0,315 | 0,855 |
| 2 | 3187 | 797 | 40 | 0,8140 | 0,400 | 0,211 | 0,276 | 0,829 |
| 3 | 3187 | 797 | 40 | 0,7109 | 0,600 | 0,205 | 0,306 | 0,822 |
| 4 | 3187 | 797 | 40 | 0,8118 | 0,325 | 0,228 | 0,268 | 0,832 |
| 5 | 3188 | 796 | 39 | 0,7961 | 0,359 | 0,200 | 0,257 | 0,847 |
| **Media ± desv.** | | | | **0,7738 ± 0,0473** | **0,455 ± 0,131** | **0,212 ± 0,011** | **0,284 ± 0,025** | **0,837 ± 0,013** |

Lectura:
- **El AUC-ROC es estable** (0,837 ± 0,013, entre 0,822 y 0,855): la capacidad de ordenar pacientes es la misma
  en todos los pliegues. Coincide con el 0,843 de test del informe, así que la señal no depende de una partición.
- **La precisión se mantiene** (0,212 ± 0,011). No es una estimación libre: el umbral de cada pliegue se elige para
  llegar al 20 %, así que la precisión se queda cerca de ese suelo por construcción.
- **El umbral y el recall son inestables.** El umbral va de 0,711 a 0,814 y el recall de 0,325 a 0,600, con una
  desviación de 13 puntos. Con unos 39-40 positivos por pliegue, el punto de corte que fija la regla depende mucho
  de qué positivos caen en la validación del pliegue. Es la misma fragilidad que ya se veía con los 37 positivos de
  la validación del informe, ahora cuantificada.
- Las métricas por pliegue usan el umbral elegido en ese mismo pliegue, así que son algo **optimistas** y no
  sustituyen la evaluación única en test. Su valor es mostrar la **dispersión**, no dar una estimación final.
  La variante anidada de abajo cuantifica ese optimismo.

Consecuencia para la elección del modelo: comparar candidatos por un único umbral de validación puede elegir uno
por suerte de partición. Por eso la regla se apoya en el recall y el AUC de validación, y el umbral definitivo se
congela y se evalúa en test. Con ~50 positivos en test, la diferencia entre candidatos con recales parecidos debe
tratarse con cautela.

#### Validación cruzada anidada

Ejecución: `python -m src.validacion_cruzada --anidado` (admite `--pliegues-internos`; 3 por defecto).

La tabla anterior elige el umbral en la misma validación del pliegue que después evalúa, así que su precisión se
queda cerca del 20 % por construcción. Para estimar el procedimiento completo sin ese sesgo, la variante anidada
elige el umbral dentro de cada pliegue externo con 3 pliegues internos sobre su train (con las predicciones fuera
de pliegue) y lo aplica a la validación externa, que el umbral no ha visto. El modelo de cada pliegue externo es
el mismo, así que el AUC coincide; cambian el umbral y las métricas que dependen de él.

| Pliegue | Train | Val | Positivos (val) | Umbral | Recall | Precisión | F1 | AUC-ROC |
|---|---|---|---|---|---|---|---|---|
| 1 | 3187 | 797 | 39 | 0,8274 | 0,436 | 0,315 | 0,366 | 0,855 |
| 2 | 3187 | 797 | 40 | 0,7751 | 0,500 | 0,179 | 0,263 | 0,829 |
| 3 | 3187 | 797 | 40 | 0,7907 | 0,375 | 0,221 | 0,278 | 0,822 |
| 4 | 3187 | 797 | 40 | 0,8336 | 0,250 | 0,278 | 0,263 | 0,832 |
| 5 | 3188 | 796 | 39 | 0,7817 | 0,359 | 0,165 | 0,226 | 0,847 |
| **Media ± desv.** | | | | **0,8017 ± 0,0270** | **0,384 ± 0,093** | **0,231 ± 0,064** | **0,279 ± 0,052** | **0,837 ± 0,013** |

Lectura:
- **El umbral sube y el recall baja.** El umbral pasa de 0,774 a 0,802 y el recall de 0,455 a 0,384: parte de la
  ganancia aparente de la validación simple venía de elegir el umbral en las mismas filas donde se medía.
- **La precisión media sube, pero es más variable.** La media pasa a 0,231, con desviación 0,064; en dos de los
  cinco pliegues queda por debajo del 20 % (0,179 y 0,165). La regla garantiza el 20 % en los datos con los que se
  elige el umbral, no en datos nuevos. Con ~40 positivos por pliegue, la precisión fuera de muestra es inestable.
- **El AUC no cambia** (0,837, idéntico pliegue a pliegue), como debe ser: el modelo es el mismo y el umbral no
  afecta a la ordenación.
- **Limitación de calibración.** El umbral de cada pliegue externo se elige con predicciones fuera de pliegue de
  modelos internos entrenados con ~2/3 del train externo, pero el modelo que se evalúa se entrena con todo el
  train externo. Al cambiar el tamaño de entrenamiento, las probabilidades pueden desplazarse y el umbral no queda
  exactamente calibrado para ese modelo. Es una limitación conocida de la CV anidada, no un error: evita el sesgo
  optimista de elegir el umbral en las mismas filas, pero no garantiza la calibración ni sustituye la validación
  propia del modelo final. No se corrige aumentando los pliegues internos; el umbral del paquete lo elige y congela
  #22 con su propia validación.
- Esta es la estimación que hay que usar para valorar el **procedimiento** (ajustar el modelo y elegir el umbral),
  no la de la tabla anterior. Sigue sin sustituir la evaluación única en test.

## Experimentos: cinco candidatos (E-09)

Los cinco candidatos se entrenan con el mismo `.env` y la misma semilla (`RANDOM_SEED` de `.env`; `42` en
`.env.example`), con el split estratificado 65 / 15 / 20 % de `src/train.py`. Cada run registra en MLflow sus
parámetros, las métricas de validación y el artefacto `modelo/paquete.zip`.

Comandos, desde la raíz del repositorio y con el mismo `.env`:

```bash
python -m src.train --modelo baseline --config .env
python -m src.train --modelo keras --config .env
python -m src.train --modelo src.experimentos:red_pequena --config .env
python -m src.train --modelo src.experimentos:red_regularizada --config .env
python -m src.train --modelo src.experimentos:red_sin_pesos --config .env
```

Experimento de MLflow: el de `MLFLOW_EXPERIMENT_NAME` en `.env` (`riesgo_ictus` en `.env.example`). Semilla: la de
`RANDOM_SEED` (`42` en `.env.example`). Los `run_id` son locales porque `mlflow.db` y `mlruns/` no se versionan;
para consultarlos: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

### Métricas de validación con el umbral elegido (ADR-001)

| Candidato | Parámetros | Umbral | Recall | Precisión | F1 | AUC-ROC | `run_id` |
|---|---|---|---|---|---|---|---|
| `baseline` | Logística, `class_weight='balanced'`, `max_iter=1000` | 0,6898 | 0,568 | 0,200 | 0,296 | 0,838 | `fff9a14585d54133ac30aca11234e754` |
| `keras` | 64-32, dropout 0,3, L2 1e-4, Adam 1e-3, 100 épocas, batch 32, patience 10, `class_weight='balanced'` | 0,7072 | 0,405 | 0,200 | 0,268 | 0,807 | `5b5cca3706314fa8b01433602c3e6468` |
| `red_pequena` | 32, dropout 0,3, L2 1e-4, Adam 1e-3, 100 épocas, batch 32, patience 10, `class_weight='balanced'` | 0,7070 | 0,432 | 0,205 | 0,278 | 0,826 | `db501beca2f14a9a8546eec0a14f0738` |
| `red_regularizada` | 64-32, dropout 0,5, L2 1e-3, Adam 1e-3, 100 épocas, batch 32, patience 10, `class_weight='balanced'` | 0,6960 | 0,405 | 0,205 | 0,273 | 0,828 | `81feb6e0f87f4036873107b030eb285f` |
| `red_sin_pesos` | 64-32, dropout 0,3, L2 1e-4, Adam 1e-3, 100 épocas, batch 32, patience 10, `class_weight=None` | 0,1673 | 0,324 | 0,203 | 0,250 | 0,837 | `0cc23dc8db854af9b9a31176c44ba2ae` |

La tabla principal usa el **umbral elegido en validación** con la precisión mínima del 20 %, que es el que aplica
la regla de elección y la #22. **Aquí no se elige ganador**: la decisión es de #22. Los cinco runs se registraron
con `valido_produccion=False`; el umbral del paquete sigue fijado en 0,5 hasta que #22 elija y congele el
definitivo.

### Referencia con umbral fijo 0,5

| Candidato | Recall | Precisión | F1 | AUC-ROC |
|---|---|---|---|---|
| `baseline` | 0,784 | 0,146 | 0,246 | 0,838 |
| `keras` | 0,703 | 0,139 | 0,232 | 0,807 |
| `red_pequena` | 0,703 | 0,135 | 0,226 | 0,826 |
| `red_regularizada` | 0,757 | 0,142 | 0,239 | 0,828 |
| `red_sin_pesos` | 0,000 | 0,000 | 0,000 | 0,837 |

La tabla de 0,5 es la salida inicial del run, antes de elegir umbral; se incluye como referencia y no se usa para
elegir. La fila del `baseline` coincide con la de validación del informe (recall 0,568, precisión 0,200, F1 0,296,
AUC-ROC 0,838), lo que confirma que la configuración no ha cambiado. Con 0,5, `red_sin_pesos` no predice ningún
positivo (recall, precisión y F1 = 0), así que su comparación informativa es la del umbral elegido; la AUC-ROC no
cambia con el umbral.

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
