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
- Docker (solo para la versión dockerizada; ver [Despliegue](#despliegue)).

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
src/           preprocesado.py (preprocesado único), train.py (entrenamiento y MLflow), tuning.py (Optuna)
app/           streamlit_app.py (formulario de paciente y predicción)
modelos/       modelo final, preprocesado y configuración (versionado)
tests/         pytest (preprocesado y app)
informe.md     informe de rendimiento generado por src/evaluacion_final.py
specs/         requisitos y criterios de evaluación
```

## Tablero Kanban

El seguimiento de tareas está en el [tablero Kanban del proyecto](https://github.com/orgs/IA-P1-BCN/projects/82)
(GitHub Project 82 de la organización `IA-P1-BCN`, también accesible desde la pestaña **Projects** del repositorio).

Las issues del repositorio y las dailies del equipo se organizan en las columnas **Backlog · En curso · Revisión · Hecho**;
las dailies se añaden como borradores del tablero y pasan a **Hecho** al cerrarse.

## Uso

```powershell
python src/train.py                                   # informe del baseline
python -m src.train --modelo baseline --config .env   # entrenar y registrar un candidato en MLflow
python -m src.validacion_cruzada                      # validación cruzada del baseline (M-02)
python -m src.validacion_cruzada --anidado            # la misma, con umbral elegido por pliegues internos
python -m src.tuning --config .env --trials 20        # ajustar la red densa con Optuna y registrarlo (M-03)
python -m src.evaluacion_final --config .env --marcar-produccion  # evaluación única en test e informe.md (#25)
mlflow ui --backend-store-uri sqlite:///mlflow.db  # ver experimentos (http://127.0.0.1:5000)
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

**Variables más influyentes.** La regresión logística ordena las variables por el valor absoluto de su coeficiente:
`age` (+1,77), `work_type = children` (+0,79), `work_type = Govt_job` (-0,49), `work_type = Self-employed`
(-0,38) y `smoking_status = never smoked` (-0,32). Las numéricas están estandarizadas (efecto por desviación
típica) y las categóricas se comparan con su categoría de referencia. La tabla completa está en
[`informe.md`](informe.md).

**Limitaciones y siguientes pasos:**
- Validación tiene 37 positivos y el umbral depende de esa muestra. La validación cruzada (M-02) analiza esa
  estabilidad (ver abajo): la precisión se mantiene, pero el umbral y el recall varían bastante entre pliegues.
- La comparación con la red neuronal está en [Experimentos: cinco candidatos](#experimentos-cinco-candidatos-e-09).

El modelo final y su umbral se evaluaron una sola vez en test tras la selección (#25). El informe generado con el
paquete congelado está en [`informe.md`](informe.md); incluye un aviso explícito de la precisión de test y la app
muestra esa precisión con su intervalo de confianza, sin presentarla como garantizada.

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
con `valido_produccion=False`. El paquete final (umbral 0,6898) es el único marcado como válido, tras la evaluación
en test (#25).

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

## Ajuste de hiperparámetros (M-03)

El ajuste se hace con **Optuna** (TPE con semilla) sobre la red densa. Para no gastar la validación en la búsqueda,
cada configuración se evalúa con **validación cruzada estratificada de 3 pliegues sobre el split de train** (65 % del
dataset). La validación (15 %) queda reservada para medir el candidato final y el test (20 %) no se toca.

Espacio de búsqueda:

| Hiperparámetro | Valores |
|---|---|
| Arquitectura | `(32,)`, `(64,)`, `(64, 32)`, `(128, 64)`, `(128, 64, 32)` |
| Dropout | 0,0 a 0,6 en pasos de 0,1 |
| L2 | 1e-6 a 1e-2 (escala logarítmica) |
| Learning rate | 1e-4 a 1e-2 (escala logarítmica) |
| Batch size | 16, 32 o 64 |

Fijos, para que la comparación sea justa: `class_weight='balanced'` (ADR-001), 100 épocas y `patience=10`.

El objetivo de Optuna es el **recall out-of-fold** con el umbral de ADR-001 (máximo recall con precisión mínima del
20 %) elegido sobre las probabilidades out-of-fold agrupadas. El umbral se elige dentro de train, así que la
validación no participa. Como en la validación cruzada del baseline, ese umbral es algo optimista porque se elige en
las mismas filas que se puntúan; sirve para ordenar configuraciones, no como estimación final.

Comando (20 trials por defecto):

```bash
python -m src.tuning --config .env --trials 20 --n-splits 3 --estudio m03-optuna
```

El estudio se registra en el experimento de MLflow `<MLFLOW_EXPERIMENT_NAME>_tuning` (`riesgo_ictus_tuning` con el
`.env` de ejemplo). El run padre guarda la mejor configuración, `modelo/paquete.zip` y `mejor_config.json`; cada
trial queda como run anidado con sus parámetros y métricas `*_oof`. Igual que los cinco candidatos, el paquete se
registra con `valido_produccion=False`.

### Resultado del estudio

Estudio `m03-optuna` con 20 trials y 3 pliegues: 17 trials factibles y 3 que no alcanzaron la precisión mínima del
20 % en out-of-fold (trial 0, 10 y 13, con recall 0). El desempate por AUC-ROC solo se aplicó dentro de los
factibles. Run padre en MLflow: `922cc56d08964d8db33a25a01caf2a0d` (experimento `riesgo_ictus_tuning`).

| | |
|---|---|
| Mejor trial | 1 |
| Arquitectura | `(32,)` |
| Dropout | 0,2 |
| L2 | 1,26e-4 |
| Learning rate | 7,31e-4 |
| Batch size | 32 |
| Recall out-of-fold (objetivo) | 0,404 |
| Precisión out-of-fold | 0,202 |
| AUC-ROC out-of-fold | 0,811 |
| Umbral elegido en out-of-fold | 0,7280 |

Los cinco mejores trials fueron redes de una sola capa de 32 unidades; las arquitecturas más grandes aparecieron
más abajo y con más frecuencia entre los no factibles, así que la búsqueda no encontró ventaja en aumentar la
capacidad.

Métricas de validación del candidato reentrenado con todo el split de train, con el umbral elegido en validación
(0,7615):

| Umbral | Recall | Precisión | F1 | AUC-ROC |
|---|---|---|---|---|
| 0,7615 (elegido) | 0,378 | 0,237 | 0,292 | 0,824 |
| 0,5 (referencia) | 0,703 | 0,138 | 0,231 | 0,824 |

El candidato ajustado tiene la **precisión más alta** de los seis (0,237), pero su recall (0,378) queda por debajo
de `red_pequena` (0,432) y del `baseline` (0,568). Con la regla de elección del README, no ganaría; la decisión
final es de #22. Como el resto de candidatos, se registró con `valido_produccion=False`; el test no se usó para medirlo.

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

### Decisión de selección y umbral congelado (E-11, #22)

Se aplica la regla anterior, de forma literal, a los seis candidatos. Las métricas son las de validación con el
umbral elegido en validación (sin redondear), leídas de MLflow. Lo calcula `python -m src.seleccion --config .env`,
que guarda la decisión en `modelos/seleccion.json`.

| Candidato | Recall | Precisión | AUC-ROC | Umbral | Pasa el filtro |
|---|---|---|---|---|---|
| `baseline` | 0,568 | 0,200 | 0,838 | 0,6898 | sí (justo en el límite) |
| `red_ajustada` (#21) | 0,378 | 0,237 | 0,824 | 0,7615 | sí |
| `red_pequena` | 0,432 | 0,205 | 0,826 | 0,7070 | sí |
| `keras` | 0,405 | 0,200 | 0,807 | 0,7072 | sí (justo en el límite) |
| `red_regularizada` | 0,405 | 0,205 | 0,828 | 0,6960 | sí |
| `red_sin_pesos` | 0,324 | 0,203 | 0,837 | 0,1673 | sí |

**Ganador: `baseline`**, con recall de validación 0,568 (el mayor de los que pasan el filtro) y umbral congelado
**0,6898**. El paquete final está en `modelos/paquete.zip`; su configuración guarda `umbral` = 0,6898 y el `run_id` del
run ganador, de modo que la app usa ese valor.

Notas sobre la decisión:
- La precisión del baseline es exactamente 0,200, igual al mínimo. Pasa porque la regla es «≥ 20 %»; cualquier
  variación de la muestra lo dejaría fuera. Es un límite a tener en cuenta en el informe.
- La diferencia de recall con `red_pequena` (0,568 frente a 0,432) equivale a 21 frente a 16 positivos detectados de
  37 en validación. Con el ruido observado en M-02, no es concluyente; la regla se aplica tal cual.
- El paquete quedó con `valido_produccion=True` tras la evaluación única en test (#25). El test solo se usó para
  medir, no para elegir modelo ni umbral.
- La precisión en test (0,167) queda por debajo del 20 %, aunque su intervalo bootstrap incluye 0,20. La
  aceptación de esta limitación queda formalizada en [ADR-001, sección 5](specs/adr-001-tratamiento-desbalance.md)
  (PR #64, review aprobatoria).
- El paquete del ganador se carga del artefacto `modelo/paquete.zip` de su run en MLflow; no se reentrena. Solo se
  reescribe el umbral y se recalculan las métricas de validación. Vale para los seis candidatos, incluido el run de
  ajuste de `red_ajustada`.

## Tratamiento del desbalance

Se usa `class_weight` en el entrenamiento y ajuste del umbral de decisión sobre validación (precisión mínima del 20 %).
Sin sobremuestreo. Decisión, alternativas descartadas y riesgos en [ADR-001](specs/adr-001-tratamiento-desbalance.md).

## Despliegue

### Versión dockerizada

La imagen incluye la app y el paquete `modelos/paquete.zip`. Las dependencias de ejecución están en
`requirements-app.txt` (sin TensorFlow ni MLflow). El contexto de build lo limita `.dockerignore`, de modo que no entran
`.env`, datos ni entornos virtuales.

```powershell
# Construir la imagen (desde la raíz del proyecto, con Docker en marcha)
docker build -t riesgo-ictus .

# Ejecutar la app en http://localhost:8501 (las variables se pasan con -e; los valores son ficticios)
docker run --rm -p 8501:8501 `
  -e DATA_PATH=data/stroke_dataset.csv `
  -e MODEL_DIR=modelos `
  -e DATABASE_PATH=data/predicciones.db `
  -e MLFLOW_TRACKING_URI=sqlite:///mlflow.db `
  -e MLFLOW_EXPERIMENT_NAME=dummy `
  -e RANDOM_SEED=42 `
  riesgo-ictus

# Conservar las predicciones entre ejecuciones: volumen con nombre (el dueño lo fija la imagen, usuario app uid 1000)
docker run --rm -p 8501:8501 -v riesgo-ictus-datos:/app/data `
  -e DATA_PATH=data/stroke_dataset.csv -e MODEL_DIR=modelos -e DATABASE_PATH=data/predicciones.db `
  -e MLFLOW_TRACKING_URI=sqlite:///mlflow.db -e MLFLOW_EXPERIMENT_NAME=dummy -e RANDOM_SEED=42 `
  riesgo-ictus
```

El volumen con nombre funciona en Windows y Linux. Un bind mount (`-v "${PWD}/data:/app/data"`) funciona en Docker
Desktop, pero en Linux el directorio del host puede pertenecer a otro uid y SQLite no podría escribir.

Sin estas variables, `src/config.py` falla al arrancar. Son obligatorias aunque la app no use MLflow ni el CSV.
El contenedor corre con un usuario sin privilegios y expone un healthcheck en `/_stcore/health`.
El test `tests/test_docker.py` construye la imagen y comprueba el healthcheck. No forma parte de `pytest` por defecto
(es lento); para ejecutarlo: `pytest -m docker`. Se salta si Docker no está disponible.

El despliegue en un servidor público (Render) sigue pendiente de decidir.

## Equipo

_Pendiente: nombres y reparto de tareas._
