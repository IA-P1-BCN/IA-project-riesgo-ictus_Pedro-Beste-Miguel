# Criterios de evaluación y de elección del modelo

## Métricas

| Métrica | Uso |
|---------|-----|
| **Recall (clase 1)** | Principal. De los pacientes con ictus, cuántos detectamos. |
| Precisión (clase 1) | Control: no debe hundirse a costa del recall. |
| F1 (clase 1) | Resumen recall/precisión. |
| AUC-ROC | Calidad de ordenación independiente del umbral. |
| Matriz de confusión | Falsos negativos y falsos positivos en test. |

La accuracy se reporta solo como referencia; no se usa para decidir.

## Protocolo de datos

- Split estratificado por `stroke`: train / validación / test. Semilla fija.
- Test reservado: se evalúa **una sola vez** por modelo final.
- Preprocesado (imputación, escalado, codificación) ajustado solo con train.
- Sobremuestreo, si se usa, solo dentro del conjunto de entrenamiento.

## Regla de elección del modelo (en README)

El texto para el equipo está en el [README](../README.md#regla-de-elección-del-modelo). Se aplica solo con
validación, antes de mirar el test:

1. Filtrar experimentos con **precisión de validación >= 20 %** ([ADR-001](adr-001-tratamiento-desbalance.md)).
2. Entre los que pasan, elegir el de **mayor recall de validación**.
3. Desempate: mayor AUC-ROC de validación; si persiste, el modelo más simple.
4. Umbral de decisión elegido en validación para maximizar recall con la precisión mínima del 20 %.
5. Evaluar el modelo y el umbral elegidos **una sola vez** en test, sin cambiarlos después.

## Validación cruzada (M-02)

Se aplica al baseline (regresión logística) para medir cuánto dependen el umbral y las métricas de la partición.
Implementación: `src/validacion_cruzada.py` (`python -m src.validacion_cruzada`; `--anidado` para la variante
anidada).

- **Datos**: solo el conjunto de desarrollo (train + validación, split 65 / 15 / 20). El **test no participa**; se
  sigue reservando para la evaluación única del modelo final.
- **Pliegues**: 5, `StratifiedKFold` con semilla fija y mezcla, estratificados por `stroke`.
- **Sin fuga**: en cada pliegue, el preprocesado se ajusta solo con las filas de entrenamiento del pliegue y se
  aplica a su validación.
- **Umbral**: se elige en la validación de cada pliegue con la misma regla y precisión mínima del 20 % que el
  modelo final. Sus métricas usan ese umbral, así que son **optimistas**; no sustituyen la evaluación en test.
- **Variante anidada**: para estimar el procedimiento sin ese optimismo, dentro de cada pliegue externo se hace una
  validación cruzada interna (3 pliegues por defecto, `--pliegues-internos`) sobre su train. Con las predicciones
  fuera de pliegue se elige el umbral, que se aplica a la validación externa; esas filas no participaron en
  elegirlo. El modelo de cada pliegue externo es el mismo, así que el AUC coincide y solo cambian el umbral y las
  métricas que dependen de él.
- **Limitación de calibración (anidada)**: el umbral se elige con modelos internos entrenados con
  `(n_splits_internos - 1) / n_splits_internos` del train externo, mientras que el modelo evaluado se ajusta con
  todo el train externo. Las probabilidades pueden desplazarse con el tamaño de entrenamiento, así que el umbral
  no está exactamente calibrado para el modelo externo. Es una limitación conocida de la CV anidada, no un error:
  elimina el sesgo optimista de elegir el umbral en las mismas filas, pero no garantiza la calibración. No se
  corrige con más pliegues internos; el umbral final se eligió y congeló en #22.
- **Salida**: umbral, recall, precisión, F1 y AUC-ROC por pliegue, y media ± desviación típica (muestral) entre
  pliegues.
- **Lectura**: el AUC-ROC mide la estabilidad de la ordenación; la dispersión del umbral y del recall mide cuánto
  depende el punto de corte de la muestra de validación. Un recall estable entre pliegues da más confianza que un
  único valor de validación.

Resultados del baseline (semilla 42): umbral 0,774 ± 0,047, recall 0,455 ± 0,131, precisión 0,212 ± 0,011,
F1 0,284 ± 0,025, AUC-ROC 0,837 ± 0,013. El AUC es estable y la precisión se mantiene; el umbral (0,71-0,81) y el
recall (0,33-0,60) varían porque cada pliegue tiene solo ~40 positivos. Detalle en el
[README](../README.md#validación-cruzada-del-baseline-m-02).

Resultados de la variante anidada (semilla 42, 3 pliegues internos): umbral 0,802 ± 0,027, recall 0,384 ± 0,093,
precisión 0,231 ± 0,064, F1 0,279 ± 0,052, AUC-ROC 0,837 ± 0,013. El umbral más alto y el recall menor cuantifican
el optimismo de elegir el umbral en la misma validación. La precisión media sube, pero queda por debajo del 20 % en
2 de los 5 pliegues: la regla solo garantiza el umbral en los datos con los que se elige, no en datos nuevos. Esta
es la estimación que debe usarse para valorar el procedimiento; ninguna de las dos sustituye la evaluación en test.

## Control de overfitting

- Diferencia train vs. test en recall y F1. Si supera **5 puntos**, documentar y explicar.
- Curvas de pérdida train/validación guardadas como artefacto en MLflow.
- La validación cruzada (M-02) aporta la dispersión entre particiones; su variante anidada estima el procedimiento
  completo sin el sesgo de elegir el umbral en la misma validación, pero ninguna sustituye la evaluación única en test.

## Preguntas abiertas

1. ¿Despliegue en Render: se hace de verdad o queda preparado? (Pendiente.)
2. El CSV tiene 4981 filas; el dataset de Kaggle tiene 5110. ¿Es la versión correcta?

## Registro y paquete de cada ejecución

`guardar_paquete` reúne el modelo, el preprocesador ajustado y la configuración
JSON en `paquete.zip`. La escritura sustituye el paquete anterior solo cuando
el nuevo archivo está completo. `cargar_paquete` devuelve esos tres componentes.
Carga únicamente paquetes procedentes del equipo o de una fuente de confianza,
porque el modelo y el preprocesador se serializan con pickle.

`registrar_run` recibe la URI de seguimiento, el nombre del experimento, los
parámetros, las métricas de evaluación y el directorio del paquete. Registra el
paquete como artefacto `modelo/paquete.zip` y devuelve el identificador de la
ejecución. Para el trabajo local, usa `MLFLOW_TRACKING_URI=sqlite:///mlflow.db`.

### Entrenamiento de candidatos

`python -m src.train --modelo baseline --config .env` entrena el
baseline. Usa `--modelo keras` para la red densa o `--modelo modulo:fabrica`
para cargar una fábrica que recibe la semilla y devuelve un `ModeloRiesgo`.
El comando sin `--modelo` ejecuta el informe del baseline por separado.
El comando ajusta el preprocesador y el modelo con entrenamiento, registra las
métricas en validación con el umbral inicial de 0,5 y adjunta el paquete a la
ejecución. La selección del umbral definitivo y la evaluación en test se hacen
en las tareas correspondientes. Cada candidato se guarda como artefacto de su
ejecución, sin sobrescribir el paquete final de `modelos/`.

### Los cinco candidatos (E-09)

Los cinco candidatos se ejecutan con el mismo `.env` y la misma semilla (`RANDOM_SEED` de `.env`; `42` en
`.env.example`) para que la comparación sea válida. El split es el de `src/train.py` (65 / 15 / 20 %,
estratificado). Cada run registra parámetros, métricas de validación y el artefacto `modelo/paquete.zip`; el test
no se toca.

Comandos, desde la raíz del repositorio:

```bash
python -m src.train --modelo baseline --config .env
python -m src.train --modelo keras --config .env
python -m src.train --modelo src.experimentos:red_pequena --config .env
python -m src.train --modelo src.experimentos:red_regularizada --config .env
python -m src.train --modelo src.experimentos:red_sin_pesos --config .env
```

| Candidato | Fábrica / parámetros | Umbral | Recall | Precisión | F1 | AUC-ROC |
|---|---|---|---|---|---|---|
| `baseline` | `RegresionLogisticaRiesgo`, `class_weight='balanced'`, `max_iter=1000` | 0,6898 | 0,568 | 0,200 | 0,296 | 0,838 |
| `keras` | `RedDensa(hidden_units=(64, 32))`, dropout 0,3, L2 1e-4 | 0,7072 | 0,405 | 0,200 | 0,268 | 0,807 |
| `red_pequena` | `RedDensa(hidden_units=(32,))` | 0,7070 | 0,432 | 0,205 | 0,278 | 0,826 |
| `red_regularizada` | `RedDensa(dropout=0,5, l2=1e-3)` | 0,6960 | 0,405 | 0,205 | 0,273 | 0,828 |
| `red_sin_pesos` | `RedDensa(class_weight=None)` | 0,1673 | 0,324 | 0,203 | 0,250 | 0,837 |

Las métricas de la tabla son las de **validación con el umbral elegido** (`*_umbral_elegido`), las que usa la
regla del README y la #22. Las métricas con umbral fijo 0,5 quedan en el run de MLflow y en la tabla de referencia
del [README](../README.md#experimentos-cinco-candidatos-e-09). Los `run_id` son locales (`mlflow.db` no se
versiona); los comandos y la semilla permiten reproducir cada run. La fila del `baseline` coincide con la de
validación del informe del README, lo que confirma la consistencia de la configuración. Los cinco paquetes se
registraron con `valido_produccion=False`; solo el paquete final de `modelos/` se marca válido (#25). No se elige
ganador aquí: la decisión es de #22.

### Ajuste de hiperparámetros (M-03)

El ajuste se hace con **Optuna** (TPE con semilla) sobre `RedDensa`. La búsqueda se evalúa con validación cruzada
estratificada de 3 pliegues sobre el split de **train**; la validación queda reservada para el candidato final y el
test no se toca. Espacio: arquitectura (`(32,)`, `(64,)`, `(64, 32)`, `(128, 64)`, `(128, 64, 32)`), dropout
`[0,0; 0,6]` en pasos de 0,1, L2 `[1e-6; 1e-2]` logarítmico, learning rate `[1e-4; 1e-2]` logarítmico y batch size
`{16, 32, 64}`. Fijos: `class_weight='balanced'` (ADR-001), 100 épocas y `patience=10`.

El objetivo es el recall out-of-fold con el umbral de ADR-001 elegido sobre las probabilidades out-of-fold
agrupadas. Ese umbral se elige dentro de train, por lo que la validación no interviene; es una estimación algo
optimista para ordenar configuraciones, igual que en la validación cruzada del baseline, no una métrica final.

Cada estudio se registra en MLflow en el experimento `<MLFLOW_EXPERIMENT_NAME>_tuning` (`riesgo_ictus_tuning` con
el `.env` de ejemplo): un run padre por estudio, runs anidados por trial con parámetros y métricas `*_oof`, y el
paquete `modelo/paquete.zip` más `mejor_config.json` en el padre. El paquete se registra con
`valido_produccion=False`, como los candidatos. Comando:

```bash
python -m src.tuning --config .env --trials 20 --n-splits 3 --estudio m03-optuna
```

El candidato ajustado se compara con los cinco candidatos bajo la misma regla del README. Detalle y resultados en
[README](../README.md#ajuste-de-hiperparámetros-m-03).

### Selección del modelo y umbral (E-11, #22)

Se aplica la regla de este documento a los seis candidatos, solo con métricas de validación. Ganador: `baseline`,
con umbral congelado 0,6898 (recall de validación 0,568, precisión 0,200, AUC-ROC 0,838). La decisión, con todos los
candidatos, está en `modelos/seleccion.json` y en la [sección del README](../README.md#decisión-de-selección-y-umbral-congelado-e-11-22).
La precisión del ganador está justo en el mínimo del 20 %. El paquete quedó con `valido_produccion=True` tras la
evaluación única en test (#25). En test, la precisión (0,167) queda por debajo del 20 %, aunque su intervalo
bootstrap incluye 0,20. La aceptación de esta limitación queda formalizada en
[ADR-001, sección 5](adr-001-tratamiento-desbalance.md) (PR #64, review aprobatoria).

### Evaluación final en test (E-13, #25)

El modelo y el umbral del paquete se evalúan una sola vez en test, sin reentrenar ni elegir nada. El comando carga
`modelos/paquete.zip`, aplica el umbral congelado y escribe `informe.md`:

```bash
python -m src.evaluacion_final --config .env --marcar-produccion
```

El informe incluye recall, precisión, F1, AUC-ROC, matriz de confusión, intervalos bootstrap, la diferencia
train/test y las variables más influyentes. Tras la evaluación, el paquete queda con `valido_produccion=True`.
Resultado: recall 0,560, precisión 0,167, F1 0,257, AUC-ROC 0,843; TN 807, FP 140, FN 22, TP 28. El recall de test
es 5,5 puntos inferior al de train (alarma RF-06), pero el IC bootstrap de la diferencia incluye el 0.

Si la precisión de test queda por debajo de `precision_minima`, `informe.md` añade un aviso explícito que remite a
ADR-001, sección 5. El paquete guarda `metricas_test` e `ic_test` (intervalos bootstrap) y la app muestra la precisión
de test con su intervalo, sin presentarla como garantizada.
