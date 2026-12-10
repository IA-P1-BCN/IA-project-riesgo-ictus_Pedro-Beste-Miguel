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

## Control de overfitting

- Diferencia train vs. test en recall y F1. Si supera **5 puntos**, documentar y explicar.
- Curvas de pérdida train/validación guardadas como artefacto en MLflow.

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
