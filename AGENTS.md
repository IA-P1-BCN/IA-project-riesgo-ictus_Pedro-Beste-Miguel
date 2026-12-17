# AGENTS.md

Contexto de trabajo para agentes y colaboradores del proyecto **riesgo de ictus con redes neuronales y MLOps**
(bootcamp F5, equipo). Las instrucciones completas del encargo están en `INSTRUCCIONES.md`; las especificaciones
de trabajo en `specs/`.

## Objetivo

Prototipo que recibe los datos de un paciente y lo clasifica (ictus sí / no) antes de la consulta médica,
más un informe de rendimiento que justifique si el modelo se puede dar por bueno.

- El dataset indica si el paciente **tuvo** un ictus, no un riesgo futuro. Es clasificación, no pronóstico.
- Solo ~5 % de positivos. **Accuracy no sirve.** La métrica principal es el **recall de la clase positiva**,
  sin que la precisión se hunda. Reportar también precisión, F1 y AUC-ROC.

## Reglas de metodología (no negociables)

1. **Test se mira una sola vez.** Modelo, hiperparámetros y umbral se eligen con validación (o validación
   cruzada). Nunca ajustar nada mirando el test.
2. **Diferencia train/test > 5 puntos** en métricas clave = señal de alarma: explicarla en el informe, no
   maquillarla.
3. **Desbalance** tratado de forma explícita (`class_weight`, sobremuestreo dentro del pipeline de train
   solamente, o ajuste del umbral) y justificado. Nunca sobremuestrear antes del split. Decidido en
   `specs/adr-001-tratamiento-desbalance.md`: `class_weight='balanced'` más ajuste del umbral con precisión
   mínima del 20 %, sin sobremuestreo ni submuestreo.
4. **Regularización**: Dropout, EarlyStopping, L2 cuando proceda; curvas de pérdida guardadas.
5. **MLflow**: mínimo 5 experimentos. Mismas métricas en todos. Cada run guarda parámetros, métricas y el
   paquete del modelo (modelo + preprocesado + configuración). En los estudios de ajuste, el run padre guarda el
   paquete y los trials anidados sus parámetros y métricas. La regla de elección del modelo final va en el README.
6. **Preprocesado en un único sitio**: `src/preprocesado.py`. Una función recibe un DataFrame y devuelve X listo.
   Train y la app usan esa misma función.
7. **Reproducibilidad**: semillas fijas, dependencias en `requirements.txt`, sin rutas absolutas.

## Estructura

```
data/          CSV del dataset (stroke_dataset.csv, no versionado) y base SQLite de predicciones
notebooks/     EDA y exploración (01_eda_y_modelos.ipynb)
src/           preprocesado.py, train.py
app/           streamlit_app.py (formulario de paciente y predicción)
modelos/       modelo final, preprocesado y configuración (SÍ versionado)
tests/         pytest (preprocesado y app)
specs/         requisitos y criterios de evaluación
requirements.txt, .env.example, .gitignore, README.md, Dockerfile (nivel avanzado)
```

## Stack

- Python **3.12** (instalado: 3.12.10 en Windows; el encargo menciona 3.12.0, compatible).
- Datos: pandas, numpy. Baseline: scikit-learn. Red neuronal: Keras (TensorFlow).
- Experimentos: MLflow. Ajuste de hiperparámetros: Optuna. Aplicación: Streamlit. Persistencia de entradas y
  predicciones: SQLite.
- Calidad: pytest. Despliegue: Docker (nivel avanzado); Render pendiente de decidir.

## Convenciones

- Idioma: **código, nombres de variables y comentarios en inglés**; documentación (README, specs, AGENTS.md) en español.
- Nombres de ficheros y variables en minúsculas con guiones bajos.
- No commitear datos, secretos (`.env`), `mlruns/` ni entornos virtuales. Sí se versiona el modelo final en `modelos/`.
- Los secretos y rutas configurables van en `.env` (plantilla en `.env.example`), nunca hardcodeados.
- Cada función pública de `src/` y `app/` documentada con docstring.

## Git y colaboración

Repositorio: `IA-P1-BCN/IA-project-riesgo-ictus_Pedro-Beste-Miguel`.
Equipo: Pedro (`PDguezPgr`), Beste (`BesteOzaydin`) y Miguel (`mmatesanzg23`).

### Ramas

- `main`: versión entregable. Solo recibe la PR final `dev → main`, al terminar el proyecto.
- `dev`: integración. Recibe las PR de issues.
- Ramas de issue: `tipo/<n>-descripcion-corta`, creadas desde `dev`. Tipos: `feature`, `experimento`, `fix`, `docs`.
  Ejemplo: `feature/1-estructura-inicial`.
- Nadie hace push directo a `main` ni a `dev`. Ambas tienen protección: PR obligatoria y 1 aprobación.

### Flujo por issue

1. Cada tarea es un issue de GitHub, etiquetado con su hito (1 a 5) y asignado a una persona.
2. Crear la rama desde `dev`: `git switch -c feature/<n>-descripcion dev`.
3. Commits pequeños, en imperativo y en español, referenciando el issue cuando aporte contexto.
4. Abrir la PR hacia `dev` con `Closes #<n>` en la descripción.
5. Revisión: la aprueba **otro miembro del equipo**. Quien abre la PR nunca la aprueba.
6. Merge con **merge commit** (no squash ni rebase), para conservar el historial de cada persona.
7. La rama se borra tras el merge (automático en GitHub, y en local con `git branch -d`).

### PR final

- `dev → main` al terminar el proyecto, con su propia PR revisada por un miembro distinto de quien la abre.

### Commits

- Mensaje en imperativo: `Añade preprocesado de variables categóricas`.
- Se evalúa el historial de commits de cada persona: que los commits reflejen el trabajo real.

## Tablero Kanban

Columnas sugeridas: Backlog · En curso · Revisión · Hecho. Cada tarea enlaza con el hito correspondiente
de `INSTRUCCIONES.md` (1 a 5).

## Comandos

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train --modelo baseline --config .env                  # entrenar y registrar un candidato en MLflow
python -m src.tuning --config .env --trials 20 --n-splits 3          # ajustar la red densa y registrarlo en MLflow
python -m src.seleccion --config .env                                # elegir el modelo entre los 6 candidatos de la semilla y congelar su umbral
python -m src.evaluacion_final --config .env --marcar-produccion     # evaluación única en test, informe.md y paquete válido para producción
streamlit run app/streamlit_app.py   # servir la app en local
pytest                               # tests
```

## Qué no hacer

- No usar el test para elegir umbral, modelo o hiperparámetros.
- No introducir fuga de datos (estadísticas calculadas sobre todo el dataset antes del split).
- No cambiar la métrica de comparación entre experimentos a mitad del proyecto.
- No borrar `INSTRUCCIONES.md` ni `briefing_proyecto_ictus.pdf`.
