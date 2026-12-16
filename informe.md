## Informe de rendimiento del modelo final

Umbral de decisión: **0,6898** (elegido en validación).

| Partición | Recall | Precisión | F1 | AUC-ROC | Positivos |
|---|---|---|---|---|---|
| train | 0,615 | 0,176 | 0,274 | 0,847 | 161 |
| test | 0,560 | 0,167 | 0,257 | 0,843 | 50 |

**Matriz de confusión**

| Partición | TN | FP | FN | TP |
|---|---|---|---|---|
| train | 2612 | 463 | 62 | 99 |
| test | 807 | 140 | 22 | 28 |

**Intervalos de confianza (bootstrap, 95 %) en test:**

- Recall: [0,420; 0,698].
- Precisión: [0,111; 0,221].

**Diferencia test - train:**

- Recall: -0,055 (alarma: supera los 5 puntos).
- Precisión: -0,009 (dentro del margen de 5 puntos).
- F1: -0,017 (dentro del margen de 5 puntos).
- AUC-ROC: -0,004 (dentro del margen de 5 puntos).

**Aviso de precisión en test.** La precisión de test (0,167; IC 95 % bootstrap [0,111; 0,221]) queda por debajo del mínimo del 20 % fijado en ADR-001. Su aceptación está documentada en ADR-001, sección 5 (PR #64, review aprobatoria); no se presenta como garantizada.

**Variables más influyentes (regresión logística).**

Coeficientes ordenados por valor absoluto. Las variables numéricas están estandarizadas (efecto por desviación típica); las categóricas se comparan con su categoría de referencia.

| Variable | Coeficiente |
|---|---|
| age | +1,772 |
| work_type = children | +0,793 |
| work_type = Govt_job | -0,493 |
| work_type = Self-employed | -0,379 |
| smoking_status = never smoked | -0,323 |
| gender = Male | -0,268 |
| work_type = Private | -0,222 |
| ever_married = Yes | -0,222 |
| avg_glucose_level | +0,209 |
| Residence_type = Urban | -0,201 |
