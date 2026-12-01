# Predicción de reingreso hospitalario a 30 días en pacientes diabéticos

Aplicación de Streamlit que estima, al momento del alta, la probabilidad de que un paciente
diabético vuelva a hospitalizarse en menos de 30 días, y marca para seguimiento prioritario al
15 % de las altas con mayor riesgo.


**Aplicación en línea:** https://prediccion-reingreso-diabetes.streamlit.app/prediccion

## Resultados del modelo desplegado

Ensamble de cinco redes neuronales MLP (una capa oculta de 64 neuronas, ReLU) entrenadas sobre la
variante V2 de los datos. Conjunto de prueba: 14.781 altas de pacientes que el modelo nunca vio.

| Métrica | Valor | Referencia |
|---|---|---|
| AUC-PR | 0,203 (IC 95 % 0,188 a 0,221) | 0,112 al azar |
| AUC-ROC | 0,655 | 0,500 al azar |
| Recall al 15 % de capacidad | 29,3 % | 15 % al azar |
| Precisión al 15 % de capacidad | 21,4 % | 11,2 % al azar |

## Qué hace la aplicación

| Página | Uso |
|---|---|
| Inicio | Problema, resultados principales y aviso de uso |
| Predicción individual | Formulario de un alta, probabilidad, prioridad y explicación del riesgo |
| Predicción por lote | Subir un CSV de altas y descargar la lista ordenada por riesgo |
| Desempeño del modelo | Métricas, curva de capacidad, calibración y equidad |
| Monitoreo | Deriva de datos (PSI), desempeño y equidad de un lote nuevo |
| Acerca del proyecto | Fases de CRISP-DM y limitaciones |

## Estructura

```
app.py                       punto de entrada y navegación
pages/                       una página por sección
utils/preprocesamiento.py    la preparación de la Fase 3, usada igual en entrenamiento y en producción
utils/modelo.py              carga del modelo, predicción y explicación
utils/monitoreo.py           indicadores y umbrales del plan de monitoreo
modelo/                      modelo entrenado, metadatos y referencia para el monitoreo
datos/                       altas de ejemplo y lote de prueba en el formato original de UCI
scripts/entrenar_modelo.py   reentrena el modelo desde diabetic_data.csv
docs/                        plan de monitoreo y mantenimiento (Word) 
notebooks/                   todos los notebooks entregados desde la fase 2 a la 5
```

## Ejecutar en local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux o macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Se probó con Python 3.12. La versión de scikit-learn está fijada en `requirements.txt` porque el
modelo se guardó con ella; cambiarla puede impedir que el archivo del modelo se cargue.

## Reentrenar el modelo

Descargar `diabetic_data.csv` desde el repositorio de UCI y ejecutar:

```bash
python scripts/entrenar_modelo.py --datos diabetic_data.csv
```

El script repite la preparación de la Fase 3, la partición por paciente, el entrenamiento del
ensamble y la fijación del umbral, y reescribe los archivos de `modelo/` y `datos/`. Con
`--verificar v2_enriquecida.npz` compara la matriz construida contra la entregada en la Fase 3
y se detiene si no son idénticas. Con la semilla 42 el resultado es exactamente el de la Fase 5:
umbral 0,1757 y AUC-PR 0,2026 en prueba.

## Monitoreo y mantenimiento

El plan completo está en `docs/plan_monitoreo_mantenimiento.docx`. En resumen: la calidad de
entrada y la fracción de altas marcadas se revisan en cada lote; la deriva de 14 variables (PSI)
cada semana; el desempeño cada mes con las altas cuyo desenlace ya se conoce, y la equidad cada
trimestre. Los umbrales de alerta están en `utils/monitoreo.py` y la página Monitoreo de la
aplicación los aplica a cualquier lote.

## Datos

Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of
70,000 Clinical Database Patient Records.* BioMed Research International. Conjunto
*Diabetes 130-US Hospitals for Years 1999-2008*, UCI Machine Learning Repository, licencia
CC BY 4.0. Los datos se publicaron desidentificados.

## Aviso

Herramienta de apoyo para priorizar el seguimiento después del alta. No reemplaza el criterio
clínico ni debe usarse para negar atención. Los datos son de hospitales de Estados Unidos entre
1999 y 2008; antes de usar el modelo en otro contexto hay que validarlo con datos locales.
