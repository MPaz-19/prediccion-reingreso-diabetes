# Notebooks del proyecto

Un notebook por fase de CRISP-DM con código. La Fase 1 (entendimiento del negocio) no tiene código: está en el reporte final.
Cada notebook toma lo que guardó la fase anterior y termina guardando sus resultados en una carpeta y un .zip.

| Orden | Notebook | Entrada | Resultados guardados al final |
|---|---|---|---|
| 1 | `fase2_entendimiento_datos.ipynb` | `diabetic_data.csv` de UCI | `resultados_fase2/` y `.zip`: tablas de atributos, faltantes y clase, cuadro de calidad, figuras, `resumen_fase2.json` |
| 2 | `fase3_preparacion_datos.ipynb` | `diabetic_data.csv` | `datos_preparados_v1.0.0/` y `dataset_preparado_v1.0.0.zip`: variantes V1, V2 y V3 (.npz), transformadores (.joblib), columnas, manifiesto SHA-256, requirements |
| 3 | `fase4_modelado.ipynb` | El .zip de la Fase 3 | `resultados_fase4/` y la carpeta `ProyectoRNA_Fase4`: búsqueda de hiperparámetros, resultados de prueba, comparación pareada, figuras, informe |
| 4 | `fase5_evaluacion.ipynb` | El .zip de la Fase 4 | `resultados_fase5/` y `.zip`: estabilidad, comparación, capacidad, calibración, equidad, criterios, `resumen_fase5.json` |
| 5 | `fase6_despliegue.ipynb` | `diabetic_data.csv` y, opcional, el .zip de la Fase 3 | `artefactos_despliegue_v1.0.0/` y `.zip`: modelo, metadatos y referencia de monitoreo que usa la aplicación |

