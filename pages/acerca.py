import streamlit as st

from utils.interfaz import AVISO, encabezado, metadatos

encabezado('Acerca del proyecto', 'Metodología CRISP-DM aplicada de principio a fin')
md = metadatos()

st.markdown("""
**Problema.** Identificar, al momento del alta, a los pacientes diabéticos con mayor riesgo de
volver a hospitalizarse en menos de 30 días, para concentrar en ellos el seguimiento.

**Datos.** *Diabetes 130-US hospitals for years 1999-2008* (UCI Machine Learning Repository,
Strack et al., 2014): 101.766 hospitalizaciones de 71.518 pacientes en 130 hospitales de Estados
Unidos, con 50 atributos. El conjunto se publicó desidentificado.
""")

st.markdown('##### Recorrido por las fases')
st.markdown("""
| Fase | Resultado principal |
|---|---|
| 1. Entendimiento del negocio | Objetivo de negocio, criterios de éxito CE1 a CE5 y meta de superar la línea base |
| 2. Entendimiento de los datos | Auditoría de calidad: faltantes, códigos encubiertos, 30 % de pacientes repetidos |
| 3. Preparación de los datos | Limpieza, 10 variables derivadas, partición 70/15/15 por paciente, variantes V1, V2 y V3 |
| 4. Modelado | Cinco modelos comparados; la red MLP sobre V2 obtuvo el mejor AUC-PR |
| 5. Evaluación | Empate práctico entre modelos; ensamble de 5 redes; 4 de 5 criterios cumplidos |
| 6. Despliegue | Esta aplicación, el repositorio y el plan de monitoreo y mantenimiento |
""")

st.markdown('##### Limitaciones que hay que tener presentes')
st.markdown("""
- Los datos son de 1999 a 2008 y de hospitales de Estados Unidos. Antes de usar el modelo en otro
  lugar o época hay que validarlo con datos locales y recientes.
- El modelo detecta cerca de 3 de cada 10 reingresos cuando se sigue al 15 % de las altas. Es una
  herramienta de priorización, no un diagnóstico.
- Los grupos pequeños (algunas razas) tienen muy pocos reingresos para medir su desempeño con
  confianza; el plan de monitoreo los revisa por separado.
- Raza y sexo se conservan solo para poder auditar la equidad del modelo.
""")

st.markdown('##### Créditos')
st.markdown(f"""
Proyecto del curso de Redes Neuronales Artificiales · Ingeniería de Sistemas ·
Universidad del Cauca.

Modelo versión {md['version_modelo']}, entrenado con scikit-learn {md['entorno']['scikit-learn']}.
""")
st.info(AVISO, icon=':material/medical_information:')
