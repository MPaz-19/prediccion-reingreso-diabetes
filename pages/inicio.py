import streamlit as st

from utils.interfaz import AVISO, encabezado, metadatos, miles, num, pct, tarjeta

md = metadatos()
prueba = md['prueba']

encabezado('Reingreso hospitalario a 30 días en pacientes diabéticos',
           'Prototipo de despliegue · Fase 6 de CRISP-DM')

st.markdown(
    'Cerca de **uno de cada nueve** pacientes diabéticos vuelve a hospitalizarse en los 30 días '
    'siguientes al alta. Cada reingreso cuesta una cama, empeora el pronóstico y en muchos casos '
    'se habría evitado con una llamada, un control temprano o un ajuste de la medicación.\n\n'
    'El hospital no puede hacer ese seguimiento a todos los pacientes. Esta aplicación estima, '
    'al momento del alta, la probabilidad de reingreso de cada paciente y marca a los que deberían '
    'recibir seguimiento prioritario, de forma que la lista quepa en la capacidad del equipo: '
    f'**el {pct(md["capacidad"], 0)} de las altas**.')

st.write('')
c1, c2, c3, c4 = st.columns(4)
with c1:
    tarjeta(pct(prueba['recall']), 'de los reingresos quedan en la lista prioritaria', roja=True)
with c2:
    tarjeta(pct(prueba['precision']), 'de los marcados reingresa (el azar daría 11,2 %)')
with c3:
    tarjeta(pct(prueba['marcados']), 'de las altas se marcan para seguimiento')
with c4:
    tarjeta(num(prueba['auc_pr']),
            f"AUC-PR en prueba (línea base {num(md['linea_base_auc_pr'])})")

st.write('')
st.subheader('Cómo usar la aplicación')
c1, c2 = st.columns(2)
with c1:
    st.markdown(
        '**Predicción individual.** Se llenan los datos de un alta y se obtiene la probabilidad, '
        'la prioridad y qué grupo de datos empuja el riesgo hacia arriba o hacia abajo.\n\n'
        '**Predicción por lote.** Se sube un CSV con las altas del día en el formato del conjunto '
        'de UCI y se descarga la lista ordenada por riesgo.')
with c2:
    st.markdown(
        '**Desempeño del modelo.** Métricas en el conjunto de prueba, curva de capacidad, '
        'calibración y revisión de equidad.\n\n'
        '**Monitoreo.** Revisa si un lote nuevo se parece a los datos de entrenamiento y, cuando '
        'ya se conoce el desenlace, si el modelo mantiene su desempeño.')

st.info(AVISO, icon=':material/medical_information:')

with st.expander('Modelo desplegado'):
    st.markdown(
        f"- **Modelo:** {md['modelo']}\n"
        f"- **Versión:** {md['version_modelo']} · entrenado el {md['fecha_entrenamiento']}\n"
        f"- **Datos:** {miles(md['datos']['entrenamiento'])} altas de entrenamiento, "
        f"{miles(md['datos']['validacion'])} de validación y {miles(md['datos']['prueba'])} "
        "de prueba, separadas por paciente\n"
        f"- **Umbral de decisión:** {num(md['umbral'], 4)}, fijado en validación para marcar "
        "el 15 % de las altas")
