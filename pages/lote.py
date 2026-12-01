import os

import pandas as pd
import streamlit as st

from utils.interfaz import AVISO, SEXO, encabezado, miles, modelo, pct, tarjeta
from utils.modelo import RAIZ, predecir
from utils.preprocesamiento import COLUMNAS_ENTRADA

encabezado('Predicción por lote',
           'Lista de altas ordenada por riesgo, lista para el equipo de seguimiento')

m = modelo()

origen = st.radio('Altas a evaluar', ['Usar el archivo de ejemplo (500 altas)', 'Subir un CSV'],
                  horizontal=True)
if origen == 'Subir un CSV':
    archivo = st.file_uploader('CSV en el formato del conjunto de UCI (diabetic_data.csv)',
                               type='csv')
    with st.expander('Columnas obligatorias'):
        st.code(', '.join(COLUMNAS_ENTRADA), language=None)
        st.caption('Las demás columnas se conservan en la salida. Si el archivo trae la columna '
                   'readmitted, se calcula además el desempeño del lote.')
    if archivo is None:
        st.stop()
    altas = pd.read_csv(archivo)
else:
    altas = pd.read_csv(os.path.join(RAIZ, 'datos', 'altas_ejemplo.csv'))

try:
    res = predecir(m, altas)
except ValueError as e:
    st.error(str(e))
    st.stop()

validas = res['motivo_exclusion'] == ''
prior = res['prioridad'] == 'Seguimiento prioritario'

c1, c2, c3, c4 = st.columns(4)
with c1:
    tarjeta(miles(len(altas)), 'altas en el archivo')
with c2:
    tarjeta(miles(prior.sum()), 'para seguimiento prioritario', roja=True)
with c3:
    tarjeta(pct(prior.sum() / max(validas.sum(), 1)), 'de las altas evaluables')
with c4:
    tarjeta(miles((~validas).sum()), 'fuera del alcance del modelo')

salida = pd.concat([altas, res], axis=1)
salida = salida.sort_values('probabilidad', ascending=False, na_position='last')
mostrar = [c for c in ['encounter_id', 'patient_nbr', 'age', 'gender', 'time_in_hospital',
                       'number_inpatient', 'diag_1'] if c in salida.columns]
mostrar += ['probabilidad', 'prioridad', 'motivo_exclusion']

vista = salida[mostrar].copy()
if 'gender' in vista.columns:
    vista['gender'] = vista['gender'].map(SEXO).fillna(vista['gender'])

st.write('')
st.dataframe(
    vista, hide_index=True, height=420,
    column_config={
        'probabilidad': st.column_config.ProgressColumn(
            'Probabilidad', format='%.3f', min_value=0.0, max_value=1.0),
        'prioridad': 'Prioridad', 'motivo_exclusion': 'Fuera de alcance',
        'encounter_id': 'Encuentro', 'patient_nbr': 'Paciente', 'age': 'Edad',
        'gender': 'Sexo', 'time_in_hospital': 'Días', 'number_inpatient': 'Hosp. previas',
        'diag_1': 'Diag. principal'})

st.download_button('Descargar resultados (CSV)', salida.to_csv(index=False).encode('utf-8'),
                   'predicciones_reingreso.csv', 'text/csv', type='primary')

if 'readmitted' in altas.columns:
    y = (altas.loc[validas, 'readmitted'] == '<30').astype(int)
    tp = int((prior[validas] & (y == 1)).sum())
    st.write('')
    st.markdown('##### Desenlace conocido en este archivo')
    st.markdown(
        f'El archivo trae la columna readmitted. De {miles(y.sum())} pacientes que reingresaron, '
        f'**{miles(tp)}** estaban en la lista prioritaria (recall {pct(tp / max(y.sum(), 1))}); '
        f'de los {miles(prior.sum())} marcados, reingresó el '
        f'{pct(tp / max(prior.sum(), 1))}. Con pocos casos estas cifras varían mucho: '
        'la evaluación formal se hace en la página de monitoreo.')

st.info(AVISO, icon=':material/medical_information:')
