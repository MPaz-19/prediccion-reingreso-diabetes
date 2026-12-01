import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from utils.interfaz import (A1C, AVISO, AZUL, DESTINO_ALTA, DOSIS, ESPECIALIDADES,
                            FUENTE_INGRESO, GLUCOSA, GRUPO_DIAGNOSTICO, NOMBRE_MEDICAMENTO,
                            RAZA, ROJO, SEXO, TIPO_INGRESO, encabezado, metadatos, modelo, num,
                            pct, referencia)
from utils.modelo import explicar, predecir
from utils.preprocesamiento import MEDICAMENTOS, ORDEN_EDAD, agrupar_icd9

encabezado('Predicción individual',
           'Datos de una hospitalización al momento del alta')

m, md, ref = modelo(), metadatos(), referencia()
tipica = ref['alta_tipica']

# Dos puntos de partida para llenar el formulario
EJEMPLOS = {
    'Alta típica': dict(edad=7, sexo='Female', raza='Caucasian', tipo=1, fuente=7, destino=1,
                        esp='?', dias=4, n_diag=8, n_lab=44, n_proc=1, n_med=15, n_inp=0,
                        n_eme=0, n_out=0, d1='428', d2='276', d3='250', a1c='None',
                        glu='None', insulin='Steady'),
    'Paciente con historial de reingresos': dict(
        edad=7, sexo='Male', raza='Caucasian', tipo=1, fuente=7, destino=3,
        esp='InternalMedicine', dias=7, n_diag=9, n_lab=60, n_proc=1, n_med=22, n_inp=3,
        n_eme=2, n_out=1, d1='428', d2='403', d3='250.6', a1c='>8', glu='None',
        insulin='Up'),
}
ejemplo = st.radio('Valores iniciales del formulario', list(EJEMPLOS), horizontal=True)
E = EJEMPLOS[ejemplo]
sufijo = list(EJEMPLOS).index(ejemplo)


def elegir(etiqueta, opciones, defecto, clave):
    claves = list(opciones)
    return st.selectbox(etiqueta, claves, index=claves.index(defecto),
                        format_func=lambda k: opciones[k], key=f'{clave}_{sufijo}')


with st.form('alta'):
    st.markdown('##### Paciente e ingreso')
    c1, c2, c3 = st.columns(3)
    with c1:
        edad = st.selectbox('Edad', list(ORDEN_EDAD), index=E['edad'], key=f'edad_{sufijo}',
                            format_func=lambda e: e.replace('[', '').replace(')', '') + ' años')
        sexo = elegir('Sexo', SEXO, E['sexo'], 'sexo')
        raza = elegir('Raza', RAZA, E['raza'], 'raza')
    with c2:
        tipo = elegir('Tipo de ingreso', TIPO_INGRESO, E['tipo'], 'tipo')
        fuente = elegir('Fuente del ingreso', FUENTE_INGRESO, E['fuente'], 'fuente')
        destino = elegir('Destino al alta', DESTINO_ALTA, E['destino'], 'destino')
    with c3:
        especialidad = elegir('Especialidad que lo admitió', ESPECIALIDADES, E['esp'], 'esp')
        dias = st.slider('Días de estancia', 1, 14, E['dias'], key=f'dias_{sufijo}')
        n_diag = st.slider('Número de diagnósticos registrados', 1, 16, E['n_diag'],
                           key=f'ndiag_{sufijo}')

    st.markdown('##### Atención durante la estancia')
    c1, c2, c3 = st.columns(3)
    with c1:
        n_lab = st.number_input('Pruebas de laboratorio', 1, 132, E['n_lab'], key=f'lab_{sufijo}')
    with c2:
        n_proc = st.number_input('Procedimientos (no de laboratorio)', 0, 6, E['n_proc'],
                                 key=f'proc_{sufijo}')
    with c3:
        n_med = st.number_input('Medicamentos distintos administrados', 1, 81, E['n_med'],
                                key=f'med_{sufijo}')

    st.markdown('##### Historial del último año')
    c1, c2, c3 = st.columns(3)
    with c1:
        n_inp = st.number_input('Hospitalizaciones previas', 0, 21, E['n_inp'], key=f'inp_{sufijo}')
    with c2:
        n_eme = st.number_input('Visitas a urgencias', 0, 76, E['n_eme'], key=f'eme_{sufijo}')
    with c3:
        n_out = st.number_input('Consultas ambulatorias', 0, 42, E['n_out'], key=f'out_{sufijo}')

    st.markdown('##### Diagnósticos (código ICD-9) y laboratorio')
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        d1 = st.text_input('Principal', E['d1'], key=f'd1_{sufijo}', help='Ejemplo: 428 insuficiencia cardiaca, '
                           '250.02 diabetes, 486 neumonía, 410 infarto')
    with c2:
        d2 = st.text_input('Secundario', E['d2'], key=f'd2_{sufijo}')
    with c3:
        d3 = st.text_input('Adicional', E['d3'], key=f'd3_{sufijo}')
    with c4:
        a1c = elegir('HbA1c', A1C, E['a1c'], 'a1c')
    with c5:
        glu = elegir('Glucosa sérica máxima', GLUCOSA, E['glu'], 'glu')

    with st.expander('Medicación para la diabetes', expanded=False):
        cols = st.columns(5)
        meds = {}
        for i, med in enumerate(MEDICAMENTOS):
            with cols[i % 5]:
                meds[med] = elegir(NOMBRE_MEDICAMENTO[med], DOSIS,
                                   E['insulin'] if med == 'insulin' else 'No', med)

    enviado = st.form_submit_button('Calcular riesgo', type='primary', width='stretch')

if not enviado:
    st.caption('El alta típica usa la moda o la mediana de cada campo en el entrenamiento. '
               'Cambie cualquier valor y pulse Calcular riesgo.')
    st.stop()

alta = {
    'race': raza, 'gender': sexo, 'age': edad, 'admission_type_id': tipo,
    'discharge_disposition_id': destino, 'admission_source_id': fuente,
    'time_in_hospital': dias, 'medical_specialty': especialidad,
    'num_lab_procedures': n_lab, 'num_procedures': n_proc, 'num_medications': n_med,
    'number_outpatient': n_out, 'number_emergency': n_eme, 'number_inpatient': n_inp,
    'diag_1': d1.strip() or '?', 'diag_2': d2.strip() or '?', 'diag_3': d3.strip() or '?',
    'number_diagnoses': n_diag,
    'max_glu_serum': np.nan if glu == 'None' else glu,
    'A1Cresult': np.nan if a1c == 'None' else a1c,
    **meds,
    # change y diabetesMed se deducen de la medicación para que el registro sea coherente
    'change': 'Ch' if any(v in ('Up', 'Down') for v in meds.values()) else 'No',
    'diabetesMed': 'Yes' if any(v != 'No' for v in meds.values()) else 'No',
}
alta = pd.DataFrame([alta])
res = predecir(m, alta).iloc[0]

if res['motivo_exclusion']:
    st.warning(f"Esta alta queda fuera del alcance del modelo: {res['motivo_exclusion']}.")
    st.stop()

p = float(res['probabilidad'])
prioritario = p >= m['umbral']
percentil = int(np.searchsorted(ref['percentiles_probabilidad'], p))
percentil = min(max(percentil - 1, 0), 99)
veces = p / md['datos']['tasa_reingreso_train']

st.write('')
c1, c2 = st.columns([1, 1.3])
with c1:
    clase = 'alto' if prioritario else 'normal'
    texto = 'Seguimiento prioritario' if prioritario else 'Seguimiento estándar'
    st.markdown(
        f'<div class="resultado {clase}"><div>Probabilidad de reingreso a 30 días</div>'
        f'<div class="grande">{pct(p)}</div><div style="font-size:1.15rem;font-weight:600">'
        f'{texto}</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(
        f'- Riesgo **{num(veces, 1)} veces** la tasa promedio de reingreso '
        f'({pct(md["datos"]["tasa_reingreso_train"])}).\n'
        f'- Más alto que el **{percentil} %** de las altas de validación.\n'
        f'- El umbral de prioridad es {pct(m["umbral"])}: por encima de él queda el 15 % '
        'de las altas con mayor riesgo, que es la capacidad de seguimiento del equipo.\n'
        f'- Diagnóstico principal agrupado como **{GRUPO_DIAGNOSTICO[agrupar_icd9(d1.strip() or "Desconocido")]}**.')

st.write('')
st.markdown('##### Qué empuja el riesgo de este paciente')
st.caption('Cambio en la probabilidad si cada grupo de datos se reemplaza por el de un alta '
           'típica. Rojo sube el riesgo; azul lo baja. Se calcula con el propio modelo.')
exp = explicar(m, alta, tipica)
exp['puntos'] = exp['efecto'] * 100
exp['sentido'] = np.where(exp['efecto'] >= 0, 'Sube', 'Baja')
grafico = alt.Chart(exp).mark_bar(cornerRadiusEnd=3).encode(
    x=alt.X('puntos:Q', title='Puntos porcentuales de probabilidad'),
    y=alt.Y('grupo:N', sort=None, title=None, axis=alt.Axis(labelLimit=320)),
    color=alt.Color('sentido:N', scale=alt.Scale(domain=['Sube', 'Baja'], range=[ROJO, AZUL]),
                    legend=None),
    tooltip=[alt.Tooltip('grupo:N', title='Grupo'),
             alt.Tooltip('puntos:Q', title='Puntos', format='+.1f')],
).properties(height=300)
st.altair_chart(grafico, width='stretch')

st.info(AVISO, icon=':material/medical_information:')
