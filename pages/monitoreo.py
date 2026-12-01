import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from utils import monitoreo as mon
from utils.interfaz import (AZUL, RAZA, ROJO, SEXO, encabezado, miles, modelo, num, pct,
                            referencia, tarjeta)
from utils.modelo import RAIZ, predecir, preparadas

encabezado('Monitoreo del modelo',
           'Revisión de un lote de altas frente a los datos de entrenamiento')

m, ref = modelo(), referencia()
COLOR = {'Verde': '#2E7D32', 'Amarillo': '#E0A100', 'Rojo': ROJO, 'Sin datos': '#888888'}
ICONO = {'Verde': 'Estable', 'Amarillo': 'Vigilar', 'Rojo': 'Actuar', 'Sin datos': '—'}


@st.cache_data
def lote_prueba():
    return pd.read_csv(os.path.join(RAIZ, 'datos', 'lote_prueba.csv'))


opciones = {
    'prueba': 'Lote de prueba completo (14.781 altas, sin deriva)',
    'deriva': 'Lote con deriva simulada (solo mayores de 70 que ingresan por urgencias)',
    'subir': 'Subir un CSV propio',
}
eleccion = st.radio('Lote a revisar', list(opciones), format_func=opciones.get)

if eleccion == 'subir':
    archivo = st.file_uploader('CSV en el formato del conjunto de UCI', type='csv')
    if archivo is None:
        st.stop()
    lote = pd.read_csv(archivo)
elif eleccion == 'deriva':
    base = lote_prueba()
    lote = base[base['age'].isin(['[70-80)', '[80-90)', '[90-100)'])
                & (base['admission_source_id'] == 7)].reset_index(drop=True)
else:
    lote = lote_prueba()

try:
    res = predecir(m, lote)
except ValueError as e:
    st.error(str(e))
    st.stop()

validas = (res['motivo_exclusion'] == '').values
prob = res.loc[validas, 'probabilidad'].values
prep = preparadas(m, lote)
fraccion = float((prob >= m['umbral']).mean())
deriva = mon.tabla_deriva(prep, prob, ref)
estado_marcados = mon.estado_marcados(fraccion)

st.write('')
c1, c2, c3, c4 = st.columns(4)
with c1:
    tarjeta(miles(validas.sum()), 'altas evaluables en el lote')
with c2:
    tarjeta(pct(fraccion), f'marcadas para seguimiento (meta 15 %) · {ICONO[estado_marcados]}',
            roja=estado_marcados != 'Verde')
with c3:
    tarjeta(pct(prob.mean()), f'probabilidad media (entrenamiento {pct(ref["tasa_reingreso"])})')
with c4:
    n_rojo = int((deriva['estado'] == 'Rojo').sum())
    n_amar = int((deriva['estado'] == 'Amarillo').sum())
    tarjeta(f'{n_rojo} · {n_amar}', 'variables con deriva fuerte · a vigilar',
            roja=n_rojo > 0)

st.write('')
st.markdown('##### 1. Deriva de los datos (PSI frente al entrenamiento)')
st.caption(f'PSI menor a {num(mon.PSI_VIGILAR, 2)}: estable. Entre {num(mon.PSI_VIGILAR, 2)} y '
           f'{num(mon.PSI_DERIVA, 2)}: vigilar. Mayor a {num(mon.PSI_DERIVA, 2)}: la población '
           'cambió y hay que revisar el modelo.')
graf = alt.Chart(deriva).mark_bar(cornerRadiusEnd=3).encode(
    x=alt.X('psi:Q', title='PSI'),
    y=alt.Y('variable:N', sort='-x', title=None, axis=alt.Axis(labelLimit=320)),
    color=alt.Color('estado:N', scale=alt.Scale(domain=['Verde', 'Amarillo', 'Rojo'],
                                                range=[COLOR['Verde'], COLOR['Amarillo'],
                                                       COLOR['Rojo']]),
                    legend=alt.Legend(orient='top', title=None)),
    tooltip=['variable', alt.Tooltip('psi:Q', format='.3f'), 'estado'])
reglas = alt.Chart(pd.DataFrame({'x': [mon.PSI_VIGILAR, mon.PSI_DERIVA]})).mark_rule(
    strokeDash=[4, 4], color='#555').encode(x='x:Q')
st.altair_chart(graf + reglas, width='stretch')

st.markdown('##### 2. Desempeño (solo si el lote trae el desenlace)')
if 'readmitted' not in lote.columns:
    st.info('El lote no trae la columna readmitted. El desempeño se mide cuando han pasado '
            '30 días desde el alta y se sabe quién reingresó.')
else:
    y = (lote.loc[validas, 'readmitted'] == '<30').astype(int).values
    filas, positivos = mon.desempeno(y, prob, m['umbral'])
    referencias = [ref['recall_referencia'], ref['precision_referencia'],
                   ref['auc_pr_referencia']]
    cols = st.columns(3)
    for col, f, r in zip(cols, filas, referencias):
        with col:
            tarjeta(num(f['valor']), f"{f['indicador']} · referencia {num(r)} · "
                    f"{ICONO[f['estado']]}", roja=f['estado'] != 'Verde')
    if positivos < 300:
        st.warning(f'El lote tiene solo {positivos} reingresos. Con menos de 300 el recall '
                   'puede variar varios puntos por azar: conviene acumular más altas antes de '
                   'tomar una decisión.')

    st.markdown('##### 3. Equidad')
    for attr, nombre, etiquetas in [('gender', 'Sexo', SEXO), ('race', 'Raza', RAZA)]:
        grupos = lote.loc[validas, attr].astype(str).map(lambda g: etiquetas.get(g, g)).values
        tabla, brecha, estado = mon.brechas_equidad(grupos, y, prob, m['umbral'])
        if brecha is None:
            st.caption(f'{nombre}: no hay dos grupos con al menos '
                       f'{mon.MIN_REINGRESOS_GRUPO} reingresos.')
            continue
        st.markdown(f'**{nombre}** · diferencia máxima de recall {num(brecha * 100, 1)} puntos · '
                    f'{ICONO[estado]}')
        st.dataframe(tabla, hide_index=True, column_config={
            'grupo': 'Grupo', 'altas': 'Altas', 'reingresos': 'Reingresos',
            'recall': st.column_config.NumberColumn('Recall', format='%.3f')})

st.markdown('##### Distribución de la probabilidad predicha')
hist = pd.DataFrame({'probabilidad': np.clip(prob, 0, 0.6)})
h = alt.Chart(hist).mark_bar(color=AZUL, opacity=0.85).encode(
    x=alt.X('probabilidad:Q', bin=alt.Bin(step=0.02), title='Probabilidad de reingreso'),
    y=alt.Y('count():Q', title='Altas'))
u = alt.Chart(pd.DataFrame({'x': [m['umbral']]})).mark_rule(color=ROJO, strokeWidth=2).encode(
    x='x:Q')
st.altair_chart(h + u, width='stretch')
st.caption('Línea roja: umbral de prioridad. Si la masa de la distribución se corre a la '
           'derecha, el modelo marcará más altas de las que el equipo puede atender.')
