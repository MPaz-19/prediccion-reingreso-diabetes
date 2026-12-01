import altair as alt
import pandas as pd
import streamlit as st

from utils.interfaz import (AZUL, GRIS, RAZA, ROJO, SEXO, encabezado, metadatos, miles, num,
                            pct, tarjeta)

encabezado('Desempeño del modelo',
           'Conjunto de prueba: 14.781 altas de pacientes que el modelo nunca vio')

md = metadatos()
t = md['prueba']
ic = md['ic95_auc_pr_prueba']

c1, c2, c3, c4 = st.columns(4)
with c1:
    tarjeta(num(t['auc_pr']), f'AUC-PR · IC 95 % [{num(ic[0])}; {num(ic[1])}] · '
            f'azar {num(md["linea_base_auc_pr"])}')
with c2:
    tarjeta(num(t['auc_roc']), 'AUC-ROC · azar 0,500')
with c3:
    tarjeta(pct(t['recall']), f'recall: {miles(t["tp"])} de {miles(t["tp"] + t["fn"])} '
            'reingresos detectados', roja=True)
with c4:
    tarjeta(pct(t['precision']), f'precisión: de {miles(t["tp"] + t["fp"])} marcados')

st.write('')
st.markdown('##### Cómo se eligió este modelo')
comparacion = pd.DataFrame([
    ['Red MLP, variante V2 (ensamble de 5)', 0.2026, 'Modelo desplegado'],
    ['Red MLP, variante V2 (una semilla)', 0.2007, 'Ganador de la Fase 4'],
    ['Bosque aleatorio', 0.1961, 'Empate práctico con la red'],
    ['Red MLP, variante V1', 0.1932, 'Sin variables derivadas'],
    ['Regresión logística', 0.1874, 'Modelo lineal de referencia'],
    ['Árbol de decisión', 0.1793, 'El más interpretable'],
    ['Red MLP, variante V3', 0.1693, 'SMOTE empeoró el resultado'],
    ['Línea base (siempre "no reingresa")', 0.1118, 'Equivale al azar'],
], columns=['Modelo', 'AUC-PR en prueba', 'Comentario'])
st.dataframe(comparacion, hide_index=True,
             column_config={'AUC-PR en prueba': st.column_config.NumberColumn(format='%.4f')})
st.caption('En la Fase 5, con diez semillas sobre validación, la red V2, el bosque, la logística '
           'y la red V1 quedaron separados por unas dos milésimas. Se eligió el ensamble porque '
           'elimina la dependencia de la semilla sin costo apreciable.')

c1, c2 = st.columns(2)
with c1:
    st.markdown('##### Curva de capacidad')
    cap = pd.DataFrame(md['curva_capacidad'])
    cap['% de altas seguidas'] = cap['fraccion'] * 100
    cap['% de reingresos cubiertos'] = cap['recall'] * 100
    azar = pd.DataFrame({'% de altas seguidas': [0, 50], '% de reingresos cubiertos': [0, 50]})
    linea = alt.Chart(cap).mark_line(point=True, color=AZUL, strokeWidth=3).encode(
        x=alt.X('% de altas seguidas:Q', scale=alt.Scale(domain=[0, 50])),
        y=alt.Y('% de reingresos cubiertos:Q', scale=alt.Scale(domain=[0, 75])),
        tooltip=['% de altas seguidas', '% de reingresos cubiertos'])
    base = alt.Chart(azar).mark_line(strokeDash=[5, 4], color=GRIS).encode(
        x='% de altas seguidas:Q', y='% de reingresos cubiertos:Q')
    punto = alt.Chart(cap[cap['fraccion'] == 0.15]).mark_point(
        size=180, color=ROJO, filled=True).encode(
        x='% de altas seguidas:Q', y='% de reingresos cubiertos:Q')
    st.altair_chart(base + linea + punto, width='stretch')
    st.caption('Punto rojo: operación actual (15 % de las altas, 29 % de los reingresos). '
               'Línea punteada: seguir pacientes al azar. Si el equipo crece al 30 %, '
               'se cubre la mitad de los reingresos.')
with c2:
    st.markdown('##### Calibración por deciles')
    cal = pd.DataFrame(md['calibracion'])
    cal = cal.melt(id_vars='decil', value_vars=['predicho', 'observado'],
                   var_name='serie', value_name='tasa')
    cal['tasa'] = cal['tasa'] * 100
    graf = alt.Chart(cal).mark_bar().encode(
        x=alt.X('decil:O', title='Decil de riesgo predicho'),
        xOffset='serie:N',
        y=alt.Y('tasa:Q', title='Tasa de reingreso (%)'),
        color=alt.Color('serie:N', scale=alt.Scale(domain=['predicho', 'observado'],
                                                   range=[AZUL, ROJO]),
                        legend=alt.Legend(orient='top', title=None)),
        tooltip=['decil', 'serie', alt.Tooltip('tasa:Q', format='.1f')])
    st.altair_chart(graf, width='stretch')
    st.caption('La probabilidad que entrega el modelo se puede leer como riesgo real: en cada '
               'decil la tasa observada queda a menos de tres puntos de la predicha.')

st.markdown('##### Revisión de equidad (umbral de operación)')
eq = pd.DataFrame(md['equidad'])
eq['grupo'] = eq['grupo'].map(lambda g: {**RAZA, **SEXO}.get(g, g))
eq['atributo'] = eq['atributo'].map({'race': 'Raza', 'gender': 'Sexo'})
st.dataframe(eq, hide_index=True, column_config={
    'atributo': 'Atributo', 'grupo': 'Grupo', 'n': 'Altas', 'reingresos': 'Reingresos',
    'recall': st.column_config.NumberColumn('Recall', format='%.3f'),
    'precision': st.column_config.NumberColumn('Precisión', format='%.3f'),
    'marcados': st.column_config.NumberColumn('Fracción marcada', format='%.3f')})
st.caption('Los grupos con muchos casos tienen recall parecido (alrededor de 0,29 a 0,30). '
           'Los grupos pequeños tienen pocos reingresos y su recall es poco confiable; '
           'por eso el plan de monitoreo los vigila por separado.')
