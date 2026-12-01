import streamlit as st

st.set_page_config(
    page_title='Reingreso hospitalario en diabetes',
    page_icon=':material/local_hospital:',
    layout='wide',
    initial_sidebar_state='expanded',
)

paginas = [
    st.Page('pages/inicio.py', title='Inicio', icon=':material/home:', default=True),
    st.Page('pages/prediccion.py', title='Predicción individual', icon=':material/person:'),
    st.Page('pages/lote.py', title='Predicción por lote', icon=':material/table_view:'),
    st.Page('pages/desempeno.py', title='Desempeño del modelo', icon=':material/insights:'),
    st.Page('pages/monitoreo.py', title='Monitoreo', icon=':material/monitor_heart:'),
    st.Page('pages/acerca.py', title='Acerca del proyecto', icon=':material/info:'),
]

with st.sidebar:
    st.markdown('**Predicción de reingreso a 30 días**')
    st.caption('Pacientes diabéticos · Proyecto de Inteliencia de Datos · '
               'Universidad del Cauca')

st.navigation(paginas).run()
