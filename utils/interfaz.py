"""Estilo, recursos en caché y textos compartidos por las páginas."""
import streamlit as st

from utils.modelo import (RUTA_METADATOS, RUTA_REFERENCIA, cargar_json,
                          cargar_modelo)

AZUL = '#0B3C7A'
AZUL_OSCURO = '#082C58'
ROJO = '#C8102E'
GRIS = '#4A5A6A'
NIEBLA = '#E7EDF5'

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3 {{ color: {AZUL_OSCURO}; }}
.encabezado {{
    border-left: 6px solid {ROJO}; padding: 0.2rem 0 0.2rem 1rem; margin-bottom: 1.2rem;
}}
.encabezado .titulo {{ font-size: 1.9rem; font-weight: 700; color: {AZUL_OSCURO}; line-height: 1.2; }}
.encabezado .sub {{ color: {GRIS}; font-size: 1rem; margin-top: 0.25rem; }}
.tarjeta {{
    background: #F4F6FA; border-radius: 10px; padding: 0.9rem 1.1rem; height: 100%;
    border-top: 4px solid {AZUL};
}}
.tarjeta.roja {{ border-top-color: {ROJO}; }}
.tarjeta .valor {{ font-size: 1.8rem; font-weight: 700; color: {AZUL_OSCURO}; }}
.tarjeta .etiqueta {{ color: {GRIS}; font-size: 0.88rem; }}
.resultado {{ border-radius: 12px; padding: 1.2rem 1.4rem; color: white; }}
.resultado.alto {{ background: {ROJO}; }}
.resultado.normal {{ background: {AZUL}; }}
.resultado .grande {{ font-size: 2.6rem; font-weight: 800; line-height: 1.1; }}
.nota {{ color: {GRIS}; font-size: 0.9rem; }}
</style>
"""


def estilo():
    st.markdown(CSS, unsafe_allow_html=True)


def encabezado(titulo, subtitulo=''):
    estilo()
    st.markdown(f'<div class="encabezado"><div class="titulo">{titulo}</div>'
                f'<div class="sub">{subtitulo}</div></div>', unsafe_allow_html=True)


def tarjeta(valor, etiqueta, roja=False):
    clase = 'tarjeta roja' if roja else 'tarjeta'
    st.markdown(f'<div class="{clase}"><div class="valor">{valor}</div>'
                f'<div class="etiqueta">{etiqueta}</div></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner='Cargando el modelo...')
def modelo():
    return cargar_modelo()


@st.cache_data
def metadatos():
    return cargar_json(RUTA_METADATOS)


@st.cache_data
def referencia():
    return cargar_json(RUTA_REFERENCIA)


def pct(x, dec=1):
    return f'{x * 100:.{dec}f} %'.replace('.', ',')


def miles(n):
    return f'{int(n):,}'.replace(',', '.')


def num(x, dec=3):
    return f'{x:.{dec}f}'.replace('.', ',')


AVISO = ('Herramienta de apoyo para priorizar el seguimiento después del alta. '
         'No reemplaza el criterio clínico ni debe usarse para negar atención.')

# Etiquetas en español para los códigos administrativos del conjunto de UCI
TIPO_INGRESO = {1: 'Urgencia', 2: 'Urgente', 3: 'Electivo (programado)',
                7: 'Centro de trauma', 4: 'Recién nacido', 5: 'No disponible'}

FUENTE_INGRESO = {7: 'Sala de urgencias', 1: 'Remisión médica', 2: 'Remisión de clínica',
                  3: 'Remisión de aseguradora', 4: 'Traslado desde otro hospital',
                  5: 'Traslado desde centro de enfermería',
                  6: 'Traslado desde otro centro de salud', 8: 'Autoridad judicial',
                  9: 'No disponible'}

DESTINO_ALTA = {1: 'Casa', 6: 'Casa con atención domiciliaria',
                3: 'Centro de enfermería especializada', 2: 'Otro hospital de corta estancia',
                22: 'Centro de rehabilitación', 5: 'Otra institución de hospitalización',
                4: 'Centro de cuidado intermedio', 23: 'Hospital de larga estancia',
                28: 'Hospital psiquiátrico', 7: 'Alta voluntaria', 18: 'No disponible',
                11: 'Fallecido', 13: 'Hospicio en casa', 14: 'Hospicio en institución'}

ESPECIALIDADES = {'?': 'No registrada', 'InternalMedicine': 'Medicina interna',
                  'Family/GeneralPractice': 'Medicina familiar o general',
                  'Emergency/Trauma': 'Urgencias y trauma', 'Cardiology': 'Cardiología',
                  'Surgery-General': 'Cirugía general', 'Nephrology': 'Nefrología',
                  'Orthopedics': 'Ortopedia', 'Orthopedics-Reconstructive': 'Ortopedia reconstructiva',
                  'Radiologist': 'Radiología', 'Pulmonology': 'Neumología',
                  'Otra especialidad': 'Otra especialidad'}

RAZA = {'Caucasian': 'Caucásica', 'AfricanAmerican': 'Afroamericana', 'Hispanic': 'Hispana',
        'Asian': 'Asiática', 'Other': 'Otra', '?': 'No registrada'}

SEXO = {'Female': 'Femenino', 'Male': 'Masculino'}

DOSIS = {'No': 'No la recibe', 'Steady': 'Dosis estable', 'Up': 'Se aumentó', 'Down': 'Se redujo'}

A1C = {'None': 'No medida', 'Norm': 'Normal', '>7': 'Mayor a 7 %', '>8': 'Mayor a 8 %'}
GLUCOSA = {'None': 'No medida', 'Norm': 'Normal', '>200': 'Mayor a 200 mg/dL',
           '>300': 'Mayor a 300 mg/dL'}

NOMBRE_MEDICAMENTO = {'metformin': 'Metformina', 'repaglinide': 'Repaglinida',
                      'nateglinide': 'Nateglinida', 'glimepiride': 'Glimepirida',
                      'glipizide': 'Glipizida', 'glyburide': 'Gliburida',
                      'pioglitazone': 'Pioglitazona', 'rosiglitazone': 'Rosiglitazona',
                      'insulin': 'Insulina', 'glyburide-metformin': 'Gliburida con metformina'}

GRUPO_DIAGNOSTICO = {'Circulatorio': 'Sistema circulatorio', 'Respiratorio': 'Sistema respiratorio',
                     'Digestivo': 'Sistema digestivo', 'Diabetes': 'Diabetes',
                     'Lesiones': 'Lesiones y envenenamientos',
                     'Musculoesqueletico': 'Sistema musculoesquelético',
                     'Genitourinario': 'Sistema genitourinario', 'Neoplasias': 'Neoplasias',
                     'Otros': 'Otros', 'Desconocido': 'Sin registro'}
