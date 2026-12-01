"""Carga del modelo y predicción."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from utils.preprocesamiento import a_matriz, preparar, revisar_entrada

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_MODELO = os.path.join(RAIZ, 'modelo', 'modelo_reingreso.joblib')
RUTA_METADATOS = os.path.join(RAIZ, 'modelo', 'metadatos.json')
RUTA_REFERENCIA = os.path.join(RAIZ, 'modelo', 'referencia_monitoreo.json')


def cargar_modelo():
    return joblib.load(RUTA_MODELO)


def cargar_json(ruta):
    with open(ruta, encoding='utf-8') as f:
        return json.load(f)


def probabilidades(modelo, X):
    """Promedio de las probabilidades de las cinco redes del ensamble."""
    return np.mean([red.predict_proba(X)[:, 1] for red in modelo['redes']], axis=0)


def predecir(modelo, altas):
    """Predice un DataFrame de altas en el formato original de UCI.

    Devuelve un DataFrame con la probabilidad, la prioridad y el motivo de
    exclusión de las altas que quedan fuera del alcance del modelo.
    """
    faltantes, motivo = revisar_entrada(altas)
    if faltantes:
        raise ValueError('Faltan columnas: ' + ', '.join(faltantes))
    salida = pd.DataFrame(index=altas.index)
    salida['probabilidad'] = np.nan
    salida['prioridad'] = 'No aplica'
    salida['motivo_exclusion'] = motivo
    validas = motivo == ''
    if validas.any():
        prep = preparar(altas[validas], modelo['especialidades'])
        X = a_matriz(prep, modelo['ohe'], modelo['escalador'])
        p = probabilidades(modelo, X)
        salida.loc[validas, 'probabilidad'] = p
        salida.loc[validas, 'prioridad'] = np.where(p >= modelo['umbral'],
                                                    'Seguimiento prioritario', 'Seguimiento estándar')
    return salida


def preparadas(modelo, altas):
    """Altas válidas ya transformadas (antes de codificar), para el monitoreo."""
    _, motivo = revisar_entrada(altas)
    return preparar(altas[motivo == ''], modelo['especialidades'])


GRUPOS_EXPLICACION = {
    'Hospitalizaciones y visitas previas': ['number_outpatient', 'number_emergency',
                                            'number_inpatient'],
    'Destino al alta': ['discharge_disposition_id'],
    'Tipo y fuente de ingreso': ['admission_type_id', 'admission_source_id'],
    'Diagnósticos': ['diag_1', 'diag_2', 'diag_3', 'number_diagnoses'],
    'Edad': ['age'],
    'Estancia e intensidad de atención': ['time_in_hospital', 'num_lab_procedures',
                                          'num_procedures', 'num_medications',
                                          'medical_specialty'],
    'Medicación para la diabetes': ['metformin', 'repaglinide', 'nateglinide', 'glimepiride',
                                    'glipizide', 'glyburide', 'pioglitazone', 'rosiglitazone',
                                    'insulin', 'glyburide-metformin', 'change', 'diabetesMed'],
    'Pruebas de laboratorio': ['A1Cresult', 'max_glu_serum'],
    'Raza y sexo': ['race', 'gender'],
}


def explicar(modelo, alta, tipica):
    """Cuánto cambia la probabilidad si un grupo de datos del paciente se
    reemplaza por el valor típico del entrenamiento.

    Un valor positivo indica que ese grupo sube el riesgo frente a un paciente
    típico; uno negativo, que lo baja. Es una explicación local por oclusión:
    se calcula con el propio modelo, no con reglas aparte.
    """
    base = float(predecir(modelo, alta)['probabilidad'].iloc[0])
    filas = []
    for grupo, cols in GRUPOS_EXPLICACION.items():
        variante = alta.copy()
        for c in cols:
            variante[c] = tipica[c]
        p = float(predecir(modelo, variante)['probabilidad'].iloc[0])
        filas.append({'grupo': grupo, 'efecto': base - p})
    return pd.DataFrame(filas).sort_values('efecto', ascending=False).reset_index(drop=True)
