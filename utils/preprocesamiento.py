"""
Transformación de un alta hospitalaria al formato que espera el modelo.

Este módulo repite, paso por paso, la preparación de datos de la Fase 3.
Se usa en dos lugares:
  - scripts/entrenar_modelo.py, para construir los conjuntos de entrenamiento
  - la aplicación, para transformar cada alta nueva antes de predecir

Usar el mismo código en los dos lados evita el error más común al desplegar
un modelo: que los datos de producción se preparen de forma distinta a como
se prepararon los de entrenamiento.
"""
import numpy as np
import pandas as pd

# Medicamentos que sobreviven al filtro de varianza de la Fase 3 (I8)
MEDICAMENTOS = ['metformin', 'repaglinide', 'nateglinide', 'glimepiride', 'glipizide',
                'glyburide', 'pioglitazone', 'rosiglitazone', 'insulin',
                'glyburide-metformin']

# Destinos de alta en los que el reingreso no es posible: fallecido u hospicio (I1)
NO_READMITIBLES = [11, 13, 14, 19, 20, 21]

ORDEN_EDAD = {f'[{10*i}-{10*(i+1)})': i for i in range(10)}

MAPA_ADM = {1: 'Urgencia', 2: 'Urgencia', 7: 'Urgencia', 3: 'Electiva',
            4: 'Recien_nacido', 5: 'Desconocido', 6: 'Desconocido', 8: 'Desconocido'}

# Columnas en el orden en que las recibe el codificador y el escalador
CAT_COLS = ['race', 'gender', 'medical_specialty', 'diag_1', 'diag_2', 'diag_3',
            'max_glu_serum', 'A1Cresult'] + MEDICAMENTOS + \
           ['change', 'diabetesMed', 'admission_type', 'discharge_to', 'admission_source']

NUM_COLS = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
            'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses',
            'flag_inconsistencia', 'age_ord', 'visitas_previas_total',
            'tuvo_hospitalizacion_previa', 'tuvo_urgencia_previa', 'prueba_a1c_realizada',
            'prueba_glucosa_realizada', 'n_medicamentos_activos', 'n_cambios_medicacion',
            'procedimientos_por_dia', 'medicamentos_por_dia']

# Columnas del formato original de UCI que la aplicación necesita
COLUMNAS_ENTRADA = ['race', 'gender', 'age', 'admission_type_id', 'discharge_disposition_id',
                    'admission_source_id', 'time_in_hospital', 'medical_specialty',
                    'num_lab_procedures', 'num_procedures', 'num_medications',
                    'number_outpatient', 'number_emergency', 'number_inpatient',
                    'diag_1', 'diag_2', 'diag_3', 'number_diagnoses', 'max_glu_serum',
                    'A1Cresult'] + MEDICAMENTOS + ['change', 'diabetesMed']


def agrupar_icd9(codigo):
    """Agrupa un código ICD-9 en las nueve categorías de Strack et al. (2014)."""
    if codigo == 'Desconocido':
        return 'Desconocido'
    s = str(codigo).strip()
    if s.startswith('V') or s.startswith('E'):
        return 'Otros'
    try:
        v = float(s)
    except ValueError:
        return 'Otros'
    e = int(v)
    if 250 <= v < 251:
        return 'Diabetes'
    if (390 <= e <= 459) or e == 785:
        return 'Circulatorio'
    if (460 <= e <= 519) or e == 786:
        return 'Respiratorio'
    if (520 <= e <= 579) or e == 787:
        return 'Digestivo'
    if 800 <= e <= 999:
        return 'Lesiones'
    if 710 <= e <= 739:
        return 'Musculoesqueletico'
    if (580 <= e <= 629) or e == 788:
        return 'Genitourinario'
    if 140 <= e <= 239:
        return 'Neoplasias'
    return 'Otros'


def mapa_alta(x):
    if x in [1, 6, 8]:
        return 'Casa'
    if x == 7:
        return 'Alta_voluntaria'
    if x in [9, 12]:
        return 'Sigue_hospitalizado'
    if x in [18, 25, 26]:
        return 'Desconocido'
    return 'Transferido'


def mapa_fuente(x):
    if x in [1, 2, 3]:
        return 'Remision'
    if x == 7:
        return 'Urgencias'
    if x in [4, 5, 6, 10, 18, 19, 22, 25, 26]:
        return 'Traslado'
    if x in [11, 12, 13, 14, 23, 24]:
        return 'Parto'
    if x in [9, 15, 17, 20, 21]:
        return 'Desconocido'
    return 'Otro'


def revisar_entrada(df):
    """Devuelve (faltantes, motivo_exclusion).

    faltantes: columnas obligatorias ausentes en el archivo.
    motivo_exclusion: Serie con el motivo por el que cada alta queda fuera del
    alcance del modelo, o cadena vacía si se puede predecir. Son los mismos
    criterios de inclusión de la Fase 3 (I1, I7, I15).
    """
    faltantes = [c for c in COLUMNAS_ENTRADA if c not in df.columns]
    if faltantes:
        return faltantes, None
    motivo = pd.Series('', index=df.index)
    motivo[df['discharge_disposition_id'].isin(NO_READMITIBLES)] = \
        'Alta a fallecimiento u hospicio: no puede reingresar'
    motivo[df['gender'].isin(['Unknown/Invalid'])] = 'Sexo no registrado'
    motivo[df['diag_1'].astype(str).isin(['?', 'Desconocido', '', 'nan'])] = \
        'Sin diagnóstico principal'
    motivo[~df['age'].isin(list(ORDEN_EDAD))] = 'Edad fuera del formato [a-b)'
    return [], motivo


def preparar(df, especialidades=None):
    """Aplica la limpieza y la construcción de atributos de la Fase 3.

    df: altas en el formato original del conjunto de UCI.
    especialidades: lista de especialidades que se conservan; el resto pasa a
    'Otra'. En entrenamiento se calcula solo sobre el conjunto de entrenamiento
    y se guarda junto al modelo; en producción se lee del modelo.
    """
    d = df.copy()

    # Faltantes explícitos: el '?' pasa a ser una categoría propia (I5/I7)
    for col in ['race', 'medical_specialty', 'diag_1', 'diag_2', 'diag_3']:
        d[col] = d[col].astype(object).where(d[col].notna(), '?')
        d[col] = d[col].astype(str).replace('?', 'Desconocido')

    # 'None' en las pruebas de laboratorio significa "no medido". Al leer el CSV
    # pandas lo convierte en NaN, y así lo vio el modelo durante el entrenamiento
    # (categorías A1Cresult_nan y max_glu_serum_nan). Se normaliza a NaN.
    for col in ['max_glu_serum', 'A1Cresult']:
        d[col] = d[col].replace({'None': np.nan, 'No medido': np.nan})

    # Errores lógicos entre medicación, change y diabetesMed: se marcan (I17)
    algun_med = (d[MEDICAMENTOS] != 'No').any(axis=1)
    algun_cambio = d[MEDICAMENTOS].isin(['Up', 'Down']).any(axis=1)
    r1 = (d['diabetesMed'] == 'No') & algun_med
    r3 = (d['change'] == 'Ch') & ~algun_cambio
    r4 = (d['change'] == 'No') & algun_cambio
    d['flag_inconsistencia'] = (r1 | r3 | r4).astype(int)

    # Diagnósticos ICD-9 agrupados en nueve categorías clínicas (I11)
    for col in ['diag_1', 'diag_2', 'diag_3']:
        d[col] = d[col].apply(agrupar_icd9)

    # Códigos administrativos con significado (I10/I16)
    d['admission_type'] = d['admission_type_id'].map(MAPA_ADM).fillna('Desconocido')
    d['discharge_to'] = d['discharge_disposition_id'].apply(mapa_alta)
    d['admission_source'] = d['admission_source_id'].apply(mapa_fuente)

    # Edad ordinal (I12)
    d['age_ord'] = d['age'].map(ORDEN_EDAD)

    # Variables derivadas de la Fase 3
    d['visitas_previas_total'] = (d['number_outpatient'] + d['number_emergency']
                                  + d['number_inpatient'])
    d['tuvo_hospitalizacion_previa'] = (d['number_inpatient'] > 0).astype(int)
    d['tuvo_urgencia_previa'] = (d['number_emergency'] > 0).astype(int)
    # En la versión 1.0.0 del conjunto preparado estas dos variables quedaron
    # constantes en 1, porque la comparación se hizo contra el texto 'None'
    # cuando la columna ya contenía NaN. El modelo se entrenó así, de modo que
    # aquí se replica tal cual. La información real de si la prueba se hizo
    # llega al modelo por las columnas A1Cresult_nan y max_glu_serum_nan.
    # La corrección está registrada en el plan de mantenimiento (versión 1.1).
    d['prueba_a1c_realizada'] = 1
    d['prueba_glucosa_realizada'] = 1
    d['n_medicamentos_activos'] = (d[MEDICAMENTOS] != 'No').sum(axis=1)
    d['n_cambios_medicacion'] = d[MEDICAMENTOS].isin(['Up', 'Down']).sum(axis=1)
    d['procedimientos_por_dia'] = (d['num_procedures'] / d['time_in_hospital']).round(3)
    d['medicamentos_por_dia'] = (d['num_medications'] / d['time_in_hospital']).round(3)

    # Especialidades poco frecuentes agrupadas en 'Otra' (I5)
    if especialidades is not None:
        d['medical_specialty'] = d['medical_specialty'].where(
            d['medical_specialty'].isin(especialidades), 'Otra')

    # Las categóricas se entregan como objeto para que el codificador las compare
    # igual que en el entrenamiento, aunque una columna llegue toda vacía
    # (por ejemplo, un lote pequeño en el que a nadie se le midió la glucosa)
    for col in CAT_COLS:
        d[col] = d[col].astype(object).where(d[col].notna(), np.nan)

    return d[CAT_COLS + NUM_COLS]


def a_matriz(d, ohe, escalador):
    """Codifica las categóricas y escala las numéricas con los objetos ajustados."""
    cat = ohe.transform(d[CAT_COLS])
    num = escalador.transform(d[NUM_COLS])
    return np.hstack([cat, num])
