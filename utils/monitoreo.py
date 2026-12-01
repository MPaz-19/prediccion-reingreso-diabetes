"""
Indicadores del plan de monitoreo.

Los umbrales de este archivo son los mismos del documento "Plan de monitoreo y
mantenimiento". Si se cambian aquí, hay que cambiarlos allá.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# Índice de estabilidad poblacional (PSI)
PSI_VIGILAR = 0.10
PSI_DERIVA = 0.25

# Fracción de altas marcadas: el umbral se fijó para marcar el 15 %
MARCADOS_AMARILLO = (0.12, 0.18)
MARCADOS_ROJO = (0.10, 0.20)

# Desempeño, cuando ya se conoce el desenlace (30 días después del alta)
RECALL_AMARILLO, RECALL_ROJO = 0.25, 0.20
PRECISION_AMARILLO, PRECISION_ROJO = 0.18, 0.15
AUCPR_AMARILLO, AUCPR_ROJO = 0.18, 0.15

# Equidad: diferencia de recall entre grupos, en puntos
BRECHA_AMARILLO, BRECHA_ROJO = 0.10, 0.15
MIN_REINGRESOS_GRUPO = 50

NOMBRES = {
    'time_in_hospital': 'Días de estancia', 'num_lab_procedures': 'Pruebas de laboratorio',
    'num_medications': 'Número de medicamentos', 'number_inpatient': 'Hospitalizaciones previas',
    'number_emergency': 'Urgencias previas', 'number_diagnoses': 'Número de diagnósticos',
    'age_ord': 'Edad', 'n_medicamentos_activos': 'Medicamentos para diabetes activos',
    'diag_1': 'Diagnóstico principal', 'admission_type': 'Tipo de ingreso',
    'discharge_to': 'Destino al alta', 'A1Cresult': 'Resultado de HbA1c',
    'race': 'Raza', 'gender': 'Sexo', 'probabilidad': 'Probabilidad predicha',
}


def _psi(ref, act, eps=1e-4):
    ref = np.clip(np.asarray(ref, dtype=float), eps, None)
    act = np.clip(np.asarray(act, dtype=float), eps, None)
    return float(np.sum((act - ref) * np.log(act / ref)))


def psi_numerica(valores, ref):
    tramos = np.digitize(np.asarray(valores, dtype=float), ref['cortes'], right=True)
    act = np.bincount(tramos, minlength=len(ref['proporciones'])) / max(len(valores), 1)
    return _psi(ref['proporciones'], act)


def psi_categorica(valores, ref):
    act = pd.Series(valores).astype(str).value_counts(normalize=True)
    cats = sorted(set(ref) | set(act.index))
    return _psi([ref.get(c, 0) for c in cats], [act.get(c, 0) for c in cats])


def estado_psi(v):
    if v >= PSI_DERIVA:
        return 'Rojo'
    if v >= PSI_VIGILAR:
        return 'Amarillo'
    return 'Verde'


def tabla_deriva(prep, prob, referencia):
    filas = []
    for col, ref in referencia['numericas'].items():
        filas.append((col, psi_numerica(prep[col].values, ref)))
    for col, ref in referencia['categoricas'].items():
        filas.append((col, psi_categorica(prep[col].values, ref)))
    filas.append(('probabilidad', psi_numerica(prob, referencia['probabilidad'])))
    t = pd.DataFrame(filas, columns=['variable', 'psi'])
    t['estado'] = t['psi'].apply(estado_psi)
    t['variable'] = t['variable'].map(NOMBRES)
    return t.sort_values('psi', ascending=False).reset_index(drop=True)


def estado_marcados(f):
    if f < MARCADOS_ROJO[0] or f > MARCADOS_ROJO[1]:
        return 'Rojo'
    if f < MARCADOS_AMARILLO[0] or f > MARCADOS_AMARILLO[1]:
        return 'Amarillo'
    return 'Verde'


def _estado_minimo(v, amarillo, rojo):
    if v < rojo:
        return 'Rojo'
    if v < amarillo:
        return 'Amarillo'
    return 'Verde'


def desempeno(y, prob, umbral):
    pred = prob >= umbral
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    aucpr = float(average_precision_score(y, prob)) if y.sum() else 0.0
    return [
        {'indicador': 'Recall (reingresos detectados)', 'valor': recall,
         'estado': _estado_minimo(recall, RECALL_AMARILLO, RECALL_ROJO)},
        {'indicador': 'Precisión (marcados que reingresan)', 'valor': precision,
         'estado': _estado_minimo(precision, PRECISION_AMARILLO, PRECISION_ROJO)},
        {'indicador': 'AUC-PR', 'valor': aucpr,
         'estado': _estado_minimo(aucpr, AUCPR_AMARILLO, AUCPR_ROJO)},
    ], int(y.sum())


def brechas_equidad(grupos, y, prob, umbral):
    """Recall por grupo y diferencia máxima entre grupos con muestra suficiente."""
    pred = prob >= umbral
    filas = []
    for g in pd.unique(grupos):
        m = grupos == g
        pos = int(y[m].sum())
        if pos < MIN_REINGRESOS_GRUPO:
            continue
        filas.append({'grupo': g, 'altas': int(m.sum()), 'reingresos': pos,
                      'recall': float((pred[m] & (y[m] == 1)).sum() / pos)})
    t = pd.DataFrame(filas)
    if len(t) < 2:
        return t, None, 'Sin datos'
    brecha = float(t['recall'].max() - t['recall'].min())
    estado = 'Rojo' if brecha > BRECHA_ROJO else 'Amarillo' if brecha > BRECHA_AMARILLO else 'Verde'
    return t, brecha, estado
