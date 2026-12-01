"""
Entrena el modelo final y genera los archivos que usa la aplicación.

Reproduce la cadena completa del proyecto a partir del archivo original de UCI:
  Fase 3  limpieza, atributos derivados, partición 70/15/15 por paciente,
          codificación y escalamiento ajustados solo con entrenamiento
  Fase 4  red neuronal MLP sobre la variante V2 con los hiperparámetros elegidos
  Fase 5  ensamble de cinco semillas y umbral fijado en validación al 15 %

Uso:
    python scripts/entrenar_modelo.py --datos diabetic_data.csv
    python scripts/entrenar_modelo.py --datos diabetic_data.csv --verificar v2_enriquecida.npz

Con --verificar se compara la matriz construida aquí contra la que entregó la
Fase 3; si no son idénticas el script se detiene antes de entrenar.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, RobustScaler

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from utils.preprocesamiento import (CAT_COLS, COLUMNAS_ENTRADA, NUM_COLS,  # noqa: E402
                                    a_matriz, preparar, revisar_entrada)

SEED = 42
CAPACIDAD = 0.15          # fracción de altas que el equipo puede seguir (CE2)
TOP_ESPECIALIDADES = 11   # las más frecuentes en entrenamiento; el resto va a 'Otra'
SEMILLAS_ENSAMBLE = range(5)
HIPERPARAMETROS = dict(hidden_layer_sizes=(64,), activation='relu', alpha=1e-5,
                       learning_rate_init=0.001, batch_size=512)
VERSION_MODELO = '1.0.0'

VARIABLES_MONITOREO = ['time_in_hospital', 'num_lab_procedures', 'num_medications',
                       'number_inpatient', 'number_emergency', 'number_diagnoses', 'age_ord',
                       'n_medicamentos_activos']
CATEGORICAS_MONITOREO = ['diag_1', 'admission_type', 'discharge_to', 'A1Cresult',
                         'race', 'gender']


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(1 << 16), b''):
            h.update(trozo)
    return h.hexdigest()


def metricas(y, p, u):
    pred = (p >= u).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'auc_pr': round(float(average_precision_score(y, p)), 4),
            'auc_roc': round(float(roc_auc_score(y, p)), 4),
            'recall': round(tp / (tp + fn), 4),
            'precision': round(tp / (tp + fp), 4) if tp + fp else 0.0,
            'marcados': round((tp + fp) / len(y), 4),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)}


def bootstrap_ic(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        vals.append(average_precision_score(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def referencia_numerica(serie):
    """Cortes por deciles del entrenamiento y proporción en cada tramo (para el PSI)."""
    cortes = np.unique(np.quantile(serie, np.linspace(0, 1, 11)[1:-1]))
    tramos = np.digitize(serie, cortes, right=True)
    prop = np.bincount(tramos, minlength=len(cortes) + 1) / len(serie)
    return {'cortes': [float(c) for c in cortes], 'proporciones': [float(x) for x in prop]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datos', required=True, help='diabetic_data.csv de UCI')
    ap.add_argument('--verificar', help='v2_enriquecida.npz de la Fase 3 (opcional)')
    ap.add_argument('--salida', default=os.path.join(RAIZ, 'modelo'))
    args = ap.parse_args()
    t0 = time.time()

    # ---------------------------------------------------------------- Fase 3
    crudo = pd.read_csv(args.datos)
    print(f'Archivo original: {crudo.shape[0]:,} filas x {crudo.shape[1]} columnas')
    _, motivo = revisar_entrada(crudo)
    df = crudo[motivo == ''].reset_index(drop=True)
    print(f'Tras los criterios de inclusión: {len(df):,} altas')

    y = (df['readmitted'] == '<30').astype(int).values
    grupos = df['patient_nbr'].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    idx_resto, idx_test = next(gss1.split(df, y, groups=grupos))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    sub_tr, sub_val = next(gss2.split(df.iloc[idx_resto], y[idx_resto],
                                      groups=grupos[idx_resto]))
    idx_train, idx_val = idx_resto[sub_tr], idx_resto[sub_val]
    for a, b in [(idx_train, idx_val), (idx_train, idx_test), (idx_val, idx_test)]:
        assert not set(grupos[a]) & set(grupos[b]), 'paciente compartido entre conjuntos'
    print(f'Partición por paciente: train {len(idx_train):,}  val {len(idx_val):,}  '
          f'test {len(idx_test):,}')

    prep = preparar(df)
    especialidades = (prep.iloc[idx_train]['medical_specialty']
                      .value_counts().head(TOP_ESPECIALIDADES).index.tolist())
    prep['medical_specialty'] = prep['medical_specialty'].where(
        prep['medical_specialty'].isin(especialidades), 'Otra')

    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    ohe.fit(prep.iloc[idx_train][CAT_COLS])
    escalador = RobustScaler().fit(prep.iloc[idx_train][NUM_COLS])
    X_tr, X_va, X_te = (a_matriz(prep.iloc[i], ohe, escalador)
                        for i in (idx_train, idx_val, idx_test))
    y_tr, y_va, y_te = y[idx_train], y[idx_val], y[idx_test]
    columnas = list(ohe.get_feature_names_out(CAT_COLS)) + NUM_COLS
    print(f'Matriz V2: {X_tr.shape[1]} columnas')

    if args.verificar:
        ref = np.load(args.verificar)
        for nombre, X in [('X_train', X_tr), ('X_val', X_va), ('X_test', X_te)]:
            assert ref[nombre].shape == X.shape and np.allclose(ref[nombre], X), \
                f'{nombre} no coincide con la Fase 3'
        for nombre, v in [('y_train', y_tr), ('y_val', y_va), ('y_test', y_te)]:
            assert np.array_equal(ref[nombre], v), f'{nombre} no coincide con la Fase 3'
        print('Verificación: las matrices coinciden exactamente con la Fase 3')

    # ------------------------------------------------------------ Fase 4 y 5
    redes = []
    for s in SEMILLAS_ENSAMBLE:
        m = MLPClassifier(random_state=s, max_iter=120, early_stopping=True,
                          n_iter_no_change=8, validation_fraction=0.1, **HIPERPARAMETROS)
        m.fit(X_tr, y_tr)
        redes.append(m)
        print(f'  red semilla {s}: {m.n_iter_} épocas')

    p_va = np.mean([m.predict_proba(X_va)[:, 1] for m in redes], axis=0)
    p_te = np.mean([m.predict_proba(X_te)[:, 1] for m in redes], axis=0)
    umbral = float(np.quantile(p_va, 1 - CAPACIDAD))
    m_va, m_te = metricas(y_va, p_va, umbral), metricas(y_te, p_te, umbral)
    print(f'Umbral fijado en validación: {umbral:.4f}')
    print(f'Validación: {m_va}')
    print(f'Prueba    : {m_te}')

    # Curva de capacidad y calibración sobre prueba
    capacidad = []
    for f in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        u = float(np.quantile(p_te, 1 - f))
        mm = metricas(y_te, p_te, u)
        capacidad.append({'fraccion': f, 'recall': mm['recall'], 'precision': mm['precision'],
                          'reingresos_cubiertos': mm['tp'], 'pacientes': mm['tp'] + mm['fp']})
    deciles = pd.qcut(p_te, 10, labels=False, duplicates='drop')
    calibracion = [{'decil': int(k) + 1, 'predicho': round(float(p_te[deciles == k].mean()), 4),
                    'observado': round(float(y_te[deciles == k].mean()), 4)}
                   for k in sorted(set(deciles))]

    # Equidad por grupo
    te_df = df.iloc[idx_test]
    equidad = []
    for attr in ['race', 'gender']:
        for g in te_df[attr].unique():
            i = te_df[attr].values == g
            if y_te[i].sum() < 5:
                continue
            mm = metricas(y_te[i], p_te[i], umbral)
            equidad.append({'atributo': attr, 'grupo': str(g), 'n': int(i.sum()),
                            'reingresos': int(y_te[i].sum()), 'recall': mm['recall'],
                            'precision': mm['precision'], 'marcados': mm['marcados']})

    # Referencia para el monitoreo: distribuciones de entrenamiento
    tr = prep.iloc[idx_train]
    # Alta "típica" del entrenamiento (moda o mediana de cada campo original);
    # la aplicación la usa para explicar qué empuja el riesgo de un paciente
    crudo_tr = df.iloc[idx_train]
    alta_tipica = {}
    for c in COLUMNAS_ENTRADA:
        if pd.api.types.is_numeric_dtype(crudo_tr[c]):
            alta_tipica[c] = int(crudo_tr[c].median())
        else:
            moda = crudo_tr[c].fillna('None').astype(str).mode().iloc[0]
            alta_tipica[c] = moda
    referencia = {
        'numericas': {c: referencia_numerica(tr[c].values) for c in VARIABLES_MONITOREO},
        'categoricas': {c: tr[c].astype(str).value_counts(normalize=True).round(5).to_dict()
                        for c in CATEGORICAS_MONITOREO},
        'probabilidad': referencia_numerica(p_va),
        'percentiles_probabilidad': [round(float(q), 5) for q in
                                     np.quantile(p_va, np.linspace(0, 1, 101))],
        'alta_tipica': alta_tipica,
        'tasa_reingreso': round(float(y_tr.mean()), 4),
        'fraccion_marcada': CAPACIDAD,
        'recall_referencia': m_te['recall'],
        'precision_referencia': m_te['precision'],
        'auc_pr_referencia': m_te['auc_pr'],
    }

    # ------------------------------------------------------------- Guardado
    os.makedirs(args.salida, exist_ok=True)
    joblib.dump({'version': VERSION_MODELO, 'ohe': ohe, 'escalador': escalador,
                 'especialidades': especialidades, 'redes': redes, 'umbral': umbral,
                 'columnas': columnas}, os.path.join(args.salida, 'modelo_reingreso.joblib'),
                compress=3)

    metadatos = {
        'version_modelo': VERSION_MODELO,
        'fecha_entrenamiento': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'modelo': 'Ensamble de 5 redes MLP (variante V2, semillas 0 a 4)',
        'hiperparametros': {k: str(v) for k, v in HIPERPARAMETROS.items()},
        'datos': {'archivo': os.path.basename(args.datos), 'sha256': sha256(args.datos),
                  'altas_incluidas': len(df), 'entrenamiento': len(idx_train),
                  'validacion': len(idx_val), 'prueba': len(idx_test),
                  'tasa_reingreso_train': round(float(y_tr.mean()), 4)},
        'umbral': round(umbral, 4), 'capacidad': CAPACIDAD,
        'validacion': m_va, 'prueba': m_te, 'ic95_auc_pr_prueba': bootstrap_ic(y_te, p_te),
        'linea_base_auc_pr': round(float(y_te.mean()), 4),
        'curva_capacidad': capacidad, 'calibracion': calibracion, 'equidad': equidad,
        'entorno': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                    'numpy': np.__version__, 'pandas': pd.__version__},
    }
    with open(os.path.join(args.salida, 'metadatos.json'), 'w', encoding='utf-8') as f:
        json.dump(metadatos, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.salida, 'referencia_monitoreo.json'), 'w', encoding='utf-8') as f:
        json.dump(referencia, f, ensure_ascii=False, indent=1)

    # Lotes de ejemplo con altas del conjunto de prueba (pacientes que el modelo no vio)
    datos = os.path.join(RAIZ, 'datos')
    os.makedirs(datos, exist_ok=True)
    crudo_te = df.iloc[idx_test]
    crudo_te.to_csv(os.path.join(datos, 'lote_prueba.csv'), index=False)
    crudo_te.sample(500, random_state=SEED).to_csv(os.path.join(datos, 'altas_ejemplo.csv'),
                                                 index=False)

    print(f'\nListo en {time.time() - t0:.0f} s. Archivos en {args.salida} y {datos}')


if __name__ == '__main__':
    main()
