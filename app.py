"""
FraudShield — Flask Backend
============================
Loads fraud_model_artifacts_v2.pkl and exposes:
  POST /predict  — returns fraud score from real ML ensemble
  GET  /health   — health check
  GET  /         — serves the frontend HTML

Run:
    pip install flask flask-cors xgboost lightgbm scikit-learn pandas numpy
    python app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='.')
CORS(app)   # Allow frontend (even if opened via file://) to call the API

# ── Load model artifacts once at startup ────────────────────────────────────
ARTIFACTS_PATH = os.environ.get('MODEL_PATH', 'fraud_model_artifacts_v2.pkl')

print(f"Loading model from {ARTIFACTS_PATH} ...")
with open(ARTIFACTS_PATH, 'rb') as f:
    ARTS = pickle.load(f)

MODELS       = ARTS['models']
FEATURE_COLS = ARTS['feature_cols']
SELECTED_COLS= ARTS['selected_cols']
ENCODERS     = ARTS['encoders']
THRESHOLD    = ARTS['threshold']
LR_SCALER    = ARTS['lr_scaler']
TRAIN_MEDIANS= ARTS['train_medians']
GLOBAL_MEAN  = ARTS['global_amt_mean']
GLOBAL_STD   = ARTS['global_amt_std']
DROPPED_COLS = ARTS['dropped_cols']
STATS        = ARTS['stats']
print(f"Model loaded. Ensemble AUC: {STATS['ens_auc']:.4f} | Threshold: {THRESHOLD:.2f}")

# Risky email domains (mirrors mlcodev2.py)
RISKY_EMAILS = {'anonymous.com', 'protonmail.com', 'guerrillamail.com', 'mailnull.com'}


# ── Ensemble predict helper ──────────────────────────────────────────────────
def ensemble_predict(X: pd.DataFrame) -> dict:
    """Return per-model scores and weighted ensemble score."""
    scores = {}
    preds, weights = [], []

    for name, info in MODELS.items():
        if info['model'] is None:
            continue
        if name in ('rf', 'lr') and 'selected_cols' in info:
            Xi = X[info['selected_cols']]
        else:
            Xi = X
        if name == 'lr' and LR_SCALER is not None:
            Xi = LR_SCALER.transform(Xi)
        p = float(info['model'].predict_proba(Xi)[:, 1][0])
        scores[name] = round(p, 6)
        preds.append(p * info['weight'])
        weights.append(info['weight'])

    avg_score = float(np.sum(preds) / sum(weights))
    max_score = max(scores.values())

    ens = 0.6 * max_score + 0.4 * avg_score
    scores['ensemble'] = round(ens, 6)
    return scores


# ── Feature engineering (mirrors mlcodev2.py) ────────────────────────────────
def build_features(d: dict) -> pd.DataFrame:
    """
    Convert the flat form dict into the full feature vector the model expects.
    All missing columns are filled from TRAIN_MEDIANS.
    """
    row = {}

    # ── Core transaction fields ──────────────────────────────────────────────
    amt = float(d.get('TransactionAmt', 100))
    row['TransactionAmt']          = amt
    row['TransactionAmt_log']      = np.log1p(amt)
    row['TransactionAmt_cents']    = amt - int(amt)
    row['is_round_amount']         = int((amt % 1) == 0 and amt > 0)
    row['amt_bin']                 = int(pd.cut(
        [amt],
        bins=[0,10,50,100,500,1000,5000,np.inf],
        labels=False
    )[0]) if not np.isnan(pd.cut([amt], bins=[0,10,50,100,500,1000,5000,np.inf], labels=False)[0]) else 0
    row['amt_global_zscore']       = (amt - GLOBAL_MEAN) / (GLOBAL_STD + 1e-8)

    # ProductCD
    row['ProductCD'] = d.get('ProductCD', 'W')

    # Card fields
    row['card1']  = float(d.get('card1', 0))
    row['card2']  = float(d.get('card2', 0))
    row['card3']  = float(d.get('card3', 0))
    row['card4']  = d.get('card4', 'visa')
    row['card5']  = float(d.get('card5', 0))
    row['card6']  = d.get('card6', 'debit')

    # Address
    addr1 = float(d.get('addr1', -999))
    addr2 = float(d.get('addr2', -999))
    row['addr1']      = addr1
    row['addr2']      = addr2
    row['addr_match'] = int(addr1 == addr2)

    # dist
    row['dist1'] = float(d.get('dist1', 0))

    # C fields
    for i in range(1, 15):
        row[f'C{i}'] = float(d.get(f'C{i}', 0))

    # D fields
    for i in range(1, 16):
        row[f'D{i}'] = float(d.get(f'D{i}', 0))

    # M fields (T/F/unknown strings)
    for i in range(1, 10):
        row[f'M{i}'] = d.get(f'M{i}', 'T')

    # V fields — use 0 (will be filled by medians below)
    for i in range(1, 340):
        row[f'V{i}'] = 0.0

    # ── Email features ───────────────────────────────────────────────────────
    pe = str(d.get('P_emaildomain', 'gmail.com')).lower().strip() or 'unknown'
    re = str(d.get('R_emaildomain', 'gmail.com')).lower().strip() or 'unknown'
    row['P_emaildomain'] = pe
    row['R_emaildomain'] = re
    row['same_email']    = int(pe == re)
    row['P_email_risky'] = int(pe in RISKY_EMAILS)
    row['R_email_risky'] = int(re in RISKY_EMAILS)

    # ── Time features ────────────────────────────────────────────────────────
    hour       = int(d.get('hour', 12))
    dow        = int(d.get('day_of_week', 1))
    row['hour']         = hour
    row['day']          = int(d.get('day', 0))
    row['day_of_week']  = dow
    row['is_weekend']   = int(dow in [5, 6])
    row['is_night']     = int(hour >= 22 or hour <= 5)
    row['is_morning']   = int(6 <= hour <= 9)
    row['is_rush_hour'] = int(17 <= hour <= 19)

    # ── Device features ──────────────────────────────────────────────────────
    devtype = d.get('DeviceType', 'desktop')
    row['DeviceType']      = devtype if devtype else 'unknown'
    row['has_device_info'] = int(bool(d.get('DeviceInfo', '')))

    # ── Identity fields ──────────────────────────────────────────────────────
    id_missing = int(d.get('id_missing_count', 0))
    row['id_missing_count'] = id_missing
    row['V_missing_count']  = int(d.get('V_missing_count', 0))
    row['total_missing']    = id_missing + int(d.get('V_missing_count', 0))
    row['high_missing_flag']= int(row['V_missing_count'] > 200)

    # id_12 … id_38
    row['id_12'] = d.get('id_12', 'Found')
    row['id_15'] = d.get('id_15', 'Found')
    row['id_16'] = d.get('id_16', 'Found')
    for i in range(1, 39):
        k = f'id_{i:02d}'
        if k not in row:
            row[k] = 0.0

    # ── Card combo / new-user signals ────────────────────────────────────────
    card_freq = int(d.get('card_combo_freq', 10))
    row['card_combo_freq'] = card_freq
    row['is_new_user']     = int(card_freq <= 2)

    # ── Card aggregation features (global fallback) ──────────────────────────
    for col in ['card1', 'card2', 'card3', 'card5']:
        row[f'{col}_amt_mean']   = GLOBAL_MEAN
        row[f'{col}_amt_std']    = GLOBAL_STD
        row[f'{col}_amt_median'] = GLOBAL_MEAN
        row[f'{col}_count']      = card_freq
        row[f'{col}_amt_zscore'] = (amt - GLOBAL_MEAN) / (GLOBAL_STD + 1e-8)
        row[f'{col}_amt_vs_med'] = amt / (GLOBAL_MEAN + 1e-8)

    # ── Build DataFrame and align to model's feature set ─────────────────────
    df = pd.DataFrame([row])

    # Apply label encoders (same as training)
    for col, le in ENCODERS.items():
        if col in df.columns:
            df[col] = df[col].fillna('__missing__').astype(str)
            known = set(le.classes_)
            df[col] = df[col].apply(lambda x: le.transform([x])[0] if x in known else -1)

    # Align columns
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    df = df[FEATURE_COLS]

    # Fill remaining NaNs with training medians
    df = df.fillna(TRAIN_MEDIANS.reindex(df.columns))
    df = df.fillna(0)   # any column not in medians

    return df


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_version': ARTS.get('version', 'v2'),
        'ensemble_auc': round(STATS['ens_auc'], 4),
        'threshold': round(THRESHOLD, 4),
        'models': list(MODELS.keys())
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts JSON with transaction fields.
    Returns JSON with individual model scores + ensemble + verdict.
    """
    try:
        data = request.get_json(force=True)
        if data is None:
            return jsonify({'error': 'No JSON body received'}), 400

        # Build features & predict
        X   = build_features(data)
        scores = ensemble_predict(X)

        ens = scores['ensemble']
        is_fraud = ens >= THRESHOLD

        return jsonify({
            'ensemble':  round(ens, 4),
            'xgb':       round(scores.get('xgb', 0), 4),
            'lgb':       round(scores.get('lgb', 0), 4),
            'rf':        round(scores.get('rf', 0), 4),
            'lr':        round(scores.get('lr', 0), 4),
            'is_fraud':  is_fraud,
            'threshold': round(THRESHOLD, 4),
            'risk_pct':  round(ens * 100, 2),
            'verdict':   'FRAUD' if is_fraud else 'SAFE',
            'model_auc': {
                'xgb': round(STATS['xgb_auc'], 4),
                'lgb': round(STATS['lgb_auc'], 4),
                'rf':  round(STATS['rf_auc'],  4),
                'lr':  round(STATS['lr_auc'],  4),
                'ens': round(STATS['ens_auc'], 4),
            }
        })

    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


@app.route('/', methods=['GET'])
def serve_frontend():
    return send_from_directory('.', 'fraudshield.html')


if __name__ == '__main__':
    print("\n🛡️  FraudShield backend running at http://localhost:5000")
    print("   Open http://localhost:5000 in your browser\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
