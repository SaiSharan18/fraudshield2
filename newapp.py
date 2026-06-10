# 🚀 Improved FraudShield Backend (Fixed Ensemble + Better Logic)

import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='.')
CORS(app)

# ── Load model ─────────────────────────────────────────────
ARTIFACTS_PATH = os.environ.get('MODEL_PATH', 'fraud_model_artifacts_v2.pkl')

with open(ARTIFACTS_PATH, 'rb') as f:
    ARTS = pickle.load(f)

MODELS       = ARTS['models']
FEATURE_COLS = ARTS['feature_cols']
ENCODERS     = ARTS['encoders']
THRESHOLD    = 0.35   # 🔥 Lowered threshold for better fraud detection
LR_SCALER    = ARTS['lr_scaler']
TRAIN_MEDIANS= ARTS['train_medians']
GLOBAL_MEAN  = ARTS['global_amt_mean']
GLOBAL_STD   = ARTS['global_amt_std']
STATS        = ARTS['stats']

# Risky email domains
RISKY_EMAILS = {'anonymous.com', 'protonmail.com', 'guerrillamail.com', 'mailnull.com', 'tempmail.com'}


# ── 🔥 IMPROVED ENSEMBLE ───────────────────────────────────
def ensemble_predict(X: pd.DataFrame) -> dict:
    scores = {}
    weighted_preds = []
    weights = []

    for name, info in MODELS.items():
        if info['model'] is None:
            continue

        Xi = X
        if name == 'lr' and LR_SCALER is not None:
            Xi = LR_SCALER.transform(Xi)

        p = float(info['model'].predict_proba(Xi)[:, 1][0])
        scores[name] = p

        weighted_preds.append(p * info['weight'])
        weights.append(info['weight'])

    # 🔥 KEY FIXES
    avg_score = np.sum(weighted_preds) / sum(weights)
    max_score = max(scores.values())

    # Hybrid approach (best)
    ens = 0.6 * max_score + 0.4 * avg_score

    scores['ensemble'] = ens
    return scores


# ── Feature Engineering ───────────────────────────────────
def build_features(d: dict) -> pd.DataFrame:
    row = {}

    amt = float(d.get('TransactionAmt', 100))
    row['TransactionAmt'] = amt
    row['TransactionAmt_log'] = np.log1p(amt)
    row['amt_global_zscore'] = (amt - GLOBAL_MEAN) / (GLOBAL_STD + 1e-8)

    # Strong fraud signals
    row['high_amount_flag'] = int(amt > 50000)

    # Email risk
    pe = str(d.get('P_emaildomain', 'gmail.com')).lower()
    re = str(d.get('R_emaildomain', 'gmail.com')).lower()
    row['P_email_risky'] = int(pe in RISKY_EMAILS)
    row['R_email_risky'] = int(re in RISKY_EMAILS)
    row['email_mismatch'] = int(pe != re)

    # Time risk
    hour = int(d.get('hour', 12))
    row['is_night'] = int(hour <= 5 or hour >= 22)
    row['hour'] = hour

    # Address
    addr1 = float(d.get('addr1', -999))
    addr2 = float(d.get('addr2', -999))
    row['addr_match'] = int(addr1 == addr2)

    # Device
    dev = d.get('DeviceType', 'desktop')
    row['unknown_device'] = int(dev == 'unknown')

    # User behavior
    freq = int(d.get('card_combo_freq', 10))
    row['is_new_user'] = int(freq <= 2)

    # Missing data
    row['high_missing'] = int(d.get('id_missing_count', 0) > 2)

    df = pd.DataFrame([row])

    # Encoding
    for col, le in ENCODERS.items():
        if col in df.columns:
            df[col] = df[col].astype(str)
            known = set(le.classes_)
            df[col] = df[col].apply(lambda x: le.transform([x])[0] if x in known else -1)

    # Align columns
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    df = df[FEATURE_COLS]
    df = df.fillna(TRAIN_MEDIANS.reindex(df.columns)).fillna(0)

    return df


# ── Routes ────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)

        X = build_features(data)
        scores = ensemble_predict(X)

        ens = scores['ensemble']
        is_fraud = ens >= THRESHOLD

        return jsonify({
            'risk_pct': round(ens * 100, 2),
            'ensemble': round(ens, 4),
            'is_fraud': is_fraud,
            'verdict': 'FRAUD' if is_fraud else 'SAFE',
            'model_scores': {k: round(v, 4) for k, v in scores.items()}
        })

    except Exception as e:
        return jsonify({'error': str(e)})


@app.route('/')
def home():
    return send_from_directory('.', 'fraudshield.html')


if __name__ == '__main__':
    print("🚀 Improved FraudShield running on http://localhost:5000")
    app.run(debug=True)
