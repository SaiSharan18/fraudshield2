#!/bin/bash
echo "🛡️  FraudShield — Starting backend..."
echo ""
echo "Step 1: Installing dependencies..."
pip install flask flask-cors xgboost lightgbm scikit-learn pandas numpy --break-system-packages -q
echo ""
echo "Step 2: Starting Flask server..."
echo "   → Open http://localhost:5000 in your browser"
echo ""
python app.py
