
from flask import Flask, request, jsonify, render_template
import joblib
import os
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import extract_features_df

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "../models/random_forest_model.pkl")

app = Flask(__name__)

# Load Model
if os.path.exists(MODEL_PATH):
    rf_model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
else:
    # Fallback to look in current dir or root if not found in models/ (for migration support)
    possible_paths = ['random_forest_model.pkl', '../random_forest_model.pkl']
    rf_model = None
    for p in possible_paths:
        if os.path.exists(p):
            rf_model = joblib.load(p)
            print(f"Model loaded from fallback path: {p}")
            break
    
    if rf_model is None:
        print(f"Error: Model not found at {MODEL_PATH} or fallback locations.")
        # We don't exit here to allow app to start, but predictions will fail
        # Ideally, we should train a model if missing, but that takes time.

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if rf_model is None:
         return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    data = request.json
    url = data.get('url')
    
    if not url:
        return jsonify({'error': 'No URL provided'}), 400
    
    features_df = extract_features_df(url)
    prediction = rf_model.predict(features_df)
    
    result = 'Phishing' if prediction[0] == 1 else 'Legitimate'
    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)
