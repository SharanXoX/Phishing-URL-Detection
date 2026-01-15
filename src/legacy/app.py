from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Load the trained model
model_file_path = 'random_forest_model.pkl'
rf_model_final = joblib.load(model_file_path)

# Initialize Flask app
app = Flask(__name__)

# Feature extraction function (same as in training)
def extract_features(url):
    features = {}
    features['url_length'] = len(url)
    features['num_digits'] = sum(c.isdigit() for c in url)
    features['num_special_chars'] = sum(not c.isalnum() for c in url)
    features['has_https'] = int(url.startswith('https://'))
    
    # Additional Features
    domain = url.split('/')[2] if '://' in url else url.split('/')[0]
    features['domain_length'] = len(domain)
    features['subdomain_count'] = domain.count('.') - 1
    path_length = len(url.split('/', 3)[-1]) if '/' in url else 0
    features['path_length'] = path_length
    
    suspicious_keywords = ['login', 'secure', 'account', 'update', 'confirm']
    features['has_suspicious_keyword'] = int(any(keyword in url for keyword in suspicious_keywords))
    
    return pd.DataFrame([features])

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # Get JSON data from the request
    url = data.get('url')  # Extract URL from the JSON data
    
    # Extract features from the URL
    features_df = extract_features(url)
    
    # Make prediction
    prediction = rf_model_final.predict(features_df)
    
    # Return the prediction as a JSON response
    return jsonify({'prediction': 'Phishing' if prediction[0] == 1 else 'Legitimate'})

if __name__ == '__main__':
    app.run(debug=True)
