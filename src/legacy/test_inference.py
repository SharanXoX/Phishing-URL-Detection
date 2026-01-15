import pandas as pd
import joblib
import numpy as np
from sklearn.metrics import accuracy_score

# Load the trained model
rf_model_final = joblib.load('random_forest_model.pkl')
print("Random Forest model loaded successfully.")

# Function to extract features from a URL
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
    
    return features

# Function to make predictions on new URLs
def predict_url(url):
    features = extract_features(url)  # Extract features from the URL
    features_df = pd.DataFrame([features])  # Convert to DataFrame
    prediction = rf_model_final.predict(features_df)  # Make prediction
    return "Phishing" if prediction[0] == 1 else "Legitimate"

# Function to log predictions (example implementation)
def log_prediction(url, prediction):
    with open('predictions_log.csv', 'a') as f:
        f.write(f"{url},{prediction}\n")

# Example usage of prediction function and logging
if __name__ == "__main__":
    new_urls = [
        "http://example.com/login",
        "http://legitwebsite.com/home",
        "http://phishingsite.com/fake-login"
    ]
    
    for url in new_urls:
        result = predict_url(url)
        print(f"The URL '{url}' is classified as: {result}")
        
        # Log the prediction
        log_prediction(url, result)

# Monitoring function (simplified example)
def monitor_model_performance(test_data, test_labels):
    predictions = rf_model_final.predict(test_data)
    accuracy = accuracy_score(test_labels, predictions)
    print(f"Current Model Accuracy: {accuracy:.4f}")

# Example test data (you would replace this with your actual test data)
# Assuming you have a DataFrame `test_df` with URLs and corresponding labels
test_urls = ["http://example.com/login", "http://legitwebsite.com/home"]
test_labels = [1, 0]  # Replace with actual labels (1 for phishing, 0 for legitimate)

# Extract features for test data (for demonstration purposes)
test_features_list = [extract_features(url) for url in test_urls]
test_data_df = pd.DataFrame(test_features_list)

# Monitor performance on the test set
monitor_model_performance(test_data_df, test_labels)

# Note: Implement additional functionality for handling model drift and retraining as needed.
