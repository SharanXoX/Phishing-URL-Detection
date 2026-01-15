import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the trained model
rf_model_final = joblib.load('random_forest_model.pkl')
print("Random Forest model loaded successfully.")

# Step 1: Function to extract features from a URL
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

# Step 2: Function to make predictions on new URLs
def predict_url(url):
    features = extract_features(url)  # Extract features from the URL
    features_df = pd.DataFrame([features])  # Convert to DataFrame
    prediction = rf_model_final.predict(features_df)  # Make prediction
    return "Phishing" if prediction[0] == 1 else "Legitimate"

# Example usage of prediction function
if __name__ == "__main__":
    # Test the prediction function with a sample URL
    new_url = "http://example.com/login"
    result = predict_url(new_url)
    print(f"The URL '{new_url}' is classified as: {result}")

# Step 3: Evaluate feature importance
feature_importances = rf_model_final.feature_importances_
feature_names = ['url_length', 'num_digits', 'num_special_chars', 
                 'has_https', 'domain_length', 'subdomain_count', 
                 'path_length', 'has_suspicious_keyword']  # List of feature names

# Create a DataFrame for visualization of feature importance
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False)

print("\nFeature Importance:")
print(importance_df)

# Step 4: Documenting results (mean accuracy from cross-validation)
# Assuming you have previously calculated scores from cross-validation
scores = [0.9252156, 0.9514441, 0.96449399, 0.9706424, 0.85776664]  # Example scores
mean_accuracy = sum(scores) / len(scores)  # Calculate mean accuracy

print(f"\nMean Accuracy from Cross-Validation: {mean_accuracy:.4f}")
