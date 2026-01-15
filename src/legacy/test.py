import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load the trained model
model_file_path = 'random_forest_model.pkl'
rf_model_final = joblib.load(model_file_path)
print("Trained Random Forest model loaded successfully.")

# File paths for test datasets
test_legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/test_legitimate_urls.csv"
test_phishing_file_path = "C:/Users/Sharan/Downloads/dataset/test_phishing_urls.csv"

# Load test datasets
try:
    test_legitimate_df = pd.read_csv(test_legitimate_file_path)
    test_phishing_df = pd.read_csv(test_phishing_file_path)
    print("Test datasets loaded successfully.")
except FileNotFoundError:
    print("Error: One or both test CSV files not found. Check the file paths.")
    exit()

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
    
    return features

# Apply feature extraction to test datasets
print("Extracting features from test datasets...")
test_legitimate_df['features'] = test_legitimate_df['url'].apply(extract_features)
test_phishing_df['features'] = test_phishing_df['url'].apply(extract_features)

# Convert the features from dict to DataFrame
test_legitimate_features_df = pd.json_normalize(test_legitimate_df['features'])
test_phishing_features_df = pd.json_normalize(test_phishing_df['features'])

# Add labels to the test datasets based on the 'type' column
test_legitimate_features_df['label'] = 0  # Legitimate URLs
test_phishing_features_df['label'] = 1     # Phishing URLs

# Combine the test datasets
combined_test_df = pd.concat([test_legitimate_features_df, test_phishing_features_df], ignore_index=True)

# Prepare data for testing
X_test = combined_test_df.drop(columns=['label'])  # Features for testing
y_test = combined_test_df['label']                  # True labels for testing

# Make predictions on the test set
y_pred_test = rf_model_final.predict(X_test)

# Calculate and print classification metrics on the test set
print("\nClassification Report on Test Set:")
print(classification_report(y_test, y_pred_test))

accuracy_test = accuracy_score(y_test, y_pred_test)
print(f"Test Accuracy: {accuracy_test:.4f}")
