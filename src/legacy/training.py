import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# File paths
legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/legitimate_urlss.csv"
phishing_file_path = "C:/Users/Sharan/Downloads/dataset/phishing_urlss.csv"

# Load the datasets
try:
    legitimate_df = pd.read_csv(legitimate_file_path)
    phishing_df = pd.read_csv(phishing_file_path)
    print("Datasets loaded successfully.")
except FileNotFoundError:
    print("Error: One or both CSV files not found. Check the file paths.")
    exit()

# Feature extraction function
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

# Apply feature extraction to both datasets
print("Extracting features...")
legitimate_df['features'] = legitimate_df['url'].apply(extract_features)
phishing_df['features'] = phishing_df['url'].apply(extract_features)

# Convert the features from dict to DataFrame
legitimate_features_df = pd.json_normalize(legitimate_df['features'])
phishing_features_df = pd.json_normalize(phishing_df['features'])

# Add labels to the datasets based on the 'type' column
legitimate_features_df['label'] = 0  # Legitimate URLs
phishing_features_df['label'] = 1     # Phishing URLs

# Combine the datasets
combined_df = pd.concat([legitimate_features_df, phishing_features_df], ignore_index=True)
print("Feature extraction complete. Combined DataFrame shape:", combined_df.shape)

# Prepare data for training
X = combined_df.drop(columns=['label'])  # Features
y = combined_df['label']                  # Target variable

# Initialize and train Random Forest Classifier on the full dataset
rf_model_final = RandomForestClassifier(random_state=42)
print("Training Random Forest Classifier on full dataset...")
rf_model_final.fit(X, y)

# Optionally: Save the trained model for later use
joblib.dump(rf_model_final, 'random_forest_model.pkl')
print("Random Forest Classifier training complete on full dataset.")

# Evaluate the model on the training set
y_train_pred = rf_model_final.predict(X)

# Calculate and display accuracy and classification report
accuracy = accuracy_score(y, y_train_pred)
print(f"Training Accuracy: {accuracy:.4f}")

print("\nClassification Report on Training Set:")
print(classification_report(y, y_train_pred))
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
