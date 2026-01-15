import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_curve, average_precision_score
import numpy as np

# File paths for training datasets
legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/legitimate_urls.csv"
phishing_file_path = "C:/Users/Sharan/Downloads/dataset/phishing_urls.csv"

# Load the datasets
try:
    legitimate_df = pd.read_csv(legitimate_file_path)
    phishing_df = pd.read_csv(phishing_file_path)
    print("Training datasets loaded successfully.")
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

# Apply feature extraction to both training datasets
print("Extracting features from training datasets...")
legitimate_df['features'] = legitimate_df['url'].apply(extract_features)
phishing_df['features'] = phishing_df['url'].apply(extract_features)

# Convert the features from dict to DataFrame
legitimate_features_df = pd.json_normalize(legitimate_df['features'])
phishing_features_df = pd.json_normalize(phishing_df['features'])

# Add labels to the datasets based on the type column
legitimate_features_df['label'] = 0  # Legitimate URLs
phishing_features_df['label'] = 1     # Phishing URLs

# Combine the training datasets
combined_df = pd.concat([legitimate_features_df, phishing_features_df], ignore_index=True)
print("Feature extraction complete. Combined DataFrame shape:", combined_df.shape)

# Prepare data for training and evaluation
X_train = combined_df.drop(columns=['label'])  # Features for training
y_train = combined_df['label']                  # Target variable for training

# Initialize Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42)

# Perform cross-validation on training data
print("Performing 5-fold cross-validation...")
scores = cross_val_score(rf_model, X_train, y_train, cv=5)  # 5-fold cross-validation

# Print the results
print("Cross-Validation Scores:", scores)
print("Mean Accuracy:", scores.mean())

# Fit the model on full training dataset
rf_model.fit(X_train, y_train)

# Load the test dataset containing both legitimate and phishing URLs
test_data_file_path = "C:/Users/Sharan/Downloads/dataset/test_data_phishing_urls.csv"

try:
    test_data_df = pd.read_csv(test_data_file_path)
    print("Test dataset loaded successfully.")
except FileNotFoundError:
    print("Error: Test CSV file not found. Check the file path.")
    exit()

# Separate URLs and labels from the test dataset (assuming there's a 'label' column)
test_data_df['features'] = test_data_df['url'].apply(extract_features)

# Convert the features from dict to DataFrame for test data
test_features_df = pd.json_normalize(test_data_df['features'])

# Prepare data for testing (assuming there's a 'label' column with 0 for legitimate and 1 for phishing)
X_test = test_features_df  # Features for testing
y_test = test_data_df['type']  # True labels for testing

# Make predictions on the test set
y_pred_test = rf_model.predict(X_test)

# Calculate and print classification metrics on the test set
print("\nClassification Report on Test Set:")
print(classification_report(y_test, y_pred_test))

# Calculate precision-recall curve and average precision at different thresholds (optional)
y_scores_test = rf_model.predict_proba(X_test)[:, 1]
ap_test = average_precision_score(y_test, y_scores_test)
print(f"Average Precision Score on Test Set: {ap_test:.3f}")

# Calculate mean average precision at different IoU thresholds (optional)
iou_thresholds = np.linspace(0.5, 0.95, 10)
ap_scores_test = []

for threshold in iou_thresholds:
    y_pred_thresholded_test = (y_scores_test >= threshold).astype(int)
    ap_scores_test.append(average_precision_score(y_test, y_pred_thresholded_test))

map_50_95_test = np.mean(ap_scores_test)
map_50_test = ap_scores_test[0]  # AP at IoU threshold 0.5

print(f"\nmAP@50-95 on Test Set: {map_50_95_test:.3f}")
print(f"mAP@50 on Test Set: {map_50_test:.3f}")
