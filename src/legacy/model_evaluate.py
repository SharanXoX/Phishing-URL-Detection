import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    make_scorer
)
import seaborn as sns

# Load the trained model
model_path = 'random_forest_model.pkl'
rf_model = joblib.load(model_path)

# Feature extraction function (same as in training)
def extract_features(url):
    features = {}
    features['url_length'] = len(url)
    features['num_digits'] = sum(c.isdigit() for c in url)
    features['num_special_chars'] = sum(not c.isalnum() for c in url)
    features['has_https'] = int(url.startswith('https://'))
    
    domain = url.split('/')[2] if '://' in url else url.split('/')[0]
    features['domain_length'] = len(domain)
    features['subdomain_count'] = domain.count('.') - 1
    path_length = len(url.split('/', 3)[-1]) if '/' in url else 0
    features['path_length'] = path_length
    
    suspicious_keywords = ['login', 'secure', 'account', 'update', 'confirm']
    features['has_suspicious_keyword'] = int(any(keyword in url for keyword in suspicious_keywords))
    
    return features

# Load test datasets
test_legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/test_legitimate_urls.csv"
test_phishing_file_path = "C:/Users/Sharan/Downloads/dataset/test_phishing_urls.csv"

try:
    test_legitimate_df = pd.read_csv(test_legitimate_file_path)
    test_phishing_df = pd.read_csv(test_phishing_file_path)
    print("Test datasets loaded successfully.")
except FileNotFoundError:
    print("Error: One or both test CSV files not found.")
    exit()

# Apply feature extraction
test_legitimate_df['features'] = test_legitimate_df['url'].apply(extract_features)
test_phishing_df['features'] = test_phishing_df['url'].apply(extract_features)

# Convert features to DataFrame
test_legitimate_features_df = pd.json_normalize(test_legitimate_df['features'])
test_phishing_features_df = pd.json_normalize(test_phishing_df['features'])

# Add labels
test_legitimate_features_df['label'] = 0
test_phishing_features_df['label'] = 1

# Combine test datasets
combined_test_df = pd.concat([test_legitimate_features_df, test_phishing_features_df], ignore_index=True)

# Prepare test data
X_test = combined_test_df.drop(columns=['label'])
y_test = combined_test_df['label']

# Make predictions
y_pred = rf_model.predict(X_test)
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]

# 1. Classification Report
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()  # Show the plot

# 3. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = roc_auc_score(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()  # Show the plot

# 4. Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
avg_precision = average_precision_score(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision-Recall Curve (AP = {avg_precision:.2f})')
plt.show()  # Show the plot

# 5. Feature Importance
feature_importance = rf_model.feature_importances_
feature_names = X_test.columns

plt.figure(figsize=(10, 6))
feature_importance_sorted = sorted(zip(feature_importance, feature_names), reverse=True)
features_sorted = [x[1] for x in feature_importance_sorted]
importance_sorted = [x[0] for x in feature_importance_sorted]

plt.barh(features_sorted, importance_sorted)
plt.title('Feature Importance in Phishing URL Detection')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()  # Show the plot

print("Evaluation complete. Check the generated images.")
# 6. F1 Score Bar Graph
f1 = f1_score(y_test, y_pred)

plt.figure(figsize=(6, 4))
plt.bar(['F1 Score'], [f1], color='skyblue')
plt.title('F1 Score of the Model')
plt.ylim([0, 1])  # F1 score ranges from 0 to 1
plt.ylabel('Score')
plt.text('F1 Score', f1/2, f'{f1:.3f}', ha='center', va='center')
plt.tight_layout()
plt.show()  # Show the plot
