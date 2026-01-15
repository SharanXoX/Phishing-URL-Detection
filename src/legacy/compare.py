import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# File paths
legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/legitimate_urlss.csv"
phishing_file_path = "C:/Users/Sharan/Downloads/dataset/phishing_urls.csv"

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

# Add labels to the datasets based on the type column
legitimate_features_df['label'] = 0  # Legitimate URLs
phishing_features_df['label'] = 1     # Phishing URLs

# Combine the datasets
combined_df = pd.concat([legitimate_features_df, phishing_features_df], ignore_index=True)
print("Feature extraction complete. Combined DataFrame shape:", combined_df.shape)

# Step 1: Data Splitting
X = combined_df.drop(columns=['label'])  # Features
y = combined_df['label']                  # Target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data splitting complete.")

# Step 2: Initialize Models (without GBC)
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}

# Step 3: Train and Evaluate Each Model
results = {}

for model_name, model in models.items():
    print(f"Training {model_name}...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Store results
    results[model_name] = {
        "Accuracy": accuracy,
        "Precision": report['weighted avg']['precision'],
        "Recall": report['weighted avg']['recall'],
        "F1-Score": report['weighted avg']['f1-score']
    }
    
    print(f"{model_name} training complete.")

# Step 4: Display Results
results_df = pd.DataFrame(results).T
print("\nModel Comparison Results:")
print(results_df)
