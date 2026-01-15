import pandas as pd

# File paths
legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/legitimate_urlss.csv"
phishing_file_path = "C:/Users/Sharan/Downloads/dataset/phishing_urlss.csv"

# Load the datasets
try:
    legitimate_df = pd.read_csv(legitimate_file_path)
    phishing_df = pd.read_csv(phishing_file_path)
except FileNotFoundError:
    print("Error: One or both CSV files not found. Check the file paths.")
    exit()

# Display the first few rows of each DataFrame to confirm structure
print("Legitimate URLs:")
print(legitimate_df.head())
print("\nPhishing URLs:")
print(phishing_df.head())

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
legitimate_df['features'] = legitimate_df['url'].apply(extract_features)
phishing_df['features'] = phishing_df['url'].apply(extract_features)

# Convert the features from dict to DataFrame
legitimate_features_df = pd.json_normalize(legitimate_df['features'])
phishing_features_df = pd.json_normalize(phishing_df['features'])

# Add labels to the datasets based on COL2
legitimate_features_df['label'] = 0  # Legitimate URLs
phishing_features_df['label'] = 1     # Phishing URLs

# Combine the datasets (this part is optional, depending on your next steps)
combined_df = pd.concat([legitimate_features_df, phishing_features_df], ignore_index=True)

# Display combined DataFrame structure (optional)
print("\nCombined DataFrame:")
print(combined_df.head())
