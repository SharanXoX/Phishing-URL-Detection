
import pandas as pd

def extract_features(url):
    """
    Extracts features using the ORIGINAL logic (compatible with random_forest_model.pkl).
    Includes a FIX for trailing slashes.
    """
    # 0. Normalization: Remove trailing slash so 'site.com' and 'site.com/' are treated identically
    url = url.rstrip('/')

    features = {}
    features['url_length'] = len(url)
    features['num_digits'] = sum(c.isdigit() for c in url)
    features['num_special_chars'] = sum(not c.isalnum() for c in url)
    features['has_https'] = int(url.startswith('https://'))
    
    # Additional Features (Original Logic)
    try:
        domain = url.split('/')[2] if '://' in url else url.split('/')[0]
    except IndexError:
        domain = url # Fallback
        
    features['domain_length'] = len(domain)
    features['subdomain_count'] = domain.count('.') - 1
    
    # Original buggy path calculation preserved for model compatibility
    path_length = len(url.split('/', 3)[-1]) if '/' in url else 0
    features['path_length'] = path_length
    
    suspicious_keywords = ['login', 'secure', 'account', 'update', 'confirm']
    features['has_suspicious_keyword'] = int(any(keyword in url for keyword in suspicious_keywords))
    
    return features

def extract_features_df(url):
    """
    Wrapper to return a DataFrame for single instance prediction.
    """
    features = extract_features(url)
    return pd.DataFrame([features])
