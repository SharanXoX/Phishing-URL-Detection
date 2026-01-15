
from src.features import extract_features
import pandas as pd

urls = [
    "https://google.com",
    "http://google.com",
    "https://google.com/login",
    "https://192.168.1.1/login",
    "http://google.com@evil.com",
    "https://www.google.com"
]

print(f"{'URL':<30} | {'Domain':<20} | {'Path Len':<10} | {'HTTPS':<5}")
print("-" * 75)

for url in urls:
    f = extract_features(url)
    
    # Re-simulating the internal logic for display since extract_features returns numbers
    domain_logic = url.split('/')[2] if '://' in url else url.split('/')[0]
    path_logic_val = len(url.split('/', 3)[-1]) if '/' in url else 0
    
    print(f"{url:<30} | {domain_logic:<20} | {f['path_length']:<10} | {f['has_https']:<5}")
