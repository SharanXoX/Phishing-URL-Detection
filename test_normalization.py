
from src.features import extract_features

url1 = "https://www.youtube.com"
url2 = "https://www.youtube.com/"

f1 = extract_features(url1)
f2 = extract_features(url2)

print(f"URL: {url1}")
print(f"Features: {f1}")
print("-" * 20)
print(f"URL: {url2}")
print(f"Features: {f2}")
print("-" * 20)

if f1 == f2:
    print("SUCCESS: Features are identical.")
else:
    print("FAILURE: Features differ.")
