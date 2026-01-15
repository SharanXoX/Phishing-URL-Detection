import pandas as pd

legitimate_file_path = "C:/Users/Sharan/Downloads/dataset/legitimate_urlss.csv"  # Windows example
phishing_file_path = "C:/Users/Sharan/Downloads/dataset/phishing_urlss.csv"  # Linux/macOS example

try:
    legitimate_df = pd.read_csv(legitimate_file_path)
    phishing_df = pd.read_csv(phishing_file_path)
except FileNotFoundError:
    print("Error: One or both CSV files not found. Check the file paths.")
    exit()

# ... (rest of the code)