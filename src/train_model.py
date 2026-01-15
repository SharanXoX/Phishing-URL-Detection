
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
import sys

# Add the current directory to path so we can import from features
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import extract_features

# Configuration
LEGITIMATE_DATA_PATH = "C:/Users/Sharan/Downloads/dataset/legitimate_urlss.csv"
PHISHING_DATA_PATH = "C:/Users/Sharan/Downloads/dataset/phishing_urlss.csv"
TEST_LEGITIMATE_DATA_PATH = "C:/Users/Sharan/Downloads/dataset/test_legitimate_urls.csv"
TEST_PHISHING_DATA_PATH = "C:/Users/Sharan/Downloads/dataset/test_phishing_urls.csv"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "../models/random_forest_model.pkl")

def load_data(legit_path, phishing_path):
    try:
        legit_df = pd.read_csv(legit_path)
        phishing_df = pd.read_csv(phishing_path)
        print("Datasets loaded successfully.")
        return legit_df, phishing_df
    except FileNotFoundError:
        print(f"Error: CSV files not found at {legit_path} or {phishing_path}")
        sys.exit(1)

def prepare_dataset(legit_df, phishing_df):
    print("Extracting features...")
    legit_df['features'] = legit_df['url'].apply(extract_features)
    phishing_df['features'] = phishing_df['url'].apply(extract_features)

    legit_features_df = pd.json_normalize(legit_df['features'])
    phishing_features_df = pd.json_normalize(phishing_df['features'])

    legit_features_df['label'] = 0
    phishing_features_df['label'] = 1

    combined_df = pd.concat([legit_features_df, phishing_features_df], ignore_index=True)
    return combined_df

def train():
    # Load and Prepare Training Data
    legit_df, phishing_df = load_data(LEGITIMATE_DATA_PATH, PHISHING_DATA_PATH)
    combined_df = prepare_dataset(legit_df, phishing_df)

    X = combined_df.drop(columns=['label'])
    y = combined_df['label']

    # Train Model
    rf_model = RandomForestClassifier(random_state=42)
    print("Training Random Forest Classifier...")
    rf_model.fit(X, y)

    # Save Model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(rf_model, MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    # Evaluate on Training Set
    y_train_pred = rf_model.predict(X)
    print(f"Training Accuracy: {accuracy_score(y, y_train_pred):.4f}")
    print("\nClassification Report (Training):")
    print(classification_report(y, y_train_pred))

    return rf_model

def evaluate(model):
    # Load and Prepare Test Data
    legit_test_df, phishing_test_df = load_data(TEST_LEGITIMATE_DATA_PATH, TEST_PHISHING_DATA_PATH)
    combined_test_df = prepare_dataset(legit_test_df, phishing_test_df)

    X_test = combined_test_df.drop(columns=['label'])
    y_test = combined_test_df['label']

    y_pred_test = model.predict(X_test)

    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_pred_test))
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")

if __name__ == "__main__":
    model = train()
    evaluate(model)
