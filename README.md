
# 🎣 Phishing URL Detection System

A Machine Learning powered web application that detects phishing URLs in real-time using a Random Forest algorithm.

## 🚀 Features
- **Real-time Prediction**: Instantly analyze URLs to determine if they are Legitimate or Phishing.
- **Web Interface**: Clean and responsive UI built with Flask and HTML/CSS.
- **Feature Extraction**: Analyzes URL structure (length, domains, suspicious keywords, etc.).
- **Smart Normalization**: Handles URL variations (e.g., trailing slashes) for consistent accuracy.

## 🛠️ Tech Stack
- **Python**: Core logic.
- **Flask**: Web backend.
- **Scikit-Learn**: Machine Learning (Random Forest).
- **Pandas**: Data processing.
- **HTML/CSS**: Frontend interface.

## 📂 Project Structure
```
├── models/             # Trained ML models
├── src/
│   ├── app.py          # Flask application entry point
│   ├── features.py     # Feature extraction logic
│   ├── train_model.py  # Script to retrain the model
│   └── templates/      # HTML frontend
└── requirements.txt    # Project dependencies
```

## 🔧 Installation & Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/phishing-url-detection.git
   cd phishing-url-detection
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**
   ```bash
   python src/app.py
   ```

4. **Access the App**
   Open your browser and visit: `http://127.0.0.1:5000`

## 📊 Model Performance
- **Algorithm**: Random Forest Classifier
- **Accuracy**: ~95% (based on training metrics)
- **Features Used**: URL length, domain length, presence of IP, suspicious keywords, HTTPS check, etc.

## 🤝 Contributing
Feel free to open issues or submit pull requests to improve the detection accuracy!

## 📝 License
This project is open source and available under the [MIT License](LICENSE).
