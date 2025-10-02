# Project: NLP_Fake_News_Detector
# Demonstrates a text classification pipeline using a fake news dataset.
# To run this: pip install pandas scikit-learn

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import io
import requests

def run_fake_news_detector():
    print("Starting Fake News Detection project...")

    # Load a small, publicly available dataset (using a raw GitHub link for ease)
    url = "https://raw.githubusercontent.com/laxmimerit/fake-news-detection-code/master/fake_or_real_news.csv"
    s = requests.get(url).content
    data = pd.read_csv(io.StringIO(s.decode('utf-8')))
    
    # 0 -> REAL, 1 -> FAKE
    data['label'] = data['label'].apply(lambda x: 1 if x == 'FAKE' else 0)
    
    print(f"Dataset loaded with {len(data)} records. FAKE/REAL distribution:")
    print(data['label'].value_counts())

    # Split data into features (X) and target (y)
    X = data['text']
    y = data['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 1. Feature Extraction using TF-IDF Vectorizer
    print("Creating TF-IDF features...")
    # TF-IDF converts text into numerical feature vectors
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    
    # Fit and transform on training data
    tfidf_train = vectorizer.fit_transform(X_train)
    # Only transform on test data
    tfidf_test = vectorizer.transform(X_test)

    # 2. Train the Logistic Regression Classifier
    print("Training Logistic Regression model...")
    model = LogisticRegression(solver='liblinear', random_state=42)
    model.fit(tfidf_train, y_train)

    # 3. Predict and Evaluate
    y_pred = model.predict(tfidf_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Model Evaluation ---")
    print(f"Model: Logistic Regression (TF-IDF)")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print("Confusion Matrix:")
    print(cm)
    
    # Interpretation:
    # cm[0, 0]: True Negatives (Correctly identified Real news)
    # cm[1, 1]: True Positives (Correctly identified Fake news)

    # 4. Sample Prediction
    sample_news = ["WASHINGTON - The White House announced today that all debt will be forgiven immediately.",
                   "Scientists confirm that climate change is causing more extreme weather events globally."]
    
    sample_vector = vectorizer.transform(sample_news)
    predictions = model.predict(sample_vector)
    
    print("\n--- Sample Predictions ---")
    for news, pred in zip(sample_news, predictions):
        label = "FAKE" if pred == 1 else "REAL"
        print(f"News: '{news[:50]}...' -> Prediction: {label}")

if __name__ == '__main__':
    # This dataset requires a live download, ensure internet connection
    try:
        run_fake_news_detector()
    except Exception as e:
        print(f"An error occurred: {e}")
        print("Please check your internet connection and ensure all libraries are installed.")
