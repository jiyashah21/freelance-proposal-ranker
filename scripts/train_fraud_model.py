import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Add root folder to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def main():
    dataset_path = "data/fraud_dataset.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}. Run generate_fraud_data.py first.")
        sys.exit(1)
        
    print("Loading job fraud dataset...")
    df = pd.read_csv(dataset_path)
    
    # Clean and fill missing descriptions
    df['job_description'] = df['job_description'].fillna('')
    
    print("Fitting TF-IDF Vectorizer...")
    # Initialize TF-IDF Vectorizer with unigrams and bigrams
    vectorizer = TfidfVectorizer(max_features=3000, stop_words='english', ngram_range=(1, 2))
    X_text = vectorizer.fit_transform(df['job_description'])
    y = df['is_fraud']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    print("Training Logistic Regression Classifier for Fraud Detection...")
    
    model = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n=== Fraud Classifier Evaluation ===")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    # Save artifacts
    print("\nSaving fraud model and vectorizer...")
    os.makedirs("backend", exist_ok=True)
    
    joblib.dump(model, "backend/fraud_classifier.joblib")
    joblib.dump(vectorizer, "backend/fraud_vectorizer.joblib")
    print("Fraud classification model artifacts successfully saved to backend/ directory.")

if __name__ == "__main__":
    main()
