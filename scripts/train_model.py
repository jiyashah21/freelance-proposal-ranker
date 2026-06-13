import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Add root folder to sys.path to import from backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.model_utils import extract_features

def main():
    dataset_path = "data/freelance_dataset.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}. Run generate_data.py first.")
        sys.exit(1)
        
    print("Loading dataset...")
    df = pd.read_csv(dataset_path)
    
    print("Fitting TF-IDF Vectorizer on all text data...")
    # Fit a single vectorizer on all text data to establish a shared vocabulary
    all_texts = pd.concat([
        df['job_description'].fillna(''),
        df['freelancer_bio'].fillna(''),
        df['proposal_text'].fillna('')
    ])
    
    # Use max_features to limit size and keep it lightweight (5000 terms is plenty)
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    vectorizer.fit(all_texts)
    
    print("Extracting features...")
    X = extract_features(df, vectorizer)
    y = df['is_hired']
    
    print("\nFeature Details:")
    print(X.head())
    print("\nFeature Summary statistics:")
    print(X.describe())
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\nTraining set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    print("Training Gradient Boosting Classifier...")
    
    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("\n=== Model Evaluation ===")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    # Save artifacts
    print("\nSaving model and vectorizer...")
    os.makedirs("backend", exist_ok=True)
    
    joblib.dump(model, "backend/proposal_ranker_model.joblib")
    joblib.dump(vectorizer, "backend/vectorizers.joblib")
    print("Model artifacts successfully saved to backend/ directory.")

if __name__ == "__main__":
    main()
