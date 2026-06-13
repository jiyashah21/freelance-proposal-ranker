import os
import sys
import joblib
import pandas as pd
import numpy as np
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.model_utils import extract_features

def main():
    dataset_path = "data/freelance_dataset.csv"
    df = pd.read_csv(dataset_path)
    
    vec = joblib.load("backend/vectorizers.joblib")
    model = joblib.load("backend/proposal_ranker_model.joblib")
    
    X = extract_features(df, vec)
    X['is_hired'] = df['is_hired']
    
    print("=== FEATURE MEANS BY IS_HIRED ===")
    print(X.groupby('is_hired').mean().to_string())
    
    print("\n=== FEATURE CORRELATIONS WITH IS_HIRED ===")
    print(X.corr()['is_hired'].to_string())
    
    print("\n=== FEATURE IMPORTANCES ===")
    importances = model.feature_importances_
    features = [c for c in X.columns if c != 'is_hired']
    for feat, imp in zip(features, importances):
        print(f"  {feat}: {imp:.4f}")

if __name__ == "__main__":
    main()
