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
    vec = joblib.load("backend/vectorizers.joblib")
    model = joblib.load("backend/proposal_ranker_model.joblib")
    
    # Base Case 1 features
    features_1 = {
        'text_cosine_similarity': 0.515558,
        'profile_job_similarity': 0.438528,
        'skill_overlap_ratio': 1.0,
        'keyword_match_ratio': 0.6,
        'rate_budget_ratio': 0.875,
        'freelancer_rating': 4.9,
        'freelancer_jss': 0.98,
        'proposal_word_count': 51.0
    }
    
    # Target Case 3 features
    features_3 = {
        'text_cosine_similarity': 0.558987,
        'profile_job_similarity': 0.421924,
        'skill_overlap_ratio': 1.0,
        'keyword_match_ratio': 0.666667,
        'rate_budget_ratio': 5.0,
        'freelancer_rating': 4.9,
        'freelancer_jss': 0.97,
        'proposal_word_count': 37.0
    }
    
    df_1 = pd.DataFrame([features_1])
    prob_1 = model.predict_proba(df_1)[0][1]
    print(f"Starting Probability (Case 1 Ideal): {prob_1*100:.2f}%")
    print("-" * 60)
    
    current_features = features_1.copy()
    
    # Swap features one by one and check probability
    for key in features_3.keys():
        if current_features[key] != features_3[key]:
            old_val = current_features[key]
            new_val = features_3[key]
            current_features[key] = new_val
            
            df_temp = pd.DataFrame([current_features])
            new_prob = model.predict_proba(df_temp)[0][1]
            diff = (new_prob - prob_1) * 100
            
            print(f"Swap {key}: {old_val} -> {new_val}")
            print(f"  New Probability: {new_prob*100:.2f}% (Shift: {new_prob*100 - prob_1*100:+.2f}%)")
            prob_1 = new_prob
            
    print("-" * 60)
    df_3 = pd.DataFrame([features_3])
    prob_3 = model.predict_proba(df_3)[0][1]
    print(f"Final Probability (Case 3 Overpriced): {prob_3*100:.2f}%")

if __name__ == "__main__":
    main()
