import os
import sys
import joblib
import io
from sklearn.tree import export_text

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def main():
    model = joblib.load("backend/proposal_ranker_model.joblib")
    
    features = [
        'text_cosine_similarity',
        'profile_job_similarity',
        'skill_overlap_ratio',
        'keyword_match_ratio',
        'rate_budget_ratio',
        'freelancer_rating',
        'freelancer_jss',
        'proposal_word_count'
    ]
    
    print("=== DECISION TREE 0 LOGIC ===")
    tree_0 = model.estimators_[0, 0]
    print(export_text(tree_0, feature_names=features))
    
    print("\n=== DECISION TREE 1 LOGIC ===")
    tree_1 = model.estimators_[1, 0]
    print(export_text(tree_1, feature_names=features))
    
    print("\n=== DECISION TREE 2 LOGIC ===")
    tree_2 = model.estimators_[2, 0]
    print(export_text(tree_2, feature_names=features))

if __name__ == "__main__":
    main()
