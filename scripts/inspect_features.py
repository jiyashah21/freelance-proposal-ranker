import os
import sys
import joblib
import pandas as pd
import io

# Force UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from backend.model_utils import extract_features

def main():
    model_path = 'backend/proposal_ranker_model.joblib'
    vectorizer_path = 'backend/vectorizers.joblib'
    
    model = joblib.load(model_path)
    vec = joblib.load(vectorizer_path)
    
    # 5 test cases
    TEST_CASES = [
        {
            "id": 1,
            "name": "Case 1: Ideal",
            "job_title": "React Developer",
            "job_description": "We are looking for an experienced React developer to build our frontend dashboard. You should have strong skills in React and Tailwind CSS. The budget is fixed at ₹40,000.",
            "job_skills": "React, Tailwind, CSS, JavaScript, HTML",
            "job_budget": 40000.0,
            "freelancer_skills": "React, Tailwind, CSS, JavaScript, HTML, Node.js",
            "freelancer_bio": "Expert frontend engineer with 5 years of experience specializing in React and Tailwind CSS. I have built several e-commerce storefronts and dashboards.",
            "freelancer_rate": 35000.0,
            "freelancer_rating": 4.9,
            "freelancer_jss": 0.98,
            "proposal_text": "Hi, I am an expert React developer. I saw your job description looking for someone with React and Tailwind CSS experience. I have built several dashboard products with React and Tailwind. I can deliver this under your budget at ₹35,000. Here is a link to my portfolio: github.com/react-portfolio. Let's discuss further."
        },
        {
            "id": 2,
            "name": "Case 2: Mismatch",
            "job_title": "Python Machine Learning Developer",
            "job_description": "We need a machine learning developer to train a crop yield prediction model using Python, scikit-learn, and pandas. Budget is ₹150,000.",
            "job_skills": "Python, Machine Learning, Scikit-Learn, Pandas",
            "job_budget": 150000.0,
            "freelancer_skills": "Figma, Adobe XD, Logo Design, Graphic Design",
            "freelancer_bio": "Professional UI/UX designer and graphic designer. I design high-fidelity logos, flyers, and SaaS wireframes using Figma.",
            "freelancer_rate": 120000.0,
            "freelancer_rating": 4.5,
            "freelancer_jss": 0.88,
            "proposal_text": "Hi, I can design a clean logo and beautiful graphics for your project. I specialize in Figma and Adobe Illustrator. While I don't build machine learning models, I can design a great user interface for your crop application. Let's work together!"
        },
        {
            "id": 3,
            "name": "Case 3: Overpriced",
            "job_title": "SEO Copywriter",
            "job_description": "Looking for a content writer to write 4 high-quality SEO-optimized articles about finance. The budget is ₹5,000.",
            "job_skills": "SEO, Copywriting, Blog Writing",
            "job_budget": 5000.0,
            "freelancer_skills": "SEO, Copywriting, Blog Writing, Technical Writing",
            "freelancer_bio": "Experienced finance content writer. I specialize in SEO optimization and copywriting for blogs and web content.",
            "freelancer_rate": 500000.0,
            "freelancer_rating": 4.9,
            "freelancer_jss": 0.97,
            "proposal_text": "Hello, I would love to write the 4 high-quality SEO-optimized articles about finance for your startup. I am highly experienced in personal finance copywriting and SEO keyword research. I have written similar financial blogs in the past and can deliver high-quality, engaging content that ranks on Google. I will research the latest mutual fund trends and structure the articles for readability. Let's discuss your requirements on a quick call. Best regards."
        },
        {
            "id": 4,
            "name": "Case 4: Lazy",
            "job_title": "Flutter Developer",
            "job_description": "Looking for a Flutter developer to build a mobile app with UPI payment integration. Budget is ₹80,000.",
            "job_skills": "Flutter, Dart, Firebase, API Integration",
            "job_budget": 80000.0,
            "freelancer_skills": "Flutter, Dart, Firebase, API Integration",
            "freelancer_bio": "Senior Flutter developer with 4 years of experience building Android and iOS apps. Expert in state management and API integrations.",
            "freelancer_rate": 75000.0,
            "freelancer_rating": 4.8,
            "freelancer_jss": 0.96,
            "proposal_text": "Hi, I can do this project. Open chat to discuss. Thanks."
        },
        {
            "id": 5,
            "name": "Case 5: Gibberish",
            "job_title": "asdfasdf",
            "job_description": "asdfasdf asdfasdf",
            "job_skills": "asdfasdf",
            "job_budget": 1.0,
            "freelancer_skills": "qwerty",
            "freelancer_bio": "qwerty qwerty",
            "freelancer_rate": 99999.0,
            "freelancer_rating": 1.0,
            "freelancer_jss": 0.10,
            "proposal_text": "asdfasdf qwerty qwerty asdfasdf"
        }
    ]
    
    df = pd.DataFrame(TEST_CASES)
    features = extract_features(df, vec)
    
    print("Features extracted for the 5 cases:")
    print(features.to_string())
    
    # Predict probabilities
    probs = model.predict_proba(features)[:, 1]
    for idx, p in enumerate(probs):
        print(f"{TEST_CASES[idx]['name']}: Win Prob = {p*100:.2f}%")

if __name__ == "__main__":
    main()
