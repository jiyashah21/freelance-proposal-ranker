import joblib
import pandas as pd
import sys
import os
import io

# Force stdout to UTF-8 to prevent encoding crashes on Windows consoles
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Add root folder to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.model_utils import evaluate_proposal

# Load model artifacts
model = joblib.load('backend/proposal_ranker_model.joblib')
vec = joblib.load('backend/vectorizers.joblib')

RANDOM_CASES = [
    {
        "name": "Case 1: The Quantum Baker (Total Profile/Skill Mismatch)",
        "job_title": "Logo Designer for Local Bakery",
        "job_description": "We need a clean logo designed in Figma or Illustrator for our new bakery shop in Pune. Needs to look professional and welcoming.",
        "job_skills": "Figma, Adobe Illustrator, Logo Design",
        "job_budget": 1500.0,
        "freelancer_skills": "Quantum Physics, Qiskit, Python, Cryogenics, Superconductors",
        "freelancer_bio": "I am a PhD candidate in Quantum Computing from IISc Bengaluru. Expert in writing quantum algorithms using Python and cooling superconductors to 0.01 Kelvin.",
        "freelancer_rate": 50000.0,  # Bidding ₹50k on a ₹1500 job
        "freelancer_rating": 5.0,
        "freelancer_jss": 0.99,
        "proposal_text": "Hello client, I see you need a logo for a bakery. While I don't design logos, I can write a Python script on a IBM quantum computer to simulate the molecular structure of your bread dough at near absolute zero. This will optimize your baking temperature. Please hire me. Best, Scientist."
    },
    {
        "name": "Case 2: The Delhi 'Bhai' Hinglish Dev (Slang but Skills Match)",
        "job_title": "React Developer for Mumbai D2C E-Commerce",
        "job_description": "We need an experienced React developer to build an e-commerce storefront for our Mumbai-based D2C brand. Must have experience with React, Tailwind CSS, and API integration.",
        "job_skills": "React, JavaScript, HTML, CSS, Tailwind",
        "job_budget": 40000.0,
        "freelancer_skills": "React, JavaScript, CSS, HTML, Tailwind",
        "freelancer_bio": "Hey, I'm Rohan. I'm a frontend engineer based in Delhi. BTech. React and CSS are my bread and butter.",
        "freelancer_rate": 35000.0,
        "freelancer_rating": 4.8,
        "freelancer_jss": 0.95,
        "proposal_text": "Bhai, saw your e-commerce storefront job. Budget of ₹40k is decent, deal lock karein? I am expert in React and Node.js. E-commerce site to baaye hath ka khel hai. Tailwind and React CSS files clean rakhta hoon. Check my work: github.com/delhidev. Let's catch up on call. Cheers!"
    },
    {
        "name": "Case 3: The 100x Overpriced Bid",
        "job_title": "SEO Blog Writer for Indian Fintech Startup",
        "job_description": "Looking for an Indian content writer to produce 4 high-quality SEO-optimized articles per month about personal finance.",
        "job_skills": "SEO, Copywriting, Blog Writing",
        "job_budget": 5000.0,
        "freelancer_skills": "SEO, Copywriting, Blog Writing",
        "freelancer_bio": "I am a senior finance writer based in Mumbai. I write high-ranking financial blogs.",
        "freelancer_rate": 500000.0,  # Bidding ₹5 Lakhs on a ₹5,000 job!
        "freelancer_rating": 4.9,
        "freelancer_jss": 0.98,
        "proposal_text": "Hello, I will write the 4 high-quality articles about mutual funds and taxation. I write engaging, research-backed blogs. I have attached my past articles. Let's discuss."
    },
    {
        "name": "Case 4: Pure Keyboard Mash / Gibberish",
        "job_title": "asdfasdfasdf",
        "job_description": "xyz qwerty 123",
        "job_skills": "xyz",
        "job_budget": 1.0,
        "freelancer_skills": "abc",
        "freelancer_bio": "lorem ipsum dolor sit amet",
        "freelancer_rate": 999999.0,
        "freelancer_rating": 1.0,
        "freelancer_jss": 0.1,
        "proposal_text": "bla bla bla lorem ipsum asdfasdf"
    }
]

def run_tests():
    print("Evaluating Model Against Random/Bizarre Test Cases...")
    print("=" * 60)
    
    for case in RANDOM_CASES:
        print(f"\n{case['name']}")
        print("-" * 50)
        print(f"Job: {case['job_title']} (Budget: INR {case['job_budget']})")
        print(f"Bid: INR {case['freelancer_rate']} | Rating: {case['freelancer_rating']} | JSS: {case['freelancer_jss']}")
        
        res = evaluate_proposal(
            job_title=case['job_title'],
            job_description=case['job_description'],
            job_skills=case['job_skills'],
            job_budget=case['job_budget'],
            freelancer_skills=case['freelancer_skills'],
            freelancer_bio=case['freelancer_bio'],
            freelancer_rate=case['freelancer_rate'],
            freelancer_rating=case['freelancer_rating'],
            freelancer_jss=case['freelancer_jss'],
            proposal_text=case['proposal_text'],
            model=model,
            vectorizer=vec
        )
        
        print(f"-> Predicted Win Probability: {res['success_probability']}%")
        print(f"-> Sub-scores: {res['scores']}")
        print(f"-> Key Metrics: Similarity={res['metrics']['similarity']}, SkillOverlap={res['metrics']['skill_overlap']}, RateRatio={res['metrics']['rate_budget_ratio']}x")
        print("-> Diagnostic Suggestions:")
        for sugg in res['suggestions']:
            print(f"   * {sugg}")
        print("=" * 60)

if __name__ == "__main__":
    run_tests()
