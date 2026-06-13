import urllib.request
import json
import sys

URL = "http://127.0.0.1:8000/api/evaluate"

HIGH_MATCH = {
    "job_title": "React Developer for Mumbai D2C E-Commerce",
    "job_description": "We need an experienced React developer to build an e-commerce storefront for our Mumbai-based D2C brand. Must have experience with React, Tailwind CSS, and API integration. Looking for clean code and responsive mobile design.",
    "job_skills": "React, JavaScript, HTML, CSS, Tailwind",
    "job_budget": 40000.0,
    "freelancer_skills": "React, JavaScript, CSS, HTML, Node.js, Git, Tailwind",
    "freelancer_bio": "Passionate full-stack developer based in Bengaluru with 4 years of experience building modern web apps. Worked with top Indian startups like Razorpay and Zerodha. Expert in React, Node.js, and Tailwind CSS.",
    "freelancer_rate": 35000.0,
    "freelancer_rating": 4.9,
    "freelancer_jss": 0.98,
    "proposal_text": "Hello! I read your post about needing a React Developer to build an e-commerce storefront for your D2C brand in Mumbai. I am a developer based in Bengaluru with extensive experience in React and Tailwind CSS, which matches your requirements perfectly. I recently built a modern storefront with a fast checkout flow and fully responsive product cards. I see you need Tailwind CSS - I use this for all my projects to ensure lightweight, pixel-perfect styling. I can complete this within your budget of ₹40,000. Here is a link to my portfolio: github.com/dev-portfolio. Would you be open to a quick call this week to discuss the details? Dhanyavad!"
}

LOW_MATCH = {
    "job_title": "Python Machine Learning Developer (Agri-tech)",
    "job_description": "Looking for an ML expert to help build a crop yield predictive model using soil and weather data. Must be proficient in Python, Scikit-learn, and Pandas.",
    "job_skills": "Python, Machine Learning, Pandas, Scikit-Learn",
    "job_budget": 150000.0,
    "freelancer_skills": "Figma, Adobe XD, Wireframing, SaaS Design",
    "freelancer_bio": "UI/UX designer from Mumbai with 5+ years of experience. I design user-centered SaaS products and dashboards in Figma.",
    "freelancer_rate": 120000.0,
    "freelancer_rating": 4.2,
    "freelancer_jss": 0.82,
    "proposal_text": "Hi, I saw your job post. I am an expert designer based in Mumbai. I can design a clean logo and beautiful Figma layouts for your application. Please check my profile and award me this project. Thank you."
}

def make_post_request(payload):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        URL, 
        data=data, 
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            res_body = response.read().decode('utf-8')
            return json.loads(res_body)
    except Exception as e:
        print(f"HTTP Request failed: {e}")
        if hasattr(e, 'read'):
            print(f"Error Details: {e.read().decode('utf-8')}")
        return None

def main():
    print("Testing Live API Endpoints (Indian Localization)...")
    
    # 1. Test High Match
    print("\n--- Testing High Match Case ---")
    res_high = make_post_request(HIGH_MATCH)
    if res_high:
        print(f"Win Probability: {res_high['success_probability']}%")
        print(f"Scores: {res_high['scores']}")
        print(f"Recommendations Count: {len(res_high['analysis']['recommendations'])}")
        for sugg in res_high['analysis']['recommendations']:
            print(f" - {sugg}")
    else:
        sys.exit(1)
        
    # 2. Test Low Match
    print("\n--- Testing Low Match Case ---")
    res_low = make_post_request(LOW_MATCH)
    if res_low:
        print(f"Win Probability: {res_low['success_probability']}%")
        print(f"Scores: {res_low['scores']}")
        print(f"Recommendations Count: {len(res_low['analysis']['recommendations'])}")
        for sugg in res_low['analysis']['recommendations']:
            print(f" - {sugg}")
    else:
        sys.exit(1)
        
    print("\nAPI Integration and Model inference check: PASSED!")

if __name__ == "__main__":
    main()
