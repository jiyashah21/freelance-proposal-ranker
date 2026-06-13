import os
import sys
import joblib
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Add current folder and root folder to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model_utils import (
    evaluate_proposal, 
    parse_pdf_text, 
    parse_docx_text, 
    scrape_url_text, 
    extract_structured_profile, 
    extract_structured_job
)
from fraud_utils import verify_company_legitimacy, load_fraud_artifacts

app = FastAPI(title="Freelance Proposal Ranker API")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and vectorizer
model = None
vectorizer = None

@app.on_event("startup")
def load_artifacts():
    global model, vectorizer
    model_path = os.path.join(os.path.dirname(__file__), "proposal_ranker_model.joblib")
    vectorizer_path = os.path.join(os.path.dirname(__file__), "vectorizers.joblib")
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("WARNING: Model artifacts not found. Please train the model first by running scripts/train_model.py")
    else:
        try:
            model = joblib.load(model_path)
            vectorizer = joblib.load(vectorizer_path)
            print("Model and Vectorizer loaded successfully.")
        except Exception as e:
            print(f"Error loading model artifacts: {e}")
            
    # Load fraud artifacts
    success = load_fraud_artifacts()
    if success:
        print("Fraud detection model and vectorizer loaded successfully.")
    else:
        print("WARNING: Fraud detection artifacts not found or failed to load. Run training scripts first.")

class ProposalInput(BaseModel):
    job_title: str = Field(..., example="React Developer for E-Commerce Site")
    job_description: str = Field(..., example="We need an experienced React developer to build an e-commerce storefront. Must have experience with React, Tailwind CSS, and API integration.")
    job_skills: str = Field(..., example="React, JavaScript, HTML, CSS, Tailwind")
    job_budget: float = Field(..., example=500.0)
    freelancer_skills: str = Field(..., example="React, JavaScript, CSS, HTML")
    freelancer_bio: str = Field(..., example="Passionate frontend developer with 3 years of experience. Expert in React and responsive CSS layouts.")
    freelancer_rate: float = Field(..., example=450.0)
    freelancer_rating: float = Field(..., example=4.9)
    freelancer_jss: float = Field(..., example=0.98)
    proposal_text: str = Field(..., example="Hello! I read your post about needing a React Developer. I have extensive experience with React and CSS. I've built similar storefronts in the past and would love to help you.")

@app.post("/api/evaluate")
async def evaluate(payload: ProposalInput):
    global model, vectorizer
    if model is None or vectorizer is None:
        # Try to reload on-the-fly in case it was just trained
        load_artifacts()
        if model is None or vectorizer is None:
            raise HTTPException(
                status_code=503, 
                detail="Model artifacts are not loaded. Run training script first."
            )
            
    try:
        results = evaluate_proposal(
            job_title=payload.job_title,
            job_description=payload.job_description,
            job_skills=payload.job_skills,
            job_budget=payload.job_budget,
            freelancer_skills=payload.freelancer_skills,
            freelancer_bio=payload.freelancer_bio,
            freelancer_rate=payload.freelancer_rate,
            freelancer_rating=payload.freelancer_rating,
            freelancer_jss=payload.freelancer_jss,
            proposal_text=payload.proposal_text,
            model=model,
            vectorizer=vectorizer
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.post("/api/evaluate-competitors")
async def evaluate_competitors(payload: ProposalInput):
    global model, vectorizer
    if model is None or vectorizer is None:
        load_artifacts()
        if model is None or vectorizer is None:
            raise HTTPException(
                status_code=503, 
                detail="Model artifacts are not loaded. Run training script first."
            )
            
    try:
        # 1. Evaluate user's proposal
        user_result = evaluate_proposal(
            job_title=payload.job_title,
            job_description=payload.job_description,
            job_skills=payload.job_skills,
            job_budget=payload.job_budget,
            freelancer_skills=payload.freelancer_skills,
            freelancer_bio=payload.freelancer_bio,
            freelancer_rate=payload.freelancer_rate,
            freelancer_rating=payload.freelancer_rating,
            freelancer_jss=payload.freelancer_jss,
            proposal_text=payload.proposal_text,
            model=model,
            vectorizer=vectorizer
        )
        
        # 2. Load competitor database
        import pandas as pd
        real_freelancers_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "real_freelancers.csv"
        )
        if not os.path.exists(real_freelancers_path):
            raise HTTPException(status_code=404, detail="Competitor database not found.")
            
        comp_df = pd.read_csv(real_freelancers_path)
        
        # 3. Select relevant competitors based on skill overlap
        job_skills_set = set([s.strip().lower() for s in payload.job_skills.split(',') if s.strip()])
        
        def count_overlap(row):
            comp_skills = set([s.strip().lower() for s in str(row['skills']).split(',') if s.strip()])
            return len(job_skills_set & comp_skills)
            
        comp_df['overlap_count'] = comp_df.apply(count_overlap, axis=1)
        
        # Sort by overlap count and pick top 4.
        matching_comps = comp_df.sort_values(by='overlap_count', ascending=False).head(4).to_dict(orient='records')
        
        # If we got fewer than 4, pad with random ones
        if len(matching_comps) < 4:
            all_names = [c['name'] for c in matching_comps]
            extra_comps = comp_df[~comp_df['name'].isin(all_names)].sample(4 - len(matching_comps)).to_dict(orient='records')
            matching_comps.extend(extra_comps)
            
        # 4. Simulate proposals and run model for each competitor
        leaderboard = []
        
        # Add user first
        leaderboard.append({
            "name": "You",
            "city": "Custom",
            "rate": payload.freelancer_rate,
            "rating": payload.freelancer_rating,
            "jss": int(payload.freelancer_jss * 100),
            "skill_overlap": int(user_result['metrics']['skill_overlap'] * 100),
            "score": user_result['success_probability'],
            "is_user": True
        })
        
        for comp in matching_comps:
            # Generate proposal text
            comp_skills_list = [s.strip().lower() for s in str(comp['skills']).split(',') if s.strip()]
            shared_skills = list(job_skills_set & set(comp_skills_list))
            shared_str = ", ".join(shared_skills[:3]) if shared_skills else "requirements"
            
            if comp['jss'] >= 0.95:
                proposal_text = f"Hi, I saw your post for a {payload.job_title}. I am based in {comp['city']} and have worked with startups here. I specialize in {shared_str} and write clean, responsive interfaces. Let me know if you want to chat. Best!"
            else:
                proposal_text = f"Hello, I am applying for this job. I have matching skills in {shared_str}. I will complete it on time and in cheap price. Check my profile."
                
            comp_result = evaluate_proposal(
                job_title=payload.job_title,
                job_description=payload.job_description,
                job_skills=payload.job_skills,
                job_budget=payload.job_budget,
                freelancer_skills=comp['skills'],
                freelancer_bio=comp['bio'],
                freelancer_rate=comp['rate'],
                freelancer_rating=comp['rating'],
                freelancer_jss=comp['jss'],
                proposal_text=proposal_text,
                model=model,
                vectorizer=vectorizer
            )
            
            leaderboard.append({
                "name": comp['name'],
                "city": comp['city'],
                "rate": float(comp['rate']),
                "rating": float(comp['rating']),
                "jss": int(comp['jss'] * 100),
                "skill_overlap": int(comp_result['metrics']['skill_overlap'] * 100),
                "score": comp_result['success_probability'],
                "is_user": False
            })
            
        # 5. Calculate relative probability of winning
        total_scores = sum([item['score'] for item in leaderboard])
        if total_scores == 0:
            total_scores = 1.0
            
        for item in leaderboard:
            item['relative_prob'] = round((item['score'] / total_scores) * 100, 1)
            
        # Sort leaderboard by score (descending)
        leaderboard.sort(key=lambda x: x['score'], reverse=True)
        
        # Find user's rank
        user_rank = 1
        for idx, item in enumerate(leaderboard):
            if item['is_user']:
                user_rank = idx + 1
                break
                
        # 6. Generate competitive insights
        competitor_rates = [item['rate'] for item in leaderboard if not item['is_user']]
        avg_competitor_rate = sum(competitor_rates) / len(competitor_rates) if competitor_rates else 0.0
        
        insights = []
        if payload.freelancer_rate > avg_competitor_rate * 1.2:
            insights.append(f"Your bid (₹{payload.freelancer_rate}) is significantly higher than the average competitor bid of ₹{int(avg_competitor_rate)}. Try lowering your rate to around ₹{int(avg_competitor_rate * 1.1)} to be more competitive.")
        elif payload.freelancer_rate < avg_competitor_rate * 0.7:
            insights.append(f"Your bid (₹{payload.freelancer_rate}) is much lower than the competitors' average (₹{int(avg_competitor_rate)}). While cheap, this might signal a lack of experience. Ensure your proposal details your value clearly.")
        else:
            insights.append(f"Your pricing (₹{payload.freelancer_rate}) is well-aligned with the market average of ₹{int(avg_competitor_rate)}.")
            
        top_competitor = leaderboard[0] if leaderboard[0]['name'] != 'You' else (leaderboard[1] if len(leaderboard) > 1 else None)
        if top_competitor:
            insights.append(f"Your top competitor is {top_competitor['name']} from {top_competitor['city']} who has a {top_competitor['score']}% fit score (Rate: ₹{int(top_competitor['rate'])}, JSS: {top_competitor['jss']}%). To beat them, focus on highlighting your unique skills in the cover letter and double-checking that your JSS and rating are highlighted.")
            
        return {
            "user_rank": user_rank,
            "total_applicants": len(leaderboard),
            "relative_probability": next(item['relative_prob'] for item in leaderboard if item['is_user']),
            "leaderboard": leaderboard,
            "insights": insights
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Competitor evaluation error: {str(e)}")

class LegitimacyInput(BaseModel):
    company_name: str = Field(..., example="Tech Corp")
    company_url: str = Field(..., example="techcorp.com")
    job_description: str = Field("", example="Looking for software engineer...")
    
@app.post("/api/check-legitimacy")
async def check_legitimacy(payload: LegitimacyInput):
    try:
        results = await verify_company_legitimacy(
            company_name=payload.company_name,
            company_url=payload.company_url,
            job_description=payload.job_description
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Legitimacy scan error: {str(e)}")



@app.post("/api/import-profile-file")
async def import_profile_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        filename = file.filename.lower()
        
        if filename.endswith(".pdf"):
            text = parse_pdf_text(contents)
        elif filename.endswith(".docx"):
            text = parse_docx_text(contents)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload PDF or DOCX.")
            
        if not text:
            raise HTTPException(status_code=422, detail="Failed to extract any text from the document.")
            
        structured_data = extract_structured_profile(text)
        return structured_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse resume: {str(e)}")



class TextPayload(BaseModel):
    text: str

@app.post("/api/import-job-text")
async def import_job_text(payload: TextPayload):
    try:
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="Text payload cannot be empty.")
        structured_data = extract_structured_job(payload.text)
        return structured_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse job text: {str(e)}")

@app.post("/api/import-profile-text")
async def import_profile_text(payload: TextPayload):
    try:
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="Text payload cannot be empty.")
        structured_data = extract_structured_profile(payload.text)
        return structured_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse profile text: {str(e)}")

# Mount frontend static files
# Uses absolute path calculation so it works from any directory
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
frontend_dir = os.path.join(base_dir, "frontend")

if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
else:
    print(f"WARNING: Frontend static directory not found at {frontend_dir}")
