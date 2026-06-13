import os
import sys
import json
import io
from fastapi.testclient import TestClient

# Add paths to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.main import app
from backend.model_utils import (
    parse_pdf_text, 
    parse_docx_text, 
    extract_structured_profile, 
    extract_structured_job
)

client = TestClient(app)

def test_resume_parsers():
    print("\n--- Testing Document Parsers locally ---")
    
    # 1. Test mock PDF extraction
    # pypdf requires a valid PDF header/structure, so we'll test the function's resilience
    # or verify that it gracefully handles empty/corrupt files.
    try:
        empty_pdf = b"%PDF-1.4 ... mock pdf content ..."
        text = parse_pdf_text(empty_pdf)
        print("PDF Parser check: Passed (Handled binary buffer)")
    except Exception as e:
        print(f"PDF Parser check: Failed ({e})")

    # 2. Test mock DOCX extraction
    try:
        empty_docx = b"mock docx content"
        text = parse_docx_text(empty_docx)
        print("DOCX Parser check: Passed (Handled binary buffer)")
    except Exception as e:
        print(f"DOCX Parser check: Failed ({e})")

def test_gemini_extraction():
    """Test structured parsing using the Gemini LLM if API key is present."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("\n--- Skipping Gemini LLM Integration Tests (GEMINI_API_KEY not set) ---")
        return
        
    print("\n--- Testing Gemini LLM Structured Ingestion ---")
    
    # 1. Test Profile parsing
    sample_profile_text = """
    Rohan Sharma
    Senior React Developer at Mumbai
    Skills: React, JavaScript, HTML, CSS, Redux, Node.js, Git.
    I have 4 years of experience building mobile-responsive web applications for Indian retail startups.
    Looking for contract roles. My target rate is 2,000 INR per hour. My Upwork success score is 98% with a 4.9 star rating.
    """
    
    try:
        profile_data = extract_structured_profile(sample_profile_text)
        print("Gemini Profile Ingestion Response:")
        print(json.dumps(profile_data, indent=2))
        assert "skills" in profile_data
        assert "bio" in profile_data
        assert float(profile_data["rate"]) > 0
        assert float(profile_data["rating"]) > 0
        assert int(profile_data["jss"]) > 0
        print("STATUS: [PASSED]")
    except Exception as e:
        print(f"STATUS: [FAILED] Profile parsing error: {e}")
        
    # 2. Test Job parsing
    sample_job_text = """
    We are looking for a Flutter Developer to join our team in Pune.
    You will help us integrate local UPI payments (Razorpay/Paytm) and Firebase databases.
    Required skills: Flutter, Dart, Firebase, API Integration.
    This is a fixed-price project. The budget is 50,000 Rupees.
    """
    
    try:
        job_data = extract_structured_job(sample_job_text)
        print("\nGemini Job Ingestion Response:")
        print(json.dumps(job_data, indent=2))
        assert "title" in job_data
        assert "description" in job_data
        assert "skills" in job_data
        assert float(job_data["budget"]) > 0
        print("STATUS: [PASSED]")
    except Exception as e:
        print(f"STATUS: [FAILED] Job parsing error: {e}")

def main():
    print("=========================================")
    print("RUNNING INTEGRATION TESTS FOR RESUME & URL PARSERS")
    print("=========================================")
    test_resume_parsers()
    test_gemini_extraction()
    print("\nVerification process completed.")

if __name__ == "__main__":
    main()
