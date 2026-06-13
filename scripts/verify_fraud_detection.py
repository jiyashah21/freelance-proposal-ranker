import os
import sys
import asyncio

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.fraud_utils import verify_company_legitimacy

async def test_scam_job():
    print("Testing Scam Job Description...")
    company_name = "Online Typing Jobs Ltd"
    company_url = "http://typingworkfree.host.com"
    job_desc = (
        "We need a home typing worker for PDF to Word converter job. "
        "Earn ₹3000 to ₹5000 daily. No experience needed. "
        "Refundable security deposit of ₹999 required for registration. "
        "Contact @hr_typing_desk on Telegram to apply immediately."
    )
    
    result = await verify_company_legitimacy(company_name, company_url, job_desc)
    print("Result:", result)
    
    assert result["risk_level"] == "HIGH", f"Expected HIGH risk, got {result['risk_level']}"
    assert result["legitimacy_score"] < 40, f"Expected legitimacy score < 40, got {result['legitimacy_score']}"
    assert any("Telegram" in flag for flag in result["red_flags"]), "Expected Telegram red flag warning"
    assert any("deposit" in flag or "fee" in flag for flag in result["red_flags"]), "Expected fee red flag warning"
    print("Scam Job Test PASSED.\n")

async def test_legit_job():
    print("Testing Legitimate Corporate Job Description...")
    company_name = "Razorpay"
    company_url = "razorpay.com"
    job_desc = (
        "We are looking for a senior Python Backend Developer to join our core API payments team. "
        "Must have experience with Python, Django, REST APIs, and SQL. BTech or equivalent required."
    )
    
    result = await verify_company_legitimacy(company_name, company_url, job_desc)
    print("Result:", result)
    
    assert result["risk_level"] == "LOW", f"Expected LOW risk, got {result['risk_level']}"
    assert result["legitimacy_score"] >= 75, f"Expected legitimacy score >= 75, got {result['legitimacy_score']}"
    assert len(result["red_flags"]) == 0, f"Expected 0 red flags, got {result['red_flags']}"
    print("Legit Job Test PASSED.\n")

async def test_offline_fallback():
    print("Testing Offline Fallback DNS lookup failure...")
    company_name = "NonExistentFakeCompanyXYZ"
    company_url = "nonexistentfakecompanyxyz123.com"
    job_desc = "Standard developer posting."
    
    # This should fail DNS lookup but complete successfully without crashing
    result = await verify_company_legitimacy(company_name, company_url, job_desc)
    print("Result:", result)
    
    assert not any(note.startswith("DNS lookup resolved") for note in result["verification_notes"]), "Expected DNS lookup failure note"
    print("Offline Fallback Test PASSED.\n")

async def main():
    try:
        await test_scam_job()
        await test_legit_job()
        await test_offline_fallback()
        print("ALL SCENARIOS PASSED SUCCESSFULLY!")
    except AssertionError as e:
        print("TEST ASSERTION FAILED:", e)
        sys.exit(1)
    except Exception as e:
        print("UNEXPECTED ERROR DURING TESTING:", e)
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
