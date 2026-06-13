import os
import re
import socket
import urllib.parse
import joblib
import httpx
from bs4 import BeautifulSoup

# Global cache for fraud model and vectorizer
_fraud_model = None
_fraud_vectorizer = None

def load_fraud_artifacts():
    global _fraud_model, _fraud_vectorizer
    if _fraud_model is not None and _fraud_vectorizer is not None:
        return True
        
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "fraud_classifier.joblib")
    vectorizer_path = os.path.join(base_dir, "fraud_vectorizer.joblib")
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            _fraud_model = joblib.load(model_path)
            _fraud_vectorizer = joblib.load(vectorizer_path)
            return True
        except Exception as e:
            print(f"Error loading fraud model artifacts: {e}")
    return False

async def check_web_presence(company_name: str) -> tuple[bool, str]:
    """
    Search DuckDuckGo to verify if the company has a LinkedIn or Glassdoor presence.
    Handles network errors gracefully for offline validation support.
    """
    if not company_name or company_name.lower() in ["unknown", "na", "n/a", "none", "company"]:
        return False, "Invalid company name for search"
        
    query = f"{company_name} linkedin OR glassdoor"
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    try:
        # Use short timeout (3s) to prevent blocking if offline or blocked
        async with httpx.AsyncClient(timeout=3.0, follow_redirects=True) as client:
            response = await client.get(url, headers=headers)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, "html.parser")
                links = soup.find_all("a", href=True)
                for link in links:
                    href = link["href"].lower()
                    if "linkedin.com/company" in href or "glassdoor.com" in href:
                        return True, "Verified profile link found on web search results"
                return False, "No verified social profiles found in search results"
            else:
                return False, f"Search query skipped: Search engine returned status code {response.status_code}"
    except Exception as e:
        # Graceful fallback for network issues / rate limiting
        return False, f"Search query skipped: {str(e)}"

async def verify_company_legitimacy(company_name: str, company_url: str, job_description: str = "") -> dict:
    """
    Performs multi-step authentication:
    1. Runs ML classifier on job description text
    2. Runs DNS lookup on company URL domain
    3. Flags generic domains and free hosts
    4. Searches DuckDuckGo for LinkedIn/Glassdoor presence
    5. Evaluates text scan keywords for common scams (Telegram, Western Union checks, security deposits)
    """
    load_fraud_artifacts()
    
    red_flags = []
    verification_notes = []
    
    # 1. ML Classifier Assessment
    fraud_prob = 0.0
    if job_description.strip() and _fraud_model is not None and _fraud_vectorizer is not None:
        try:
            features = _fraud_vectorizer.transform([job_description])
            fraud_prob = float(_fraud_model.predict_proba(features)[0][1])
            verification_notes.append(f"ML Fraud Classifier calculated scam probability of {round(fraud_prob * 100, 1)}%.")
        except Exception as e:
            verification_notes.append(f"ML Classifier evaluation error: {str(e)}")
    else:
        if _fraud_model is None:
            verification_notes.append("ML Fraud Classifier is currently unavailable; using heuristic scan fallback.")
            
    # 2. Domain & DNS Verification
    domain = ""
    dns_resolved = False
    is_free_domain = False
    
    free_domains = {
        "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "protonmail.com", "aol.com",
        "zoho.com", "yandex.com", "mail.com", "gmx.com", "icloud.com", "live.com", "msn.com"
    }
    
    if company_url.strip():
        # Clean URL and extract domain
        url_clean = company_url.strip()
        if not url_clean.startswith(("http://", "https://")):
            url_clean = "https://" + url_clean
        try:
            parsed = urllib.parse.urlparse(url_clean)
            domain = parsed.netloc or parsed.path
            if ":" in domain:
                domain = domain.split(":")[0]
            if domain.startswith("www."):
                domain = domain[4:]
                
            # Free Domain Check
            if domain.lower() in free_domains:
                is_free_domain = True
                red_flags.append("Company website points to a free generic email/hosting host (e.g. Gmail/Yahoo).")
                verification_notes.append(f"Website domain '{domain}' identified as free generic host.")
            else:
                # DNS Resolution Lookup
                try:
                    # Resolve domain IP
                    ip = socket.gethostbyname(domain)
                    dns_resolved = True
                    verification_notes.append(f"DNS lookup resolved successfully for '{domain}' to IP {ip}.")
                except socket.gaierror:
                    # Could be offline or invalid domain
                    dns_resolved = False
                    red_flags.append("Website domain DNS lookup failed (domain might be unregistered or offline).")
                    verification_notes.append(f"DNS lookup failed for '{domain}'. Host is unreachable.")
                except Exception as e:
                    dns_resolved = False
                    verification_notes.append(f"DNS lookup error for '{domain}': {str(e)}")
        except Exception as e:
            verification_notes.append(f"Failed to parse company URL '{company_url}': {str(e)}")
    else:
        red_flags.append("No company website URL provided for domain verification.")
        
    # 3. Web & Social Presence Cross-Validation
    social_found = False
    search_msg = "Skipped"
    if company_name.strip():
        social_found, search_msg = await check_web_presence(company_name)
        verification_notes.append(f"Web Presence Audit: {search_msg}.")
        if not social_found:
            if "skipped" in search_msg.lower():
                verification_notes.append("DuckDuckGo public index lookup timed out. Safety score is not penalized for network offline mode.")
            else:
                red_flags.append("No verified company profile detected on LinkedIn or Glassdoor.")
    else:
        verification_notes.append("Web presence audit skipped because company name is empty.")
        
    # 4. Job Description Word/Phrase Scan Heuristics
    text_lower = job_description.lower()
    
    # Telegram Check
    telegram_match = re.search(r'\b(telegram|t\.me/|tg:|@\w+)\b', text_lower)
    if telegram_match and "gmail.com" not in telegram_match.group(0):
        # Filter out emails that might have @
        has_tg = False
        if "telegram" in text_lower or "t.me" in text_lower or "tg:" in text_lower:
            has_tg = True
        else:
            # Check if there is @handle not inside email
            handles = re.findall(r'@\w+', text_lower)
            for h in handles:
                # Make sure it's not email (e.g. user@domain)
                if not re.search(r'\w+@\w+', text_lower):
                    has_tg = True
        if has_tg:
            red_flags.append("Job redirects communication to Telegram, a common freelancer scam vector.")
            
    # WhatsApp Check
    whatsapp_match = re.search(r'\b(whatsapp|wa\.me|whatsapp number|\+91\s*[6-9]\d{9})\b', text_lower)
    if whatsapp_match:
        red_flags.append("Job redirects communication to WhatsApp numbers instead of official portal hiring systems.")
        
    # Deposit Fees Check
    deposit_match = re.search(r'(security deposit|registration fee|refundable fee|insurance fee|mandatory training|activation fee|pay rs|pay ₹|deposit fee)', text_lower)
    if deposit_match:
        red_flags.append("Job requests upfront registration, training, or security insurance deposit fee.")
        
    # Western Union Check
    wu_match = re.search(r'(western union|cash.*check|cashing.*check|send.*check|office equipment|setup equipment)', text_lower)
    if wu_match:
        red_flags.append("Job references buying work-from-home office setup equipment through check cashing or Western Union.")
        
    # Data entry typing scam matches
    typing_match = re.search(r'(pdf to word|captcha entry|form filling|copy-paste job|typing work|earn.*daily.*no experience)', text_lower)
    if typing_match and "developer" not in text_lower and "engineer" not in text_lower:
        red_flags.append("Job description matches typical 'high-pay, no-skill' data entry or typing scam templates.")
        
    # 5. Combined Score Formulation (0% - 100%)
    score = 100.0
    
    # Deduct for ML classifier probability
    if fraud_prob > 0.1:
        score -= min(40.0, fraud_prob * 80.0)
        
    # Deduct for Text Scan Warnings
    if "Telegram" in "".join(red_flags):
        score -= 25.0
    if "WhatsApp" in "".join(red_flags):
        score -= 15.0
    if "deposit" in "".join(red_flags) or "fee" in "".join(red_flags):
        score -= 30.0
    if "Western Union" in "".join(red_flags) or "check" in "".join(red_flags):
        score -= 30.0
    if "data entry" in "".join(red_flags) or "typing scam" in "".join(red_flags):
        score -= 15.0
        
    # Deduct for Domain Warnings
    if not company_url.strip():
        score -= 10.0
    elif is_free_domain:
        score -= 25.0
    elif not dns_resolved:
        score -= 20.0
        
    # Deduct for Social Presence Warning
    if company_name.strip() and not social_found:
        # Only penalize if we successfully queried but found nothing
        if "skipped" not in search_msg.lower():
            score -= 15.0
            
    # Bounded score
    score = max(0.0, min(100.0, score))
    
    # Assign Risk Level
    if score >= 75.0:
        risk_level = "LOW"
    elif score >= 40.0:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"
        
    return {
        "fraud_probability": round(fraud_prob * 100, 1),
        "legitimacy_score": round(score, 1),
        "risk_level": risk_level,
        "red_flags": red_flags,
        "verification_notes": verification_notes
    }
