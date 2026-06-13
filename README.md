# PitchFit India - Freelance Proposal Ranker & Client Legitimacy Scanner

PitchFit India is a tool designed to help Indian freelancers write better proposals and avoid online job scams. It combines machine learning classifiers, text similarity metrics, and an active security audit engine to rank proposals against tech competitors and scan clients for red flags.

---

## Key Features

*   **Proposal Ranking Engine**: Evaluates your cover letter and profile against a target job using a regularized Gradient Boosting classifier.
*   **Competitor Simulator**: Matches your pitch against 19 real-world Indian freelance developer/designer profiles to calculate your relative win share and rank.
*   **Client Legitimacy & Scam Scanner**: Analyzes job postings and client domains. Identifies Telegram/WhatsApp redirects, Western Union equipment checks, security deposit fees, and resolves the client's website DNS to flag suspicious generic email/hosting platforms.
*   **Resume & Text Ingestion**: Parses uploaded PDF/DOCX resumes and copy-pasted job postings, structuring them using Gemini 1.5 Flash (with regex-based offline fallbacks).

---

## Tech Stack

*   **Backend**: FastAPI, Uvicorn
*   **Machine Learning**: Scikit-Learn (Gradient Boosting & Logistic Regression), Joblib
*   **Data Processing & Extraction**: Pandas, NumPy, PyPDF, Python-Docx, BeautifulSoup4, HTTPX
*   **Frontend**: Vanilla HTML5, CSS3, and JavaScript (glassmorphic theme, responsive dashboard)

---

## Scoring & Match Calculations

The application calculates two core metrics to evaluate your proposal's success chance:

### 1. Standalone Win Probability
Your cover letter, freelancer profile, and job details are vectorized via TF-IDF to calculate **Semantic Similarity**. Feature vectors are compiled based on:
*   **Skill Overlap Ratio**: 
    $$S_{\text{overlap}} = \frac{|\text{Required Skills} \cap \text{Your Skills}|}{|\text{Required Skills}|}$$
*   **Rate vs. Budget Ratio**: 
    $$R_{\text{economic}} = \frac{\text{Your Bid Rate}}{\text{Job Budget}}$$
*   **Reputation Metrics**: Weighted combination of Freelancer JSS and Profile Rating.
*   **Word Count**: Pitch detail level.

These features are evaluated using the regularized Gradient Boosting classifier to predict a standalone success probability ($P_{\text{standalone}}$). Bounded calibration overrides are applied to handle out-of-distribution inputs (e.g., bidding $100\times$ the budget or submitting keyboard mash).

### 2. Relative Win Share (Competitor Ranking)
To determine your rank in the applicant pool, the system matches your profile against 4 technical competitors from the database. The **Relative Win Probability** evaluates your market share among all 5 applicants:

$$P(\text{User Wins Relative}) = \frac{P(\text{User Standalone})}{\sum_{i=1}^{5} P(\text{Standalone}_i)} \times 100$$

---

## Local Setup

### 1. Prerequisites
Ensure you have Python 3.9+ installed on your machine.

### 2. Install Dependencies
Clone the project, navigate to the directory, and set up a virtual environment:

```bash
# Set up virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 3. Set Environment Variables (Optional)
To enable AI-based resume parsing, set your Gemini API key. If not set, the app will automatically fall back to its offline regex parser.

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY="your-api-key-here"

# Linux/macOS
export GEMINI_API_KEY="your-api-key-here"
```

### 4. Run the Application
Start the FastAPI server:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open your browser and navigate to `http://127.0.0.1:8000` to access the dashboard.

---

## Project Structure

```text
├── backend/
│   ├── main.py              # FastAPI application server and endpoints
│   ├── model_utils.py       # Inference code, feature extractor, and fallbacks
│   └── fraud_utils.py       # Legitimacy scoring, DNS lookups, and DDG scraper
├── data/
│   ├── freelance_dataset.csv # Synthetic training dataset (8k records)
│   ├── fraud_dataset.csv     # Synthetic scam classification training data
│   └── real_freelancers.csv  # Indian tech freelancer profile competitor database
├── frontend/
│   ├── index.html           # Main dashboard template
│   └── index.css            # Glassmorphism design stylesheet
├── scripts/
│   ├── generate_data.py     # Training data generator for matching engine
│   ├── train_model.py       # Model training script for matching engine
│   ├── generate_fraud_data.py # Scam descriptions data generator
│   ├── train_fraud_model.py # Text classifier training for fraud scanner
│   └── verify_*.py          # Test suites for ML features and APIs
└── requirements.txt         # Project dependencies
```
**Live Demo**: [pitchfit-india.onrender.com](https://pitchfit-india.onrender.com)
