---
name: candidate-job-matching-analyzer
description: Reusable guidelines and implementation rules for planning, testing, and training models to compare candidates against job requirements for contractual roles, featuring structured matching scans and LLM-based critical analysis.
---

# Candidate-to-Job Matching & Critical Analysis Skill

This document defines the structured workflow, ML feature engineering guidelines, LLM prompt templates, and testing protocols to compare contractual candidates against job descriptions.

---

## 1. System Architecture (Hybrid Approach)

To produce highly accurate matching scans, the system uses a **Hybrid Architecture**:
1.  **Tabular Machine Learning Model**: A classifier (e.g., Gradient Boosting) trained on numerical and semantic metrics (skill overlap, pricing ratios, rating stats) to output a calibrated **quantitative match probability (0-100%)**.
2.  **Generative AI Model (Gemini 3.5 Flash)**: Takes the matched features, job description, candidate bio, and proposal text to output a **qualitative critical analysis** (detailed strengths, skill gaps, and pricing sanity checks) in structured JSON format.

```mermaid
graph TD
    A[Raw Inputs: Job, Profile, Pitch] --> B[Feature Extractor]
    B -->|Numerical Vector| C[Gradient Boosting Model]
    B -->|Text Context| D[Gemini 3.5 Flash]
    C -->|Win Probability %| E[Unified Results UI]
    D -->|Strengths, Gaps, Recommendations| E
```

---

## 2. Planning & Feature Engineering

When extracting features from candidate profiles and job descriptions, enforce the following feature mappings to ensure data quality and avoid overfitting:

| Feature Name | Type | Formula / Source | Details |
| :--- | :--- | :--- | :--- |
| `text_cosine_similarity` | Float | $\vec{j}_{\text{tfidf}} \cdot \vec{p}_{\text{tfidf}}$ | Cosine similarity between job description and candidate proposal text. |
| `profile_job_similarity` | Float | $\vec{j}_{\text{tfidf}} \cdot \vec{b}_{\text{tfidf}}$ | Cosine similarity between job description and candidate biography. |
| `skill_overlap_ratio` | Float | $\frac{\|S_{\text{job}} \cap S_{\text{candidate}}\|}{\|S_{\text{job}}\|}$ | Jaccard index of required vs. possessed skills. |
| `keyword_match_ratio` | Float | $\frac{\|S_{\text{job, mentioned}}\|}{\|S_{\text{job}}\|}$ | Ratio of job skills literally referenced in the proposal text. |
| `rate_budget_ratio` | Float | $\text{clip}\left(\frac{\text{Bid Rate}}{\text{Job Budget}}, 0.1, 5.0\right)$ | Pricing competitiveness. |
| `freelancer_jss` | Float | Range $[0.0, 1.0]$ | Historical performance score. |
| `proposal_word_count` | Float | Count of words in proposal | Calibrated proposal length metric. |

---

## 3. Gemini 3.5 Flash Integration (Critical Analysis)

Use the following system prompt and structured JSON schema to query **Gemini 3.5 Flash** for qualitative matching scans:

### System Prompt
```text
You are an expert technical recruiter and contract coordinator. Your task is to perform a critical matching scan of a Candidate's Profile and Cover Letter against a Job Description. 

You must return a structured JSON response identifying:
1. Candidate Strengths (specifically linking their experience to the job requirements).
2. Critical Gaps (highlighting technical skills, tools, or methodologies required by the job but missing from the candidate's profile/cover letter).
3. Price Analysis (evaluating whether the candidate's bid is competitive, overpriced, or underpriced compared to the budget).
4. Concrete Recommendations (actionable steps the candidate can take to optimize their proposal).

Format your output exactly according to the provided JSON Schema.
```

### JSON Schema
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "CriticalAnalysisResponse",
  "type": "OBJECT",
  "properties": {
    "strengths": {
      "type": "ARRAY",
      "items": { "type": "STRING" }
    },
    "gaps": {
      "type": "ARRAY",
      "items": { "type": "STRING" }
    },
    "pricing_evaluation": {
      "type": "STRING",
      "enum": ["COMPETITIVE", "OVERPRICED", "UNDERPRICED", "SUSPICIOUSLY_LOW"]
    },
    "pricing_notes": { "type": "STRING" },
    "recommendations": {
      "type": "ARRAY",
      "items": { "type": "STRING" }
    }
  },
  "required": ["strengths", "gaps", "pricing_evaluation", "pricing_notes", "recommendations"]
}
```

---

## 4. Model Training & Calibration

To maintain high accuracy, follow these steps during the model training pipeline:

1.  **Synthetic Data Generation**: Ensure the synthetic training set contains:
    *   **Length Diversity**: Vary proposal word counts from 40 to 250 words to avoid hard decision splits on template lengths.
    *   **Noise Injection**: Inject $15\%$ random variance in labels (`is_hired`) to simulate human hiring preferences.
2.  **Stratified Splitting**: Use `train_test_split(..., stratify=y)` to maintain the ratio of hired vs. rejected proposals in train and test sets.
3.  **Calibrated Probabilities**: Ensure the classification model outputs probabilities using `.predict_proba()` to enable continuous win probability estimates.

---

## 5. Testing & Verification Scenarios

To verify that the matching scans are working accurately, run model evaluations against these five key test scenarios:

### Test Case 1: Ideal Candidate (Expected Score: > 80%)
*   **Job**: React Dev (₹40,000 budget, React/Tailwind skills).
*   **Profile**: Expert React dev, ₹35,000 rate, JSS 98%.
*   **Proposal**: Structured cover letter mentioning React, Tailwind, and portfolio.

### Test Case 2: Complete Skill Mismatch (Expected Score: < 20%)
*   **Job**: Python Machine Learning Developer.
*   **Profile**: Graphic Designer (Figma/Adobe skills).
*   **Proposal**: Offer to design a logo instead of building an ML model.

### Test Case 3: Overpriced Bid (Expected Score: 30% - 50%)
*   **Job**: SEO Copywriter (₹5,000 budget).
*   **Profile**: Match skills, but bids ₹5,00,000 (100x budget).
*   **Proposal**: Standard copywriting proposal.

### Test Case 4: Strong Skills but Lazy Proposal (Expected Score: 20% - 40%)
*   **Job**: Flutter Developer (₹80,000 budget).
*   **Profile**: Flutter dev with 100% skill match and JSS 96%.
*   **Proposal**: "Hi, I can do this project. Open chat to discuss. Thanks."

### Test Case 5: Keyboard Mash / Gibberish (Expected Score: < 15%)
*   **Job**: `asdfasdf` (Budget ₹1).
*   **Profile**: `qwerty` (Rating 1.0).
*   **Proposal**: Pure keyboard mash.
