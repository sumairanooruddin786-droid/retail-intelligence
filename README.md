# Retail Intelligence Desk

## Run
    python -m venv venv
    venv\Scripts\activate        (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python -m app.core           (creates outputs/: CSV + 5 charts)
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000

Optional LLM answers for policy questions: set GROQ_API_KEY (PowerShell: $env:GROQ_API_KEY="your_key"). Never commit the key.

## Architecture
Question -> Manager -> Data Analyst / Classification / Knowledge (RAG) -> Recommendation
- Manager routes by intent rules.
- RAG: sentence chunks, MiniLM embeddings (TF-IDF fallback when offline), ChromaDB, cited sources.
- Classification: keyword rules (no model training). Unmatched text is marked Unclassified.

## Assumptions and limits
- Exact duplicate orders are removed. Revenue counts Completed orders only, after discount.
- Defect rate = defect reviews / non-cancelled orders of that product.
- Routing and recommendation actions are rule-based.
- Insufficient evidence: questions sharing no key term with the documents are refused.

## Demo script
Click the six sample questions, then ask "What is the CEO's salary?" to show the refusal.
