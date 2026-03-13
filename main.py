"""
main.py — CSC Form Assistant FastAPI Backend
Endpoints:
  GET  /health                 → health check
  POST /validate-form          → Layer 1 + 2 (rule + pattern engine)
  POST /predict-rejection      → Layer 3 (ML model)
  POST /get-scheme-requirements → Layer 4 (Gemini + Firebase cache)
  POST /verify-document        → Layer 5 (OCR + Gemini comparison)
"""

import os
import json
import re
import tempfile
import traceback

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

import rule_engine
import pattern_engine

# ── FastAPI app ───────────────────────────────────────────────
app = FastAPI(title="CSC Form Assistant", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load ML model at startup ─────────────────────────────────
model = None
try:
    import joblib
    if os.path.exists("model.pkl"):
        model = joblib.load("model.pkl")
        print("✅ model.pkl loaded")
    else:
        print("⚠️  model.pkl not found — /predict-rejection will be unavailable")
except Exception as e:
    print(f"⚠️  Could not load model.pkl: {e}")

# ── Firebase init ─────────────────────────────────────────────
db = None
try:
    import firebase_admin
    from firebase_admin import credentials, firestore

    creds_json = os.environ.get("FIREBASE_CREDENTIALS_JSON")
    if creds_json:
        creds_dict = json.loads(creds_json)
        cred = credentials.Certificate(creds_dict)
        firebase_admin.initialize_app(cred)
        db = firestore.client()
        print("✅ Firebase initialized")
    else:
        print("⚠️  FIREBASE_CREDENTIALS_JSON not set — caching disabled")
except Exception as e:
    print(f"⚠️  Firebase init failed: {e}")

# ── Gemini init ───────────────────────────────────────────────
genai_model = None
try:
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)
        genai_model = genai.GenerativeModel("gemini-1.5-flash")
        print("✅ Gemini configured")
    else:
        print("⚠️  GEMINI_API_KEY not set — LLM features disabled")
except Exception as e:
    print(f"⚠️  Gemini init failed: {e}")


# ═════════════════════════════════════════════════════════════
#  ENDPOINTS
# ═════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "firebase_connected": db is not None,
        "gemini_ready": genai_model is not None,
    }


# ── POST /validate-form ──────────────────────────────────────
@app.post("/validate-form")
async def validate_form(data: dict):
    """
    Layer 1 + 2: Rule-based + pattern validation.
    Input:  { "scheme": "pension", "fields": { "age": 45, "income": 80000 } }
    Output: { "errors": [...], "warnings": [] }
    """
    scheme = data.get("scheme", "")
    fields = data.get("fields", {})

    # Layer 1 — rule engine
    rule_errors = rule_engine.validate(scheme, fields)

    # Layer 2 — pattern engine
    pattern_errors = pattern_engine.check_patterns(fields)

    # Combine
    all_errors = rule_errors + pattern_errors

    return {
        "errors": all_errors,
        "warnings": [],
        "scheme": scheme,
        "error_count": len(all_errors)
    }


# ── POST /predict-rejection ──────────────────────────────────
@app.post("/predict-rejection")
async def predict_rejection(data: dict):
    """
    Layer 3: ML rejection risk prediction.
    Input:  { "age":45, "income":80000, "aadhaar_ok":1, ... }
    Output: { "risk_score": 78 }
    """
    if model is None:
        return {"error": "Model not loaded. Run train_model.py first."}

    try:
        import pandas as pd
        import numpy as np

        # Build a DataFrame with the same columns the model was trained on
        feature_names = model.feature_names_in_
        row = {}
        for col in feature_names:
            if col in data:
                row[col] = [float(data[col])]
            else:
                row[col] = [0]

        df = pd.DataFrame(row)
        proba = model.predict_proba(df)[0]

        # Index 1 = probability of rejection
        risk = float(proba[1]) * 100 if len(proba) > 1 else float(proba[0]) * 100

        return {
            "risk_score": round(risk),
            "risk_label": "high" if risk >= 70 else "medium" if risk >= 40 else "low"
        }
    except Exception as e:
        return {"error": str(e), "detail": traceback.format_exc()}


# ── POST /get-scheme-requirements ─────────────────────────────
@app.post("/get-scheme-requirements")
async def get_requirements(data: dict):
    """
    Layer 4: LLM document requirements with Firebase caching.
    Input:  { "scheme": "pension", "state": "Chhattisgarh" }
    Output: { required_documents: [...], eligibility_rules: [...], tip_hi: "..." }
    """
    scheme = data.get("scheme", "")
    state = data.get("state", "Chhattisgarh")

    # 1. Check Firebase cache
    if db:
        try:
            cached = db.collection("schemeRequirements").document(scheme).get()
            if cached.exists:
                return cached.to_dict()
        except Exception as e:
            print(f"Firebase read error: {e}")

    # 2. Call Gemini
    if not genai_model:
        return {"error": "Gemini not configured. Set GEMINI_API_KEY."}

    prompt = f"""
You are an expert on Indian government scheme eligibility.
For the scheme: {scheme} in state: {state}

Return a JSON object with this exact structure:
{{
  "scheme": "{scheme}",
  "required_documents": [
    {{
      "doc_id": "aadhaar",
      "name_en": "Aadhaar Card",
      "name_hi": "आधार कार्ड",
      "mandatory": true,
      "fields_to_extract": ["name", "dob", "address"],
      "validity_months": null
    }}
  ],
  "eligibility_rules": [
    {{ "field": "age", "operator": "gte", "value": 60 }}
  ],
  "tip_hi": "एक उपयोगी सुझाव हिंदी में"
}}
Return only JSON. No explanation. No markdown.
"""

    try:
        result = genai_model.generate_content(prompt)
        raw = result.text.strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        requirements = json.loads(raw)

        # 3. Cache in Firebase
        if db:
            try:
                db.collection("schemeRequirements").document(scheme).set(requirements)
            except Exception as e:
                print(f"Firebase write error: {e}")

        return requirements

    except Exception as e:
        return {"error": str(e), "detail": traceback.format_exc()}


# ── POST /verify-document ────────────────────────────────────
@app.post("/verify-document")
async def verify_document(
    file: UploadFile = File(...),
    doc_type: str = Form(...),
    form_fields: str = Form(...),
    requirements: str = Form("{}")
):
    """
    Layer 5: OCR + Gemini document comparison.
    Input:  multipart — image file + doc_type + form_fields JSON + requirements JSON
    Output: { "extracted": {...}, "mismatches": [...], "overall_status": "..." }
    """
    if not genai_model:
        return {"error": "Gemini not configured. Set GEMINI_API_KEY."}

    try:
        import cv2
        import numpy as np
        import pytesseract

        # Parse JSON strings from form data
        form_data = json.loads(form_fields)
        req_data = json.loads(requirements)

        # Save uploaded file to temp
        contents = await file.read()
        suffix = os.path.splitext(file.filename)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        # OpenCV preprocessing for better OCR
        img = cv2.imread(tmp_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        # Tesseract OCR — Hindi + English
        ocr_text = pytesseract.image_to_string(gray, lang="hin+eng")

        # Clean up temp file
        os.unlink(tmp_path)

        # Send to Gemini for comparison
        comparison_prompt = f"""
You are verifying an Indian government document.

Document type: {doc_type}

OCR extracted text from the document image:
\"\"\"
{ocr_text}
\"\"\"

What the CSC operator typed in the form:
{json.dumps(form_data, ensure_ascii=False, indent=2)}

Document requirements specification:
{json.dumps(req_data, ensure_ascii=False, indent=2)}

Instructions:
1. Extract key fields from the OCR text (name, dob, address, income, etc.)
2. Compare extracted fields with what the operator typed in the form
3. Check document validity / expiry if applicable
4. Handle name spelling variants (e.g., "Ramesh Kr." = "Ramesh Kumar")
5. Handle Hindi/English mixed text

Return a JSON object:
{{
  "extracted": {{ "name": "...", "dob": "...", ... }},
  "mismatches": [
    {{
      "field": "name",
      "form_value": "what operator typed",
      "doc_value": "what document shows",
      "severity": "error",
      "fix_hi": "कृपया नाम सही करें"
    }}
  ],
  "expired": false,
  "overall_status": "ok"
}}

overall_status should be one of: "ok", "warning", "error"
severity should be one of: "error", "warning", "info"
Return only JSON. No explanation. No markdown.
"""

        result = genai_model.generate_content(comparison_prompt)
        raw = result.text.strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        comparison = json.loads(raw)

        return comparison

    except Exception as e:
        return {"error": str(e), "detail": traceback.format_exc()}