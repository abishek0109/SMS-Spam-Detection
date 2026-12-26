# SMS Spam Detection

A production-ready, privacy-first web application that detects spam and phishing SMS messages using three trained scikit-learn models, transparent risk cues, and verified benchmark metrics.

**Live Demo (GitHub Pages — runs 100% in your browser):** https://abishek0109.github.io/SMS-Spam-Detection/

![Confusion Matrices](docs/confusion_matrices.png)

## Overview

SMS phishing ("smishing"), fake prize notifications, and unsolicited promotional texts remain a widespread nuisance and security risk. This project provides a lightweight, fast, and explainable web interface and JSON API built with **Flask** and **scikit-learn**—requiring zero external API keys, zero databases, and zero runtime NLP corpus downloads.

### Objectives
- Classify individual SMS messages or batches (up to 20 per request) as **Spam** or **Ham** (legitimate).
- Minimize **false negatives** (missed spam/phishing messages) without sacrificing precision.
- Provide transparent explanations: calibrated probabilities, detected structural cues (links, phone numbers, shortcodes, currency, urgency words), and top weighted model terms.
- Protect user privacy: submitted messages are analyzed in memory and never logged, stored, or forwarded to third-party services.

---

## Technologies Used

- **Backend:** Python 3.12, Flask 3.1.2, Gunicorn 23.0.0
- **Machine Learning:** scikit-learn 1.7.2, NumPy 2.3.5, SciPy 1.16.2, joblib 1.5.2
- **Training & Evaluation:** pandas 2.3.3, Matplotlib 3.10.6
- **Frontend:** Semantic HTML5, responsive CSS3, vanilla JavaScript (zero runtime JS framework or CDN dependency)
- **Testing:** pytest 8.4.2
- **Deployment:** Docker, Render (`render.yaml`), Procfile-compatible PaaS (Railway / Hugging Face Spaces)

---

## Dataset & Preprocessing

- **Source:** UCI SMS Spam Collection (`spam.csv`)
- **Raw rows:** 5,572 (`ham`: 4,825, `spam`: 747)
- **Data quality fixes applied during audit:**
  - Repaired **50 rows** whose message text had been split across `Unnamed: 2`, `Unnamed: 3`, and `Unnamed: 4` due to unescaped commas in the original CSV.
  - Removed **414 exact duplicates** *before* splitting into train/test sets to eliminate data leakage (the original un-deduplicated split leaked 129 of 1,115 test rows—11.57%—from training).
- **Clean unique dataset:** **5,158** messages (`ham`: 4,516, `spam`: 642; spam rate: **12.45%**)

### Signal-Preserving Normalization (`sms_preprocessing.py`)
Earlier preprocessing stripped all digits, punctuation, currency symbols, and URLs—removing critical spam signals. The upgraded zero-dependency normalizer maps structured indicators into canonical tokens before vectorization:
- URLs → `urltoken`
- Email addresses → `emailtoken`
- Currency symbols/amounts (`£`, `$`, `€`, `₹`, `INR 500`, etc.) → `moneytoken`
- Phone numbers → `phonetoken`
- 4–6 digit codes/shortcodes → `shortcodetoken`
- Percentages → `percenttoken`
- Other digits → `numtoken`

This exact module is shared between training and production inference to eliminate training/serving skew and remove any runtime NLTK download failures.

---

## Machine Learning Models & Verified Results

All models were trained as pure scikit-learn `Pipeline` objects with `random_state=42` and evaluated without leakage using both **5-fold stratified cross-validation** (all 5,158 unique messages) and a **held-out stratified 80/20 test split** (4,126 train / 1,032 test).

### 5-Fold Stratified Cross-Validation (5,158 unique messages)

| Model | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | FN | FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated LinearSVC (Default)** | Word (1–2) + Char (3–5) TF-IDF | **99.05%** | 97.90% | **94.39%** | **0.9611** | **0.9952** | **0.0077** | **36** | 13 |
| Logistic Regression | Word (1–2) + Char (3–5) TF-IDF | 98.76% | **98.33%** | 91.59% | 0.9484 | 0.9942 | 0.0100 | 54 | **10** |
| Multinomial Naive Bayes | Word (1–2) token counts | 98.49% | 93.79% | 94.08% | 0.9393 | 0.9854 | 0.0123 | 38 | 40 |

### Held-out Test Split (`n = 1,032`: 904 ham, 128 spam)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated LinearSVC** | **99.22%** | 97.62% | **96.09%** | **0.9685** | 0.9990 | **0.0052** | **5** | 3 |
| Logistic Regression | 98.93% | **99.16%** | 92.19% | 0.9555 | **0.9991** | 0.0080 | 10 | **1** |
| Multinomial Naive Bayes | 98.35% | 93.70% | 92.97% | 0.9333 | 0.9867 | 0.0145 | 9 | 8 |

### Comparison vs. Original Baseline (5-Fold CV on clean data)
- Original Logistic Regression (`C=1.0`, stripped digits/URLs): Recall **71.81%**, F1 **0.8306**, FN **181**
- Upgraded Calibrated LinearSVC (signal-preserving word+char TF-IDF): Recall **94.39%**, F1 **0.9611**, FN **36** (**80% fewer false negatives** on 5-fold CV)

![ROC Curves](docs/roc_curves.png)

*All metrics are generated directly by `sms_spam_detection.py` and stored in `model_metrics.json`, which the web app serves live at `/api/models`.*

---

## Application Features

- **Single SMS Analysis** with instant classification, calibrated vs. uncalibrated score labeling, plain-English explanation, detected risk cues, and top contributing model terms.
- **Batch Check** for up to 20 messages at once with spam/ham summary counts.
- **3 Selectable Models:** Calibrated LinearSVC (default), Logistic Regression, and Multinomial Naive Bayes.
- **One-Click Example Messages:** prize scam, phishing link, legitimate meeting, OTP alert, and promo offer.
- **Utilities:** live character and word counter, clear/reset button, copy prediction result, keyboard shortcut (`Ctrl/⌘ + Enter`).
- **In-Browser Session Stats & History:** total checked, flagged spam, likely ham, spam rate, and recent checks held only in browser memory (never persisted on the server).
- **Verified Benchmarks Section:** dynamically loaded from `/api/models`.
- **Responsive & Accessible UI:** mobile-friendly layout, semantic landmarks, `aria-live` updates, keyboard focus outlines, and zero external CDN script dependency.

---

## System Architecture

```text
Browser (HTML / CSS / JS)
   │  POST /api/predict  |  POST /api/predict-batch  |  GET /api/models  |  GET /api/health
   ▼
Flask App (app.py, served via Gunicorn in production)
   ├── Security headers, strict CSP, payload cap (256 KB), per-IP rate limiting
   ├── sms_preprocessing.py (shared zero-dependency normalization & cue extraction)
   ├── models/svc_pipeline.pkl  (Calibrated LinearSVC, 1.1 MB)
   ├── models/lr_pipeline.pkl   (Logistic Regression, 494 KB)
   ├── models/nb_pipeline.pkl   (Multinomial Naive Bayes, 99 KB)
   └── model_metrics.json       (verified CV & holdout metrics)
```

---

## Project Structure

```text
SMS Spam Detection/
├── app.py                   # Production Flask web app & REST API
├── sms_preprocessing.py     # Shared zero-dependency text normalizer & signal extractor
├── sms_spam_detection.py    # Training, leakage-free CV evaluation & artifact export
├── export_browser_model.py  # Exports exact sklearn weights for GitHub Pages inference
├── model_metrics.json       # Verified evaluation metrics consumed by /api/models
├── spam.csv                 # UCI SMS Spam Collection dataset
├── models/
│   ├── svc_pipeline.pkl     # Default Calibrated LinearSVC pipeline
│   ├── lr_pipeline.pkl      # Logistic Regression pipeline
│   └── nb_pipeline.pkl      # Multinomial Naive Bayes pipeline
├── templates/
│   └── index.html           # Flask web interface template
├── static/
│   ├── app.js               # Flask frontend interaction logic (XSS-safe DOM updates)
│   ├── styles.css           # Clean editorial responsive styling
│   ├── sms-shield.png       # Optimized shield logo (54 KB)
│   ├── favicon.png          # Browser favicon (PNG)
│   └── favicon.ico          # Browser favicon (ICO)
├── tests/
│   └── test_app.py          # Automated pytest suite
├── docs/                    # GitHub Pages static site + evaluation plots
│   ├── .nojekyll
│   ├── index.html           # Client-side ML web app
│   ├── app.js               # Browser UI controller
│   ├── sms-engine.js        # Pure JS TF-IDF + SVC/LR/NB inference engine
│   ├── model_weights.json   # Exported trained model weights (281.7 KB gzipped)
│   ├── model_metrics.json   # Verified evaluation metrics
│   ├── styles.css
│   ├── sms-shield.png
│   ├── favicon.png
│   ├── favicon.ico
│   ├── confusion_matrices.png
│   └── roc_curves.png
├── requirements.txt         # Pinned production dependencies
├── requirements-dev.txt     # Training & testing dependencies
├── Dockerfile               # Container config (non-root, port 7860)
├── Procfile                 # PaaS Gunicorn entrypoint
├── render.yaml              # Render Blueprint (free tier)
├── .env.example             # Optional environment variables reference
├── .dockerignore
└── .gitignore
```

---

## Local Setup & Execution

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
For retraining or running tests:
```bash
pip install -r requirements-dev.txt
```

### 2. Run the application locally
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

### 3. Retrain models & regenerate metrics/plots (optional)
```bash
python sms_spam_detection.py
```

### 4. Run automated tests
```bash
pytest -v tests/test_app.py
```

---

## API Documentation

### `GET /api/health`
Returns service status and loaded model keys.
```json
{
  "status": "ok",
  "version": "2.0.0",
  "default_model": "svc",
  "models": ["svc", "logistic", "naive_bayes"]
}
```

### `GET /api/models`
Returns dataset statistics, split configuration, and verified 5-fold CV and holdout metrics from `model_metrics.json`.

### `POST /api/predict`
Request:
```json
{
  "message": "Congratulations! You have won a free iPhone. Click now!",
  "model": "svc"
}
```
Response (`200 OK`):
```json
{
  "message": "Congratulations! You have won a free iPhone. Click now!",
  "prediction": "spam",
  "confidence": 0.8421,
  "spam_probability": 0.8421,
  "ham_probability": 0.1579,
  "calibrated": true,
  "calibration_note": "Platt/sigmoid calibrated (5-fold CV)",
  "model": "Calibrated LinearSVC",
  "model_key": "svc",
  "features": "Word (1-2) + Char (3-5) TF-IDF",
  "char_count": 56,
  "word_count": 9,
  "low_text_signal": false,
  "has_transactional_terms": false,
  "signals": [{"kind": "risk", "label": "Prize/offer terms: congratulations, free, iphone, won", "detail": "..."}],
  "top_terms": [{"term": "free", "weight": 0.82, "direction": "spam"}],
  "processed_text": "congratulations! you have won a free iphone. click now!",
  "explanation": "Calibrated LinearSVC flagged this message as likely spam (84.2% calibrated probability)..."
}
```

### `POST /api/predict-batch`
Request:
```json
{
  "messages": ["Hey, call me later.", "URGENT! Claim £500 cash now!"],
  "model": "svc"
}
```
Accepts 1–20 messages and returns `summary` (`total`, `spam_count`, `ham_count`, `spam_rate`) and `results`.

---

## Security & Privacy

- **Zero message persistence:** SMS text is processed in RAM and never written to logs, files, databases, or third parties.
- **Input validation:** strict JSON type checks, empty/whitespace rejection, 5,000-character message limit, 20-message batch cap, 256 KB max request payload.
- **XSS & HTTP hardening:** DOM built strictly with `textContent` (no `innerHTML`), `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`.
- **CORS:** same-origin by default; opt-in allowlist via `ALLOWED_ORIGINS`.
- **Abuse protection:** lightweight per-IP sliding-window rate limiter (`RATE_LIMIT_PER_MIN`, default 60/min).
- **Safe errors:** structured JSON error responses without stack traces or internal file paths.

---

## Deployment

### Option 1: GitHub Pages (Live — Zero Backend, 100% Client-Side ML)
**Live URL:** https://abishek0109.github.io/SMS-Spam-Detection/

Because GitHub Pages serves static files only, `export_browser_model.py` exports the exact trained scikit-learn weights (`word (1–2)` + `char_wb (3–5)` TF-IDF vocabularies, IDF vectors, linear weights, Platt calibration parameters, and Naive Bayes log-odds) into `docs/model_weights.json` (**281.7 KB gzipped**). The browser runs the exact same normalization, vectorization, and inference math locally via `docs/sms-engine.js`:
- **Parity verified against Python scikit-learn:** `0.0000` max probability difference for Logistic Regression and Multinomial Naive Bayes, `0.0225` for Calibrated LinearSVC (mean-fold collapse), and **0 label mismatches**.
- **Privacy:** Submitted SMS messages never even leave your device.
- **GitHub Pages setting:** `Settings → Pages → Build and deployment → Deploy from a branch → main / /docs`.

To re-export browser weights after retraining:
```bash
python sms_spam_detection.py
python export_browser_model.py
```

### Option 2: Render (Free Web Service — Flask REST API)
1. In Render, click **New → Blueprint** (or **New → Web Service**) and connect this GitHub repository.
2. Render automatically reads `render.yaml`:
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 60`
   - Health check path: `/api/health`
3. Deploy to receive a public `https://*.onrender.com` URL with full REST API support.

### Option 3: Hugging Face Spaces (Docker SDK — Free CPU)
1. Create a new Space with **Docker** SDK.
2. Push this repository (`Dockerfile` runs as non-root UID 1000 on port `7860`).
3. Your live app will be available at `https://<username>-<space-name>.hf.space`.

### Option 4: Docker (Any host)
```bash
docker build -t sms-spam-detector .
docker run -p 7860:7860 sms-spam-detector
```

---

## Limitations

- **Historical training corpus:** The UCI SMS Spam Collection consists primarily of English UK/Singapore personal SMS messages (~2012). Modern legitimate automated texts (bank debit alerts, OTP codes, delivery tracking) can sometimes trigger false spam flags because numeric codes and currency patterns heavily skewed toward spam in the 2012 dataset.
- **Language scope:** Trained on English messages only; non-English SMS messages are not reliably classified.
- **Probabilistic guidance, not guarantee:** Treat predictions as an assistive signal—always verify unexpected links or urgent financial requests through an official channel.

## Future Enhancements

- Augment training data with curated modern transactional SMS (bank alerts, OTPs, shipping updates) to reduce domain-shift false positives.
- Add multilingual SMS support with a compact language-aware tokenizer/classifier.
- Add downloadable CSV export for batch results.
