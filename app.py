"""Production-ready Flask application for SMS Spam Detection."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List

import joblib
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from sms_preprocessing import (
    explain_text_features,
    extract_sms_signals,
    normalize_for_nb,
    normalize_sms,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = BASE_DIR / "model_metrics.json"

MAX_MESSAGE_LENGTH = 5000
MAX_BATCH_SIZE = 20
APP_VERSION = "2.0.0"

# Privacy-preserving logging: never log submitted SMS text or full IPs.
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sms_classifier")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # 256 KB max request payload
app.config["JSON_SORT_KEYS"] = False

ALLOWED_ORIGINS = frozenset(
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
)
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))
_rate_buckets: Dict[str, deque] = defaultdict(deque)


def _load_metrics() -> Dict[str, Any]:
    if not METRICS_PATH.exists():
        return {"dataset": {}, "split": {}, "models": {}}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _load_artifacts() -> Dict[str, Dict[str, Any]]:
    """Load fitted scikit-learn pipelines once at process startup."""
    specs = {
        "svc": {
            "path": MODELS_DIR / "svc_pipeline.pkl",
            "label": "Calibrated LinearSVC",
            "short_label": "LinearSVC",
            "feature_label": "Word (1-2) + Char (3-5) TF-IDF",
            "normalizer": normalize_sms,
            "calibrated": True,
            "calibration_note": "Platt/sigmoid calibrated (5-fold CV)",
        },
        "logistic": {
            "path": MODELS_DIR / "lr_pipeline.pkl",
            "label": "Logistic Regression",
            "short_label": "Logistic Reg.",
            "feature_label": "Word (1-2) + Char (3-5) TF-IDF",
            "normalizer": normalize_sms,
            "calibrated": True,
            "calibration_note": "Native log-loss probability estimate",
        },
        "naive_bayes": {
            "path": MODELS_DIR / "nb_pipeline.pkl",
            "label": "Multinomial Naive Bayes",
            "short_label": "Naive Bayes",
            "feature_label": "Word (1-2) token counts",
            "normalizer": normalize_for_nb,
            "calibrated": False,
            "calibration_note": "Uncalibrated generative score (often extreme)",
        },
    }

    loaded: Dict[str, Dict[str, Any]] = {}
    for key, spec in specs.items():
        if not spec["path"].exists():
            raise FileNotFoundError(
                f"Model artifact missing: {spec['path'].name}. "
                "Run `python sms_spam_detection.py` first."
            )
        loaded[key] = {
            **spec,
            "pipeline": joblib.load(spec["path"]),
        }
    return loaded


MODELS = _load_artifacts()
DEFAULT_MODEL = "svc"
MODEL_METRICS = _load_metrics()
logger.info("Loaded %d SMS classification models: %s", len(MODELS), ", ".join(MODELS))


def _client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


def _is_rate_limited() -> bool:
    if RATE_LIMIT_PER_MIN <= 0:
        return False
    now = time.monotonic()
    window_start = now - 60.0
    bucket = _rate_buckets[_client_ip()]
    while bucket and bucket[0] < window_start:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_PER_MIN:
        return True
    bucket.append(now)
    # Periodic lightweight cleanup to prevent unbounded growth in long-running processes
    if len(_rate_buckets) > 5000:
        stale_keys = [ip for ip, dq in _rate_buckets.items() if not dq or dq[-1] < window_start]
        for ip in stale_keys:
            _rate_buckets.pop(ip, None)
    return False


def _build_explanation(
    prediction: str,
    spam_probability: float,
    model_label: str,
    calibrated: bool,
    signals_info: Dict[str, Any],
    top_terms: List[Dict[str, Any]],
) -> str:
    """Create a clear, honest, plain-English explanation of the prediction."""
    if signals_info["low_text_signal"]:
        return (
            f"This message contains very little recognizable text, so {model_label} "
            "relied primarily on formatting, numbers, or symbol patterns. Treat this score cautiously."
        )

    pct = f"{spam_probability * 100:.1f}%"
    score_kind = "calibrated probability" if calibrated else "uncalibrated score"
    cue_labels = [s["label"].lower() for s in signals_info["signals"] if s["kind"] == "risk"]

    if prediction == "spam":
        base = f"{model_label} flagged this message as likely spam ({pct} {score_kind})."
        if cue_labels:
            return f"{base} Risk cues detected: {', '.join(cue_labels[:3])}."
        spam_terms = [t["term"] for t in top_terms if t["direction"] == "spam"][:3]
        if spam_terms:
            return f"{base} Language patterns pushing toward spam include: {', '.join(spam_terms)}."
        return f"{base} Its wording closely matches promotional or unsolicited messages in the training data."

    base = f"{model_label} classified this message as likely legitimate ({pct} spam {score_kind})."
    ham_terms = [t["term"] for t in top_terms if t["direction"] == "ham"][:3]
    if ham_terms:
        return f"{base} Conversational cues include: {', '.join(ham_terms)}."
    if cue_labels:
        return f"{base} Note that some cautious cues appeared ({', '.join(cue_labels[:2])}), so verify unexpected requests."
    return f"{base} It lacks the promotional or phishing patterns commonly seen in spam."


def classify_message(message: str, model_key: str) -> Dict[str, Any]:
    """Run real preprocessing, model inference, signal extraction, and explanation."""
    artifact = MODELS[model_key]
    cleaned = artifact["normalizer"](message)
    pipeline = artifact["pipeline"]
    spam_probability = float(pipeline.predict_proba([cleaned])[0][1])
    spam_probability = min(max(spam_probability, 0.0), 1.0)
    predicted_class = int(spam_probability >= 0.5)
    prediction = "spam" if predicted_class else "ham"
    confidence = spam_probability if predicted_class else 1.0 - spam_probability

    signals_info = extract_sms_signals(message)
    top_terms = explain_text_features(pipeline, cleaned, model_key, top_k=6)
    explanation = _build_explanation(
        prediction=prediction,
        spam_probability=spam_probability,
        model_label=artifact["label"],
        calibrated=artifact["calibrated"],
        signals_info=signals_info,
        top_terms=top_terms,
    )

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "spam_probability": round(spam_probability, 4),
        "ham_probability": round(1.0 - spam_probability, 4),
        "calibrated": artifact["calibrated"],
        "calibration_note": artifact["calibration_note"],
        "model": artifact["label"],
        "model_key": model_key,
        "features": artifact["feature_label"],
        "char_count": signals_info["char_count"],
        "word_count": signals_info["word_count"],
        "low_text_signal": signals_info["low_text_signal"],
        "has_transactional_terms": signals_info["has_transactional_terms"],
        "signals": signals_info["signals"],
        "top_terms": top_terms,
        "processed_text": cleaned,
        "explanation": explanation,
    }


def _validate_message(raw_value: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw_value, str):
        return None, "Message must be a text string."
    cleaned = raw_value.strip()
    if not cleaned:
        return None, "Enter an SMS message to analyze."
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        return None, f"Message must be {MAX_MESSAGE_LENGTH} characters or less."
    return cleaned, None


@app.after_request
def apply_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    )

    origin = request.headers.get("Origin")
    if origin and origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.errorhandler(HTTPException)
def handle_http_exception(error: HTTPException):
    if request.path.startswith("/api/"):
        message = (
            "Request payload is too large."
            if error.code == 413
            else error.description or "Request error."
        )
        return jsonify({"error": message}), error.code
    return error


@app.errorhandler(Exception)
def handle_unexpected_exception(error: Exception):
    logger.exception("Unhandled error on %s", request.path)
    if request.path.startswith("/api/"):
        return jsonify({"error": "An internal error occurred. Please try again."}), 500
    return "Internal server error", 500


@app.get("/favicon.ico")
def favicon():
    return send_from_directory(
        BASE_DIR / "static",
        "favicon.ico",
        mimetype="image/vnd.microsoft.icon",
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "version": APP_VERSION,
        "default_model": DEFAULT_MODEL,
        "models": list(MODELS.keys()),
    })


@app.get("/api/models")
def models_info():
    """Return real, verified evaluation metrics and dataset metadata."""
    return jsonify(MODEL_METRICS)


@app.post("/api/predict")
def predict():
    if _is_rate_limited():
        return jsonify({"error": "Too many requests. Please wait a moment and try again."}), 429

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a valid JSON object containing a 'message' field."}), 400

    message, error = _validate_message(payload.get("message", ""))
    if error:
        return jsonify({"error": error}), 400

    model_key = payload.get("model", DEFAULT_MODEL)
    if not isinstance(model_key, str) or model_key not in MODELS:
        return jsonify({
            "error": f"Model not available. Choose one of: {', '.join(MODELS.keys())}."
        }), 400

    result = classify_message(message, model_key)
    return jsonify({"message": message, **result})


@app.post("/api/predict-batch")
def predict_batch():
    if _is_rate_limited():
        return jsonify({"error": "Too many requests. Please wait a moment and try again."}), 429

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a valid JSON object containing a 'messages' list."}), 400

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return jsonify({"error": "Provide a non-empty list of SMS messages."}), 400
    if len(raw_messages) > MAX_BATCH_SIZE:
        return jsonify({"error": f"Analyze at most {MAX_BATCH_SIZE} messages per batch."}), 400

    model_key = payload.get("model", DEFAULT_MODEL)
    if not isinstance(model_key, str) or model_key not in MODELS:
        return jsonify({
            "error": f"Model not available. Choose one of: {', '.join(MODELS.keys())}."
        }), 400

    results = []
    spam_count = 0
    for idx, raw_msg in enumerate(raw_messages, start=1):
        message, error = _validate_message(raw_msg)
        if error:
            return jsonify({"error": f"Message {idx}: {error}"}), 400
        item = classify_message(message, model_key)
        if item["prediction"] == "spam":
            spam_count += 1
        results.append({"message": message, **item})

    total = len(results)
    return jsonify({
        "model": MODELS[model_key]["label"],
        "model_key": model_key,
        "summary": {
            "total": total,
            "spam_count": spam_count,
            "ham_count": total - spam_count,
            "spam_rate": round(spam_count / total, 4),
        },
        "results": results,
    })


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
