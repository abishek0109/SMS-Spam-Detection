"""Automated unit, integration, ML consistency, API, and security tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import app as sms_app  # noqa: E402
from sms_preprocessing import extract_sms_signals, normalize_for_nb, normalize_sms  # noqa: E402


@pytest.fixture()
def client():
    sms_app.app.config["TESTING"] = True
    sms_app._rate_buckets.clear()
    with sms_app.app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["default_model"] == "svc"
    assert set(data["models"]) == {"svc", "logistic", "naive_bayes"}


def test_models_metrics_endpoint(client):
    resp = client.get("/api/models")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["dataset"]["unique_rows"] == 5158
    assert data["split"]["leakage_free"] is True
    for key in ("svc", "logistic", "naive_bayes"):
        assert key in data["models"]
        assert 0.9 <= data["models"][key]["cv_5fold"]["f1"] <= 1.0


def test_home_and_static_assets(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "SMS Classifier" in html
    assert "Check a message before you trust it." in html
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/sms-shield.png").status_code == 200


def test_security_headers_present(client):
    resp = client.get("/api/health")
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    csp = resp.headers.get("Content-Security-Policy", "")
    assert "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp


@pytest.mark.parametrize("model_key", ["svc", "logistic", "naive_bayes"])
def test_known_spam_and_ham_predictions(client, model_key):
    spam_msg = "WIN £5000 NOW! Call 09061701461 or visit http://free-prize.xyz to claim!"
    ham_msg = "Hey, are we still meeting at 6 PM today? Let me know when you leave."

    r_spam = client.post("/api/predict", json={"message": spam_msg, "model": model_key})
    assert r_spam.status_code == 200
    d_spam = r_spam.get_json()
    assert d_spam["prediction"] == "spam"
    assert 0.5 <= d_spam["spam_probability"] <= 1.0
    assert abs((d_spam["spam_probability"] + d_spam["ham_probability"]) - 1.0) < 1e-3
    assert isinstance(d_spam["explanation"], str) and len(d_spam["explanation"]) > 10

    r_ham = client.post("/api/predict", json={"message": ham_msg, "model": model_key})
    assert r_ham.status_code == 200
    d_ham = r_ham.get_json()
    assert d_ham["prediction"] == "ham"
    assert 0.0 <= d_ham["spam_probability"] < 0.5


def test_phishing_url_detected_by_default_model(client):
    phish = "ALERT: Your account is suspended! Verify immediately at http://bit.ly/3x9FakeBank"
    resp = client.post("/api/predict", json={"message": phish, "model": "svc"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["prediction"] == "spam"
    assert data["calibrated"] is True
    assert any("link" in s["label"].lower() for s in data["signals"])


def test_emoji_and_special_chars_do_not_crash(client):
    for msg in ["🎉🎉🎉🎁💰", "!!! ??? ***", "1234567890", "Héllo wörld — café @ 5pm!"]:
        resp = client.post("/api/predict", json={"message": msg})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["prediction"] in {"spam", "ham"}


def test_low_text_signal_warning(client):
    resp = client.post("/api/predict", json={"message": "🎉🎉🎉🎁💰"})
    data = resp.get_json()
    assert data["low_text_signal"] is True
    assert "very little recognizable text" in data["explanation"].lower()


def test_transactional_caution_flag(client):
    resp = client.post(
        "/api/predict",
        json={"message": "Your OTP for login is 482910. Do not share it with anyone."},
    )
    assert resp.status_code == 200
    assert resp.get_json()["has_transactional_terms"] is True


def test_validation_rejects_bad_inputs(client):
    assert client.post("/api/predict", json={"message": ""}).status_code == 400
    assert client.post("/api/predict", json={"message": "   \n\t  "}).status_code == 400
    assert client.post("/api/predict", json={"message": "a" * 5001}).status_code == 400
    assert client.post("/api/predict", json={"message": 12345}).status_code == 400
    assert client.post("/api/predict", json={"message": "hi", "model": "invalid"}).status_code == 400
    assert client.post("/api/predict", data="not json", content_type="application/json").status_code == 400
    assert client.post("/api/predict", data=json.dumps(["list"]), content_type="application/json").status_code == 400


def test_long_valid_message_accepted(client):
    long_msg = "See you at the library tomorrow afternoon. " * 100
    assert len(long_msg) <= 5000
    resp = client.post("/api/predict", json={"message": long_msg})
    assert resp.status_code == 200
    assert resp.get_json()["prediction"] == "ham"


def test_xss_payload_treated_as_plain_text(client):
    xss = "<script>alert('xss')</script> Congratulations! Win free cash now!"
    resp = client.post("/api/predict", json={"message": xss})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["prediction"] in {"spam", "ham"}
    assert "text/html" not in resp.content_type


def test_batch_prediction_endpoint(client):
    msgs = [
        "Hey, call me when you get home.",
        "URGENT! You won £1000 cash prize. Reply WIN to 87121",
        "Are we still going to dinner at 8?",
    ]
    resp = client.post("/api/predict-batch", json={"messages": msgs, "model": "svc"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["summary"]["total"] == 3
    assert data["summary"]["spam_count"] == 1
    assert data["summary"]["ham_count"] == 2
    assert len(data["results"]) == 3


def test_batch_validation(client):
    assert client.post("/api/predict-batch", json={"messages": []}).status_code == 400
    assert client.post("/api/predict-batch", json={"messages": ["hi"] * 21}).status_code == 400
    assert client.post("/api/predict-batch", json={"messages": ["valid", ""]}).status_code == 400


def test_normalization_preserves_signals():
    sample = "Visit https://example.xyz now for £500 cash or call 08002986030 (text 87121)!"
    norm = normalize_sms(sample)
    assert "urltoken" in norm
    assert "moneytoken" in norm
    assert "phonetoken" in norm
    assert "shortcodetoken" in norm
    nb_norm = normalize_for_nb(sample)
    assert "urltoken" in nb_norm
    sig = extract_sms_signals(sample)
    assert sig["has_url"] is True
    assert sig["has_currency"] is True
    assert sig["has_phone"] is True


def test_unknown_route_returns_404_json_for_api(client):
    resp = client.get("/api/nonexistent")
    assert resp.status_code == 404
    assert "error" in resp.get_json()
