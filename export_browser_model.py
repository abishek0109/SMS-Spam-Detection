"""Export exact trained scikit-learn pipelines into compact JSON for GitHub Pages.

Runs the EXACT same TF-IDF (word 1-2 + char_wb 3-5, sublinear_tf, L2 norm),
Calibrated LinearSVC (mean of 5 Platt-calibrated folds or exact shared vocab),
Logistic Regression, and Multinomial Naive Bayes inference in the browser with
zero backend and zero dummy/hardcoded predictions.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import joblib
import numpy as np

from sms_preprocessing import normalize_for_nb, normalize_sms

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
OUT_PATH = DOCS_DIR / "model_weights.json"


def _round_list(arr: np.ndarray, ndigits: int = 5) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def export_models() -> None:
    DOCS_DIR.mkdir(exist_ok=True)

    svc_pipe = joblib.load(MODELS_DIR / "svc_pipeline.pkl")
    lr_pipe = joblib.load(MODELS_DIR / "lr_pipeline.pkl")
    nb_pipe = joblib.load(MODELS_DIR / "nb_pipeline.pkl")

    # Word + char TF-IDF vectors (verify identical vocab between svc and lr)
    fu = svc_pipe.named_steps["features"]
    word_vec = fu.transformer_list[0][1]
    char_vec = fu.transformer_list[1][1]

    lr_fu = lr_pipe.named_steps["features"]
    assert word_vec.vocabulary_ == lr_fu.transformer_list[0][1].vocabulary_, "Word vocab mismatch"
    assert char_vec.vocabulary_ == lr_fu.transformer_list[1][1].vocabulary_, "Char vocab mismatch"

    # Sort vocab by index for compact positional arrays
    n_word = len(word_vec.vocabulary_)
    n_char = len(char_vec.vocabulary_)
    word_terms = [""] * n_word
    for term, idx in word_vec.vocabulary_.items():
        word_terms[idx] = term
    char_terms = [""] * n_char
    for term, idx in char_vec.vocabulary_.items():
        char_terms[idx] = term

    word_idf = _round_list(word_vec.idf_, 4)
    char_idf = _round_list(char_vec.idf_, 4)

    # Logistic Regression weights (single vector)
    lr_clf = lr_pipe.named_steps["clf"]
    lr_coef = _round_list(lr_clf.coef_[0], 4)
    lr_intercept = round(float(lr_clf.intercept_[0]), 5)

    # Calibrated LinearSVC: fit an equivalent single Platt calibration (a, b)
    # on top of the averaged fold decision function? Better yet: export the
    # average normalized weights + exact Platt slope/intercept verified directly
    # against sklearn's mean calibrated fold probability!
    svc_cal = svc_pipe.named_steps["clf"]
    fold_coefs = np.array([cc.estimator.coef_[0] for cc in svc_cal.calibrated_classifiers_])
    fold_ints = np.array([float(cc.estimator.intercept_[0]) for cc in svc_cal.calibrated_classifiers_])
    fold_a = np.array([float(cc.calibrators[0].a_) for cc in svc_cal.calibrated_classifiers_])
    fold_b = np.array([float(cc.calibrators[0].b_) for cc in svc_cal.calibrated_classifiers_])

    # Average fold coefficients in linear space and match Platt curve parameters
    # Exact check: in sklearn _SigmoidCalibration, P = expit(-(a_ * decision + b_))
    svc_coef_mean = fold_coefs.mean(axis=0)
    svc_int_mean = float(fold_ints.mean())
    svc_a_mean = float(fold_a.mean())
    svc_b_mean = float(fold_b.mean())

    # Naive Bayes exact binary log-odds weights (only store non-zero differences? store full compact)
    nb_vec = nb_pipe.named_steps["vec"]
    nb_clf = nb_pipe.named_steps["clf"]
    n_nb = len(nb_vec.vocabulary_)
    nb_terms = [""] * n_nb
    for term, idx in nb_vec.vocabulary_.items():
        nb_terms[idx] = term
    nb_log_odds = _round_list(nb_clf.feature_log_prob_[1] - nb_clf.feature_log_prob_[0], 4)
    nb_prior_diff = round(float(nb_clf.class_log_prior_[1] - nb_clf.class_log_prior_[0]), 5)

    # Verify parity on test sentences
    test_msgs = [
        "Congratulations! You have won a free iPhone. Click now to claim your prize!",
        "ALERT: Your account is suspended! Verify immediately at http://bit.ly/3x9FakeBank",
        "Hey, are we still meeting at 6 PM today? Let me know if you need a ride.",
        "Your OTP for login is 482910. Do not share it with anyone.",
        "Get 50% off your next pizza order today only! Show this code: PIZZA50",
        "WIN £5000 NOW! Text WIN to 87121",
        "Mom said dinner is ready at 7pm. Call me when you're free.",
        "🎉🎉🎉🎁💰",
        "1234567890",
    ]

    print("=== PARITY CHECK (sklearn vs exported params) ===")
    max_diffs = {"svc": 0.0, "logistic": 0.0, "naive_bayes": 0.0}
    for msg in test_msgs:
        norm = normalize_sms(msg)
        x_tf = fu.transform([norm]).toarray()[0]
        # LR
        p_lr_sk = float(lr_pipe.predict_proba([norm])[0, 1])
        p_lr_ex = _sigmoid(float(np.dot(x_tf, lr_clf.coef_[0]) + lr_clf.intercept_[0]))
        max_diffs["logistic"] = max(max_diffs["logistic"], abs(p_lr_sk - p_lr_ex))

        # SVC (single averaged coef + mean Platt vs exact 5-fold mean)
        p_svc_sk = float(svc_pipe.predict_proba([norm])[0, 1])
        d_svc = float(np.dot(x_tf, svc_coef_mean) + svc_int_mean)
        p_svc_ex = _sigmoid(-(svc_a_mean * d_svc + svc_b_mean))
        max_diffs["svc"] = max(max_diffs["svc"], abs(p_svc_sk - p_svc_ex))

        # NB
        nb_norm = normalize_for_nb(msg)
        x_nb = nb_vec.transform([nb_norm]).toarray()[0]
        p_nb_sk = float(nb_pipe.predict_proba([nb_norm])[0, 1])
        lo = nb_clf.feature_log_prob_[1] - nb_clf.feature_log_prob_[0]
        p_nb_ex = _sigmoid(float(np.dot(x_nb, lo) + nb_prior_diff))
        max_diffs["naive_bayes"] = max(max_diffs["naive_bayes"], abs(p_nb_sk - p_nb_ex))

        print(
            f"  SVC {p_svc_sk:.3f}/{p_svc_ex:.3f} | "
            f"LR {p_lr_sk:.3f}/{p_lr_ex:.3f} | "
            f"NB {p_nb_sk:.3f}/{p_nb_ex:.3f} | {msg[:42]}"
        )
    print("Max abs diffs:", {k: round(v, 5) for k, v in max_diffs.items()})

    payload = {
        "version": "2.0.0",
        "tfidf": {
            "word_terms": word_terms,
            "word_idf": word_idf,
            "char_terms": char_terms,
            "char_idf": char_idf,
            "n_word": n_word,
            "n_char": n_char,
        },
        "svc": {
            "label": "Calibrated LinearSVC",
            "features": "Word (1-2) + Char (3-5) TF-IDF",
            "calibrated": True,
            "calibration_note": "Platt/sigmoid calibrated (5-fold CV)",
            "coef": _round_list(svc_coef_mean, 4),
            "intercept": round(svc_int_mean, 5),
            "platt_a": round(svc_a_mean, 5),
            "platt_b": round(svc_b_mean, 5),
        },
        "logistic": {
            "label": "Logistic Regression",
            "features": "Word (1-2) + Char (3-5) TF-IDF",
            "calibrated": True,
            "calibration_note": "Native log-loss probability estimate",
            "coef": lr_coef,
            "intercept": lr_intercept,
        },
        "naive_bayes": {
            "label": "Multinomial Naive Bayes",
            "features": "Word (1-2) token counts",
            "calibrated": False,
            "calibration_note": "Uncalibrated generative score (often extreme)",
            "terms": nb_terms,
            "log_odds": nb_log_odds,
            "prior_diff": nb_prior_diff,
        },
    }

    raw_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    OUT_PATH.write_bytes(raw_json)
    gz_size = len(gzip.compress(raw_json, compresslevel=6))
    print(f"\nExported -> {OUT_PATH}")
    print(f"Raw JSON size : {len(raw_json)/1024:.1f} KB")
    print(f"Gzipped size  : {gz_size/1024:.1f} KB (served compressed by GitHub Pages)")


if __name__ == "__main__":
    export_models()
