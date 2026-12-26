"""Train, evaluate, compare, and persist SMS Spam Detection models.

Improvements over the original script:
1. Repairs 50 rows in spam.csv whose messages were split across Unnamed cols.
2. Removes exact duplicates BEFORE splitting to prevent train/test leakage.
3. Uses zero-dependency, signal-preserving SMS normalization shared with app.py.
4. Evaluates models with 5-fold stratified cross-validation AND a held-out
   stratified test split (reporting Accuracy, Precision, Recall, F1, ROC-AUC,
   Brier score, and confusion matrix).
5. Saves pure scikit-learn Pipeline artifacts (svc_pipeline.pkl,
   lr_pipeline.pkl, nb_pipeline.pkl) and real evaluation metrics
   (model_metrics.json) consumed directly by the web application.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sms_preprocessing import normalize_for_nb, normalize_sms  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "spam.csv"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
METRICS_PATH = BASE_DIR / "model_metrics.json"
RANDOM_STATE = 42


def load_repaired_dataset(file_path: Path = DATASET_PATH) -> tuple[pd.DataFrame, dict]:
    """Load spam.csv, rejoin split columns, and deduplicate cleanly."""
    raw_df = pd.read_csv(file_path, encoding="latin-1")
    extra_cols = [col for col in raw_df.columns if col.startswith("Unnamed")]
    repaired_row_count = int(raw_df[extra_cols].notna().any(axis=1).sum()) if extra_cols else 0

    def join_message_parts(row: pd.Series) -> str:
        parts = [str(row["v2"])]
        for col in extra_cols:
            if pd.notna(row[col]):
                parts.append(str(row[col]))
        return ",".join(parts)

    df = pd.DataFrame({
        "label": raw_df["v1"].astype(str).str.strip().str.lower(),
        "message": raw_df.apply(join_message_parts, axis=1).astype(str).str.strip(),
    })

    if not set(df["label"].unique()).issubset({"ham", "spam"}):
        raise ValueError(f"Unexpected labels found: {df['label'].unique().tolist()}")

    raw_rows = len(df)
    null_rows = int(df.isna().any(axis=1).sum())
    df = df.dropna().drop_duplicates(subset=["message"]).reset_index(drop=True)
    duplicates_removed = raw_rows - len(df)

    df["target"] = df["label"].map({"ham": 0, "spam": 1}).astype(int)
    df["norm_text"] = df["message"].apply(normalize_sms)
    df["nb_text"] = df["message"].apply(normalize_for_nb)

    ham_count = int((df["target"] == 0).sum())
    spam_count = int((df["target"] == 1).sum())

    stats = {
        "source": "UCI SMS Spam Collection (spam.csv)",
        "raw_rows": raw_rows,
        "null_rows": null_rows,
        "repaired_truncated_rows": repaired_row_count,
        "duplicates_removed": duplicates_removed,
        "unique_rows": len(df),
        "ham_count": ham_count,
        "spam_count": spam_count,
        "spam_rate": round(spam_count / len(df), 4),
    }
    return df, stats


def build_pipeline(model_key: str) -> Pipeline:
    """Construct a pure scikit-learn Pipeline with no custom pickled callables."""
    if model_key == "svc":
        return Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=12000)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=20000)),
            ])),
            ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, random_state=RANDOM_STATE), cv=5, method="sigmoid")),
        ])
    if model_key == "logistic":
        return Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=12000)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=20000)),
            ])),
            ("clf", LogisticRegression(max_iter=1000, C=4.0, random_state=RANDOM_STATE)),
        ])
    if model_key == "naive_bayes":
        return Pipeline([
            ("vec", CountVectorizer(ngram_range=(1, 2), min_df=1, max_features=8000)),
            ("clf", MultinomialNB(alpha=0.5)),
        ])
    raise ValueError(f"Unknown model key: {model_key}")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute exact binary classification metrics and confusion matrix counts."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def save_plots(holdout_results: dict, y_test: np.ndarray) -> None:
    """Generate clean evaluation charts for documentation."""
    DOCS_DIR.mkdir(exist_ok=True)

    # 1. Confusion matrices side-by-side
    fig, axes = plt.subplots(1, len(holdout_results), figsize=(14, 4.2))
    for ax, (key, info) in zip(axes, holdout_results.items()):
        cm = info["metrics"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        im = ax.imshow(mat, cmap="Teal" if False else "Blues")
        ax.set_title(info["label"], fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1], ["Pred Ham", "Pred Spam"])
        ax.set_yticks([0, 1], ["True Ham", "True Spam"])
        thresh = mat.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(
                    c, r, str(mat[r, c]),
                    ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if mat[r, c] > thresh else "#17211f",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Held-out Test Confusion Matrices (Deduplicated Split, n=1032)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. ROC curves
    plt.figure(figsize=(7.5, 5.2))
    colors = {"svc": "#087f6c", "logistic": "#2563eb", "naive_bayes": "#d97706"}
    for key, info in holdout_results.items():
        fpr, tpr, _ = roc_curve(y_test, info["y_prob"])
        auc_val = info["metrics"]["roc_auc"]
        plt.plot(fpr, tpr, lw=2, color=colors.get(key), label=f"{info['label']} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves on Held-out Test Set")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(DOCS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    df, dataset_stats = load_repaired_dataset()
    print("=== DATASET AUDIT ===")
    for k, v in dataset_stats.items():
        print(f"  {k}: {v}")

    y = df["target"].values
    model_specs = {
        "svc": {
            "label": "Calibrated LinearSVC",
            "short_label": "LinearSVC",
            "features": "Word (1-2) + Char (3-5) TF-IDF",
            "filename": "svc_pipeline.pkl",
            "text_col": "norm_text",
            "normalizer": "normalize_sms",
            "default": True,
            "calibration": "Platt/sigmoid calibrated (5-fold CV)",
        },
        "logistic": {
            "label": "Logistic Regression",
            "short_label": "Logistic Reg.",
            "features": "Word (1-2) + Char (3-5) TF-IDF",
            "filename": "lr_pipeline.pkl",
            "text_col": "norm_text",
            "normalizer": "normalize_sms",
            "default": False,
            "calibration": "Native log-loss probabilities",
        },
        "naive_bayes": {
            "label": "Multinomial Naive Bayes",
            "short_label": "Naive Bayes",
            "features": "Word (1-2) token counts",
            "filename": "nb_pipeline.pkl",
            "text_col": "nb_text",
            "normalizer": "normalize_for_nb",
            "default": False,
            "calibration": "Uncalibrated generative probabilities",
        },
    }

    # 1. Held-out stratified test split (zero leakage because df is deduplicated)
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    y_train, y_test = y[idx_train], y[idx_test]

    # 2. 5-fold stratified CV on the entire deduplicated dataset
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "dataset": dataset_stats,
        "split": {
            "train_size": int(len(idx_train)),
            "test_size": int(len(idx_test)),
            "cv_folds": 5,
            "leakage_free": True,
        },
        "models": {},
    }

    holdout_for_plots = {}
    print("\n=== TRAINING & EVALUATION ===")
    for key, spec in model_specs.items():
        X_text = df[spec["text_col"]].values

        # 5-fold CV
        oof_prob = np.zeros(len(df))
        for tr_idx, va_idx in skf.split(X_text, y):
            cv_pipe = build_pipeline(key)
            cv_pipe.fit(X_text[tr_idx], y[tr_idx])
            oof_prob[va_idx] = cv_pipe.predict_proba(X_text[va_idx])[:, 1]
        cv_metrics = compute_metrics(y, oof_prob)

        # Held-out test split
        ho_pipe = build_pipeline(key)
        ho_pipe.fit(X_text[idx_train], y_train)
        test_prob = ho_pipe.predict_proba(X_text[idx_test])[:, 1]
        test_metrics = compute_metrics(y_test, test_prob)

        print(f"\n[{spec['label']}]")
        print(f"  5-Fold CV : Acc={cv_metrics['accuracy']:.4f} Prec={cv_metrics['precision']:.4f} Rec={cv_metrics['recall']:.4f} F1={cv_metrics['f1']:.4f} AUC={cv_metrics['roc_auc']:.4f} Brier={cv_metrics['brier_score']:.4f} CM={cv_metrics['confusion_matrix']}")
        print(f"  Holdout   : Acc={test_metrics['accuracy']:.4f} Prec={test_metrics['precision']:.4f} Rec={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f} AUC={test_metrics['roc_auc']:.4f} Brier={test_metrics['brier_score']:.4f} CM={test_metrics['confusion_matrix']}")
        print(classification_report(y_test, (test_prob >= 0.5).astype(int), target_names=["ham", "spam"]))

        holdout_for_plots[key] = {
            "label": spec["label"],
            "y_prob": test_prob,
            "metrics": test_metrics,
        }

        # Final fit on all unique repaired messages for deployment
        final_pipe = build_pipeline(key)
        final_pipe.fit(X_text, y)
        artifact_path = MODELS_DIR / spec["filename"]
        joblib.dump(final_pipe, artifact_path, compress=3)
        size_kb = round(artifact_path.stat().st_size / 1024, 1)
        print(f"  Saved final model -> {artifact_path.name} ({size_kb} KB)")

        metrics_payload["models"][key] = {
            "label": spec["label"],
            "short_label": spec["short_label"],
            "features": spec["features"],
            "artifact": f"models/{spec['filename']}",
            "artifact_size_kb": size_kb,
            "default": spec["default"],
            "calibration": spec["calibration"],
            "cv_5fold": cv_metrics,
            "holdout_test": test_metrics,
        }

    save_plots(holdout_for_plots, y_test)
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved metrics -> {METRICS_PATH.name}")
    print(f"Saved plots   -> {DOCS_DIR / 'confusion_matrices.png'}, {DOCS_DIR / 'roc_curves.png'}")


if __name__ == "__main__":
    main()
