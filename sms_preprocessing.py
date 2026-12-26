"""Shared, zero-dependency SMS normalization and signal-extraction helpers.

Used identically during model training (`sms_spam_detection.py`) and web
inference (`app.py`) to eliminate training/serving skew and avoid runtime
downloads of external NLTK corpora in clean production environments.
"""

from __future__ import annotations

import re
from typing import Dict, List

# Standard English function words (matches common stopword lists without
# requiring an NLTK corpus download at startup).
STOP_WORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "did", "do",
    "does", "doing", "don", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my",
    "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "you", "your",
    "yours", "yourself", "yourselves",
})

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)\S+|"
    r"\b[a-z0-9-]+\.(?:com|net|org|info|biz|uk|co\.uk|xyz|top|ly|gg|io|me|link|vip|click|cc|in)\b(?:/\S*)?",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
CURRENCY_PATTERN = re.compile(
    r"(?:å£|£|\$|€|₹)\s*\d[\d,.]*|"
    r"\b(?:inr|usd|gbp|eur|rs\.?)\s*\d[\d,.]*|"
    r"\b\d[\d,.]*\s*(?:pounds|dollars|euros|rupees|cash|p/day|p/msg|ppm|ppw)\b",
    re.IGNORECASE,
)
CURRENCY_SYMBOL_PATTERN = re.compile(r"(?:å£|£|\$|€|₹)")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{6,}\d)(?!\w)")
SHORTCODE_PATTERN = re.compile(r"\b\d{4,6}\b")
PERCENT_PATTERN = re.compile(r"\b\d+\s*%")
NUMBER_PATTERN = re.compile(r"\d+")
ALPHA_WORD_PATTERN = re.compile(r"[a-z]{2,}", re.IGNORECASE)

URGENCY_KEYWORDS = frozenset({
    "urgent", "immediately", "asap", "now", "hurry", "limited", "expires",
    "suspended", "verify", "locked", "alert", "final", "warning", "action",
})
REWARD_KEYWORDS = frozenset({
    "free", "win", "winner", "won", "prize", "cash", "reward", "jackpot",
    "claim", "bonus", "gift", "selected", "congratulations", "voucher",
    "offer", "guaranteed", "iphone",
})
CTA_KEYWORDS = frozenset({
    "click", "reply", "call", "text", "txt", "stop", "unsubscribe", "send",
    "visit", "tap", "apply", "subscribe",
})
TRANSACTIONAL_KEYWORDS = frozenset({
    "otp", "debited", "credited", "transaction", "statement", "delivery",
    "shipped", "order", "invoice", "receipt", "password", "login", "bank",
})


def normalize_sms(text: str) -> str:
    """Normalize SMS text while preserving high-signal structural placeholders.

    Replaces URLs, emails, currency amounts, phone numbers, shortcodes,
    percentages, and numbers with canonical tokens so word and character
    n-gram models generalize across unseen links, prizes, and phone numbers.
    """
    normalized = str(text).lower()
    normalized = URL_PATTERN.sub(" urltoken ", normalized)
    normalized = EMAIL_PATTERN.sub(" emailtoken ", normalized)
    normalized = CURRENCY_PATTERN.sub(" moneytoken ", normalized)
    normalized = CURRENCY_SYMBOL_PATTERN.sub(" moneytoken ", normalized)
    normalized = PHONE_PATTERN.sub(" phonetoken ", normalized)
    normalized = SHORTCODE_PATTERN.sub(" shortcodetoken ", normalized)
    normalized = PERCENT_PATTERN.sub(" percenttoken ", normalized)
    normalized = NUMBER_PATTERN.sub(" numtoken ", normalized)
    normalized = re.sub(r"!{2,}", " !! ", normalized)
    normalized = re.sub(r"\?{2,}", " ?? ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def normalize_for_nb(text: str) -> str:
    """Clean tokenized representation for count-based Multinomial Naive Bayes."""
    normalized = normalize_sms(text)
    normalized = re.sub(r"[^a-z\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    tokens = [
        tok
        for tok in normalized.split()
        if tok.endswith("token") or (tok not in STOP_WORDS and len(tok) > 1)
    ]
    return " ".join(tokens)


def extract_sms_signals(text: str) -> Dict[str, object]:
    """Compute transparent surface cues and message statistics for the UI."""
    raw = str(text)
    lower = raw.lower()
    words = ALPHA_WORD_PATTERN.findall(lower)
    word_set = set(words)

    urls = URL_PATTERN.findall(raw)
    emails = EMAIL_PATTERN.findall(raw)
    phones = PHONE_PATTERN.findall(raw)
    currencies = CURRENCY_PATTERN.findall(raw)
    if not currencies and CURRENCY_SYMBOL_PATTERN.search(raw):
        currencies = CURRENCY_SYMBOL_PATTERN.findall(raw)
    # Remove phone matches before checking shortcodes so substrings don't double-count
    raw_without_phones = PHONE_PATTERN.sub(" ", raw)
    shortcodes = SHORTCODE_PATTERN.findall(raw_without_phones)
    exclamations = raw.count("!")
    alpha_chars = [ch for ch in raw if ch.isalpha()]
    uppercase_ratio = (
        sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
        if alpha_chars
        else 0.0
    )

    urgency_hits = sorted(word_set & URGENCY_KEYWORDS)
    reward_hits = sorted(word_set & REWARD_KEYWORDS)
    cta_hits = sorted(word_set & CTA_KEYWORDS)
    transactional_hits = sorted(word_set & TRANSACTIONAL_KEYWORDS)

    signals: List[Dict[str, str]] = []
    if urls:
        signals.append({
            "kind": "risk",
            "label": f"Contains link ({len(urls)})",
            "detail": "Links are commonly used in phishing and promotional SMS.",
        })
    if phones:
        signals.append({
            "kind": "risk",
            "label": f"Contains phone number ({len(phones)})",
            "detail": "Callback numbers often appear in prize, loan, or support scams.",
        })
    if shortcodes:
        signals.append({
            "kind": "caution",
            "label": f"Contains 4–6 digit code ({len(shortcodes)})",
            "detail": "Could be a spam shortcode or a legitimate OTP/verification code.",
        })
    if currencies:
        signals.append({
            "kind": "risk",
            "label": "Mentions money or currency",
            "detail": "Currency amounts appear frequently in cash prize and billing alerts.",
        })
    if emails:
        signals.append({
            "kind": "caution",
            "label": f"Contains email address ({len(emails)})",
            "detail": "External contact details are uncommon in personal SMS.",
        })
    if urgency_hits:
        signals.append({
            "kind": "risk",
            "label": f"Urgency terms: {', '.join(urgency_hits[:4])}",
            "detail": "Scams often pressure recipients to act immediately.",
        })
    if reward_hits:
        signals.append({
            "kind": "risk",
            "label": f"Prize/offer terms: {', '.join(reward_hits[:4])}",
            "detail": "Promotional and sweepstakes wording strongly correlates with spam.",
        })
    if cta_hits:
        signals.append({
            "kind": "caution",
            "label": f"Call-to-action terms: {', '.join(cta_hits[:4])}",
            "detail": "Direct prompts to reply, call, or click can indicate unsolicited campaigns.",
        })
    if exclamations >= 2 or (len(alpha_chars) >= 12 and uppercase_ratio >= 0.45):
        signals.append({
            "kind": "caution",
            "label": "Heavy emphasis (caps/exclamation)",
            "detail": "Excessive uppercase text or exclamation marks are common in bulk promotions.",
        })
    if transactional_hits:
        signals.append({
            "kind": "info",
            "label": f"Automated/banking terms: {', '.join(transactional_hits[:4])}",
            "detail": (
                "Because the training dataset is from ~2012, legitimate bank alerts or OTPs "
                "can sometimes be flagged—always verify sender identity directly."
            ),
        })

    low_text_signal = len(words) < 2

    return {
        "char_count": len(raw),
        "word_count": len(raw.split()),
        "alpha_word_count": len(words),
        "low_text_signal": low_text_signal,
        "has_transactional_terms": bool(transactional_hits),
        "has_url": bool(urls),
        "has_phone": bool(phones),
        "has_currency": bool(currencies),
        "signals": signals,
    }


def explain_text_features(pipeline, normalized_text: str, model_key: str, top_k: int = 6) -> List[Dict[str, object]]:
    """Extract top positive/negative term contributions for a single message."""
    try:
        if model_key == "logistic":
            vec = pipeline.named_steps["features"]
            clf = pipeline.named_steps["clf"]
            x = vec.transform([normalized_text])
            names = vec.get_feature_names_out()
            coefs = clf.coef_[0]
            contribs = x.toarray()[0] * coefs
        elif model_key == "svc":
            vec = pipeline.named_steps["features"]
            cal = pipeline.named_steps["clf"]
            # Average coefficients across calibrated LinearSVC folds for stability
            coef_list = [cc.estimator.coef_[0] for cc in cal.calibrated_classifiers_]
            coefs = sum(coef_list) / len(coef_list)
            x = vec.transform([normalized_text])
            names = vec.get_feature_names_out()
            contribs = x.toarray()[0] * coefs
        elif model_key == "naive_bayes":
            vec = pipeline.named_steps["vec"]
            clf = pipeline.named_steps["clf"]
            x = vec.transform([normalized_text])
            names = vec.get_feature_names_out()
            log_odds = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            contribs = x.toarray()[0] * log_odds
        else:
            return []

        nonzero_idx = [i for i, v in enumerate(contribs) if abs(v) > 1e-6]
        if not nonzero_idx:
            return []

        # Prioritize human-readable word features over raw char n-grams
        items = []
        for idx in nonzero_idx:
            raw_name = str(names[idx])
            if raw_name.startswith("char__"):
                continue
            label = raw_name.replace("word__", "").strip()
            if not label:
                continue
            items.append({
                "term": label,
                "weight": round(float(contribs[idx]), 4),
                "direction": "spam" if contribs[idx] > 0 else "ham",
            })

        # Fallback to char features only if no word features contributed
        if not items:
            for idx in nonzero_idx:
                label = str(names[idx]).replace("char__", "").strip()
                if not label:
                    continue
                items.append({
                    "term": label,
                    "weight": round(float(contribs[idx]), 4),
                    "direction": "spam" if contribs[idx] > 0 else "ham",
                })

        items.sort(key=lambda item: abs(item["weight"]), reverse=True)
        return items[:top_k]
    except Exception:
        return []
