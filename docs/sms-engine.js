/**
 * Client-side ML inference engine for SMS Spam Detection (GitHub Pages).
 *
 * Mirrors `sms_preprocessing.py` and scikit-learn's `FeatureUnion`
 * (`word` 1-2 TF-IDF + `char_wb` 3-5 TF-IDF, `sublinear_tf=True`, L2 norm),
 * Calibrated LinearSVC, Logistic Regression, and Multinomial Naive Bayes.
 * All predictions execute locally in the browser using exported real weights.
 */

const STOP_WORDS = new Set([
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
]);

const URL_RE = /(?:https?:\/\/|www\.)\S+|\b[a-z0-9-]+\.(?:com|net|org|info|biz|uk|co\.uk|xyz|top|ly|gg|io|me|link|vip|click|cc|in)\b(?:\/\S*)?/gi;
const EMAIL_RE = /\b[\w.+-]+@[\w-]+\.[\w.-]+\b/gi;
const CURRENCY_RE = /(?:å£|£|\$|€|₹)\s*\d[\d,.]*|\b(?:inr|usd|gbp|eur|rs\.?)\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:pounds|dollars|euros|rupees|cash|p\/day|p\/msg|ppm|ppw)\b/gi;
const CURRENCY_SYM_RE = /(?:å£|£|\$|€|₹)/g;
const PHONE_RE = /(?<![A-Za-z0-9_])(?:\+?\d[\d\s\-()]{6,}\d)(?![A-Za-z0-9_])/g;
const SHORTCODE_RE = /\b\d{4,6}\b/g;
const PERCENT_RE = /\b\d+\s*%/g;
const NUM_RE = /\d+/g;
const ALPHA_WORD_RE = /[a-z]{2,}/gi;
const SK_TOKEN_RE = /[a-z0-9_]{2,}/g;

const URGENCY_KEYWORDS = new Set([
  "urgent", "immediately", "asap", "now", "hurry", "limited", "expires",
  "suspended", "verify", "locked", "alert", "final", "warning", "action",
]);
const REWARD_KEYWORDS = new Set([
  "free", "win", "winner", "won", "prize", "cash", "reward", "jackpot",
  "claim", "bonus", "gift", "selected", "congratulations", "voucher",
  "offer", "guaranteed", "iphone",
]);
const CTA_KEYWORDS = new Set([
  "click", "reply", "call", "text", "txt", "stop", "unsubscribe", "send",
  "visit", "tap", "apply", "subscribe",
]);
const TRANSACTIONAL_KEYWORDS = new Set([
  "otp", "debited", "credited", "transaction", "statement", "delivery",
  "shipped", "order", "invoice", "receipt", "password", "login", "bank",
]);

function resetAndMatchAll(regex, text) {
  const fresh = new RegExp(regex.source, regex.flags);
  return text.match(fresh) || [];
}

export function normalizeSms(text) {
  let t = String(text).toLowerCase();
  t = t.replace(new RegExp(URL_RE.source, "gi"), " urltoken ");
  t = t.replace(new RegExp(EMAIL_RE.source, "gi"), " emailtoken ");
  t = t.replace(new RegExp(CURRENCY_RE.source, "gi"), " moneytoken ");
  t = t.replace(new RegExp(CURRENCY_SYM_RE.source, "g"), " moneytoken ");
  t = t.replace(new RegExp(PHONE_RE.source, "g"), " phonetoken ");
  t = t.replace(new RegExp(SHORTCODE_RE.source, "g"), " shortcodetoken ");
  t = t.replace(new RegExp(PERCENT_RE.source, "g"), " percenttoken ");
  t = t.replace(new RegExp(NUM_RE.source, "g"), " numtoken ");
  t = t.replace(/!{2,}/g, " !! ");
  t = t.replace(/\?{2,}/g, " ?? ");
  t = t.replace(/\s+/g, " ").trim();
  return t;
}

export function normalizeForNb(text) {
  let t = normalizeSms(text);
  t = t.replace(/[^a-z\s]/g, " ");
  t = t.replace(/\s+/g, " ").trim();
  if (!t) return "";
  return t
    .split(" ")
    .filter((tok) => tok.endsWith("token") || (!STOP_WORDS.has(tok) && tok.length > 1))
    .join(" ");
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function tokenizeSklearn(text) {
  return resetAndMatchAll(SK_TOKEN_RE, text.toLowerCase());
}

function buildCountMap(items) {
  const counts = new Map();
  for (const item of items) {
    counts.set(item, (counts.get(item) || 0) + 1);
  }
  return counts;
}

function computeSparseTfidf(items, vocab, idf) {
  const counts = buildCountMap(items);
  const entries = [];
  let normSq = 0;

  for (const [term, count] of counts.entries()) {
    const idx = vocab.get(term);
    if (idx === undefined) continue;
    const tf = 1.0 + Math.log(count);
    const val = tf * idf[idx];
    entries.push([idx, val, term]);
    normSq += val * val;
  }

  if (normSq > 0) {
    const invNorm = 1.0 / Math.sqrt(normSq);
    for (const e of entries) {
      e[1] *= invNorm;
    }
  }
  return entries;
}

export function extractSmsSignals(text) {
  const raw = String(text);
  const words = resetAndMatchAll(ALPHA_WORD_RE, raw.toLowerCase());
  const wordSet = new Set(words);

  const urls = resetAndMatchAll(URL_RE, raw);
  const emails = resetAndMatchAll(EMAIL_RE, raw);
  const phones = resetAndMatchAll(PHONE_RE, raw);
  let currencies = resetAndMatchAll(CURRENCY_RE, raw);
  if (currencies.length === 0 && new RegExp(CURRENCY_SYM_RE.source).test(raw)) {
    currencies = resetAndMatchAll(CURRENCY_SYM_RE, raw);
  }
  const withoutPhones = raw.replace(new RegExp(PHONE_RE.source, "g"), " ");
  const shortcodes = resetAndMatchAll(SHORTCODE_RE, withoutPhones);
  const exclamations = (raw.match(/!/g) || []).length;
  const alphaChars = raw.match(/[A-Za-z]/g) || [];
  const upperCount = alphaChars.filter((c) => c >= "A" && c <= "Z").length;
  const upperRatio = alphaChars.length > 0 ? upperCount / alphaChars.length : 0;

  const hits = (set) => [...wordSet].filter((w) => set.has(w)).sort();
  const urgencyHits = hits(URGENCY_KEYWORDS);
  const rewardHits = hits(REWARD_KEYWORDS);
  const ctaHits = hits(CTA_KEYWORDS);
  const transactionalHits = hits(TRANSACTIONAL_KEYWORDS);

  const signals = [];
  if (urls.length) {
    signals.push({
      kind: "risk",
      label: `Contains link (${urls.length})`,
      detail: "Links are commonly used in phishing and promotional SMS.",
    });
  }
  if (phones.length) {
    signals.push({
      kind: "risk",
      label: `Contains phone number (${phones.length})`,
      detail: "Callback numbers often appear in prize, loan, or support scams.",
    });
  }
  if (shortcodes.length) {
    signals.push({
      kind: "caution",
      label: `Contains 4–6 digit code (${shortcodes.length})`,
      detail: "Could be a spam shortcode or a legitimate OTP/verification code.",
    });
  }
  if (currencies.length) {
    signals.push({
      kind: "risk",
      label: "Mentions money or currency",
      detail: "Currency amounts appear frequently in cash prize and billing alerts.",
    });
  }
  if (emails.length) {
    signals.push({
      kind: "caution",
      label: `Contains email address (${emails.length})`,
      detail: "External contact details are uncommon in personal SMS.",
    });
  }
  if (urgencyHits.length) {
    signals.push({
      kind: "risk",
      label: `Urgency terms: ${urgencyHits.slice(0, 4).join(", ")}`,
      detail: "Scams often pressure recipients to act immediately.",
    });
  }
  if (rewardHits.length) {
    signals.push({
      kind: "risk",
      label: `Prize/offer terms: ${rewardHits.slice(0, 4).join(", ")}`,
      detail: "Promotional and sweepstakes wording strongly correlates with spam.",
    });
  }
  if (ctaHits.length) {
    signals.push({
      kind: "caution",
      label: `Call-to-action terms: ${ctaHits.slice(0, 4).join(", ")}`,
      detail: "Direct prompts to reply, call, or click can indicate unsolicited campaigns.",
    });
  }
  if (exclamations >= 2 || (alphaChars.length >= 12 && upperRatio >= 0.45)) {
    signals.push({
      kind: "caution",
      label: "Heavy emphasis (caps/exclamation)",
      detail: "Excessive uppercase text or exclamation marks are common in bulk promotions.",
    });
  }
  if (transactionalHits.length) {
    signals.push({
      kind: "info",
      label: `Automated/banking terms: ${transactionalHits.slice(0, 4).join(", ")}`,
      detail:
        "Because the training dataset is from ~2012, legitimate bank alerts or OTPs can sometimes be flagged—always verify sender identity directly.",
    });
  }

  return {
    char_count: raw.length,
    word_count: raw.trim() ? raw.trim().split(/\s+/).length : 0,
    low_text_signal: words.length < 2,
    has_transactional_terms: transactionalHits.length > 0,
    signals,
  };
}

function buildExplanation(prediction, spamProbability, modelLabel, calibrated, signalsInfo, topTerms) {
  if (signalsInfo.low_text_signal) {
    return (
      `This message contains very little recognizable text, so ${modelLabel} ` +
      "relied primarily on formatting, numbers, or symbol patterns. Treat this score cautiously."
    );
  }

  const pct = `${(spamProbability * 100).toFixed(1)}%`;
  const scoreKind = calibrated ? "calibrated probability" : "uncalibrated score";
  const cueLabels = signalsInfo.signals
    .filter((s) => s.kind === "risk")
    .map((s) => s.label.toLowerCase());

  if (prediction === "spam") {
    const base = `${modelLabel} flagged this message as likely spam (${pct} ${scoreKind}).`;
    if (cueLabels.length) {
      return `${base} Risk cues detected: ${cueLabels.slice(0, 3).join(", ")}.`;
    }
    const spamTerms = topTerms.filter((t) => t.direction === "spam").slice(0, 3).map((t) => t.term);
    if (spamTerms.length) {
      return `${base} Language patterns pushing toward spam include: ${spamTerms.join(", ")}.`;
    }
    return `${base} Its wording closely matches promotional or unsolicited messages in the training data.`;
  }

  const base = `${modelLabel} classified this message as likely legitimate (${pct} spam ${scoreKind}).`;
  const hamTerms = topTerms.filter((t) => t.direction === "ham").slice(0, 3).map((t) => t.term);
  if (hamTerms.length) {
    return `${base} Conversational cues include: ${hamTerms.join(", ")}.`;
  }
  if (cueLabels.length) {
    return `${base} Note that some cautious cues appeared (${cueLabels.slice(0, 2).join(", ")}), so verify unexpected requests.`;
  }
  return `${base} It lacks the promotional or phishing patterns commonly seen in spam.`;
}

export class SmsClassifierEngine {
  constructor(weights) {
    this.weights = weights;
    this.wordVocab = new Map();
    weights.tfidf.word_terms.forEach((term, idx) => this.wordVocab.set(term, idx));
    this.charVocab = new Map();
    weights.tfidf.char_terms.forEach((term, idx) => this.charVocab.set(term, idx));
    this.nbVocab = new Map();
    weights.naive_bayes.terms.forEach((term, idx) => this.nbVocab.set(term, idx));
    this.nWord = weights.tfidf.n_word;
  }

  _extractWordAndCharNgrams(normalized) {
    const tokens = tokenizeSklearn(normalized);
    const wordNgrams = [...tokens];
    for (let i = 0; i < tokens.length - 1; i++) {
      wordNgrams.push(`${tokens[i]} ${tokens[i + 1]}`);
    }

    const charNgrams = [];
    const wsTokens = normalized.trim() ? normalized.trim().split(/\s+/) : [];
    for (const tok of wsTokens) {
      const padded = ` ${tok} `;
      const len = padded.length;
      for (let n = 3; n <= 5; n++) {
        if (len < n) continue;
        for (let i = 0; i <= len - n; i++) {
          charNgrams.push(padded.slice(i, i + n));
        }
      }
    }
    return { tokens, wordNgrams, charNgrams };
  }

  classify(message, modelKey = "svc") {
    const signalsInfo = extractSmsSignals(message);
    let spamProbability = 0.5;
    let modelMeta;
    let cleaned = "";
    const wordContribs = [];
    const charContribs = [];

    if (modelKey === "naive_bayes") {
      modelMeta = this.weights.naive_bayes;
      cleaned = normalizeForNb(message);
      const tokens = tokenizeSklearn(cleaned);
      const ngrams = [...tokens];
      for (let i = 0; i < tokens.length - 1; i++) {
        ngrams.push(`${tokens[i]} ${tokens[i + 1]}`);
      }
      const counts = buildCountMap(ngrams);
      let logit = modelMeta.prior_diff;
      for (const [term, count] of counts.entries()) {
        const idx = this.nbVocab.get(term);
        if (idx === undefined) continue;
        const weight = count * modelMeta.log_odds[idx];
        logit += weight;
        if (Math.abs(weight) > 1e-6) {
          wordContribs.push({
            term,
            weight: Number(weight.toFixed(4)),
            direction: weight > 0 ? "spam" : "ham",
          });
        }
      }
      spamProbability = sigmoid(logit);
    } else {
      modelMeta = modelKey === "logistic" ? this.weights.logistic : this.weights.svc;
      cleaned = normalizeSms(message);
      const { wordNgrams, charNgrams } = this._extractWordAndCharNgrams(cleaned);
      const wordEntries = computeSparseTfidf(wordNgrams, this.wordVocab, this.weights.tfidf.word_idf);
      const charEntries = computeSparseTfidf(charNgrams, this.charVocab, this.weights.tfidf.char_idf);

      let score = modelMeta.intercept;
      for (const [idx, val, term] of wordEntries) {
        const contrib = val * modelMeta.coef[idx];
        score += contrib;
        if (Math.abs(contrib) > 1e-6) {
          wordContribs.push({
            term,
            weight: Number(contrib.toFixed(4)),
            direction: contrib > 0 ? "spam" : "ham",
          });
        }
      }
      for (const [idx, val, term] of charEntries) {
        const contrib = val * modelMeta.coef[this.nWord + idx];
        score += contrib;
        if (Math.abs(contrib) > 1e-6) {
          charContribs.push({
            term,
            weight: Number(contrib.toFixed(4)),
            direction: contrib > 0 ? "spam" : "ham",
          });
        }
      }

      if (modelKey === "logistic") {
        spamProbability = sigmoid(score);
      } else {
        spamProbability = sigmoid(-(modelMeta.platt_a * score + modelMeta.platt_b));
      }
    }

    spamProbability = Math.min(Math.max(spamProbability, 0.0), 1.0);
    const predictedClass = spamProbability >= 0.5 ? 1 : 0;
    const prediction = predictedClass === 1 ? "spam" : "ham";
    const confidence = predictedClass === 1 ? spamProbability : 1.0 - spamProbability;

    const chosenTerms = (wordContribs.length > 0 ? wordContribs : charContribs)
      .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      .slice(0, 6);

    const explanation = buildExplanation(
      prediction,
      spamProbability,
      modelMeta.label,
      modelMeta.calibrated,
      signalsInfo,
      chosenTerms,
    );

    return {
      message,
      prediction,
      confidence: Number(confidence.toFixed(4)),
      spam_probability: Number(spamProbability.toFixed(4)),
      ham_probability: Number((1.0 - spamProbability).toFixed(4)),
      calibrated: modelMeta.calibrated,
      calibration_note: modelMeta.calibration_note,
      model: modelMeta.label,
      model_key: modelKey,
      features: modelMeta.features,
      char_count: signalsInfo.char_count,
      word_count: signalsInfo.word_count,
      low_text_signal: signalsInfo.low_text_signal,
      has_transactional_terms: signalsInfo.has_transactional_terms,
      signals: signalsInfo.signals,
      top_terms: chosenTerms,
      processed_text: cleaned,
      explanation,
    };
  }
}
