const form = document.querySelector("#prediction-form");
const messageInput = document.querySelector("#message");
const messageStats = document.querySelector("#message-stats");
const clearMessageButton = document.querySelector("#clear-message");
const analyzeButton = document.querySelector("#analyze-button");
const formError = document.querySelector("#form-error");

const resultPanel = document.querySelector("#result-panel");
const idleState = document.querySelector("#idle-state");
const resultContent = document.querySelector("#result-content");
const iconHam = document.querySelector("#icon-ham");
const iconSpam = document.querySelector("#icon-spam");
const resultLabel = document.querySelector("#result-label");
const copyButton = document.querySelector("#copy-result");
const copyLabel = document.querySelector("#copy-label");
const scoreHeading = document.querySelector("#score-heading");
const confidenceValue = document.querySelector("#confidence-value");
const confidenceFill = document.querySelector("#confidence-fill");
const calibrationNote = document.querySelector("#calibration-note");
const explanationText = document.querySelector("#explanation-text");
const cautionBanner = document.querySelector("#caution-banner");
const signalsBlock = document.querySelector("#signals-block");
const signalList = document.querySelector("#signal-list");
const termsBlock = document.querySelector("#terms-block");
const termChips = document.querySelector("#term-chips");
const spamProbability = document.querySelector("#spam-probability");
const hamProbability = document.querySelector("#ham-probability");
const modelName = document.querySelector("#model-name");
const featureName = document.querySelector("#feature-name");

const batchForm = document.querySelector("#batch-form");
const batchInput = document.querySelector("#batch-input");
const batchCount = document.querySelector("#batch-count");
const batchButton = document.querySelector("#batch-button");
const batchError = document.querySelector("#batch-error");
const batchResults = document.querySelector("#batch-results");
const batchSummary = document.querySelector("#batch-summary");
const batchBody = document.querySelector("#batch-body");

const tabSingle = document.querySelector("#tab-single");
const tabBatch = document.querySelector("#tab-batch");
const singlePanel = document.querySelector("#single-panel");
const batchPanel = document.querySelector("#batch-panel");

const historyBody = document.querySelector("#history-body");
const historyEmpty = document.querySelector("#history-empty");
const historyTableWrap = document.querySelector("#history-table-wrap");
const clearHistoryButton = document.querySelector("#clear-history");
const statsStrip = document.querySelector("#stats-strip");
const statTotal = document.querySelector("#stat-total");
const statSpam = document.querySelector("#stat-spam");
const statHam = document.querySelector("#stat-ham");
const statRate = document.querySelector("#stat-rate");

const metricsBody = document.querySelector("#metrics-body");
const datasetSummary = document.querySelector("#dataset-summary");
const statusDot = document.querySelector(".status-dot");
const statusText = document.querySelector("#status-text");

let history = [];
let lastResult = null;
const MAX_HISTORY = 12;

function formatPercent(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

function updateMessageStats() {
  const val = messageInput.value;
  const words = val.trim() ? val.trim().split(/\s+/).length : 0;
  messageStats.textContent = `${val.length} / 5000 · ${words} word${words === 1 ? "" : "s"}`;
  clearMessageButton.hidden = val.length === 0;
}

function updateBatchCount() {
  const lines = batchInput.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  batchCount.textContent = `${lines.length} / 20 lines`;
}

function switchTab(mode) {
  const isSingle = mode === "single";
  tabSingle.classList.toggle("active", isSingle);
  tabBatch.classList.toggle("active", !isSingle);
  tabSingle.setAttribute("aria-selected", String(isSingle));
  tabBatch.setAttribute("aria-selected", String(!isSingle));
  singlePanel.hidden = !isSingle;
  batchPanel.hidden = isSingle;
}

function showResult(result) {
  lastResult = result;
  const isSpam = result.prediction === "spam";

  resultPanel.classList.remove("idle", "spam", "ham");
  resultPanel.classList.add(result.prediction);
  idleState.hidden = true;
  resultContent.hidden = false;

  iconHam.hidden = isSpam;
  iconSpam.hidden = !isSpam;
  resultLabel.textContent = isSpam ? "Likely spam" : "Likely ham";

  scoreHeading.textContent = result.calibrated
    ? "Calibrated confidence"
    : "Uncalibrated model score";
  confidenceValue.textContent = formatPercent(result.confidence);
  calibrationNote.textContent = result.calibration_note;
  explanationText.textContent = result.explanation;

  spamProbability.textContent = formatPercent(result.spam_probability);
  hamProbability.textContent = formatPercent(result.ham_probability);
  modelName.textContent = result.model;
  featureName.textContent = result.features;

  const warnings = [];
  if (result.low_text_signal) {
    warnings.push("Low text signal: message contains very few words; interpret the score cautiously.");
  }
  if (result.has_transactional_terms) {
    warnings.push(
      "Note: automated bank alerts, OTPs, and delivery texts can occasionally trigger false flags on UCI-trained models."
    );
  }
  cautionBanner.hidden = warnings.length === 0;
  cautionBanner.textContent = warnings.join(" ");

  signalList.replaceChildren();
  const signals = Array.isArray(result.signals) ? result.signals : [];
  signalsBlock.hidden = signals.length === 0;
  signals.forEach((sig) => {
    const li = document.createElement("li");
    li.className = `signal-pill ${sig.kind || "info"}`;
    li.textContent = sig.label;
    li.title = sig.detail || "";
    signalList.appendChild(li);
  });

  termChips.replaceChildren();
  const terms = Array.isArray(result.top_terms) ? result.top_terms : [];
  termsBlock.hidden = terms.length === 0;
  terms.forEach((item) => {
    const chip = document.createElement("span");
    chip.className = `term-chip ${item.direction}`;
    const arrow = item.direction === "spam" ? "↑" : "↓";
    chip.textContent = `${arrow} ${item.term}`;
    chip.title = `${item.direction === "spam" ? "Pushes toward spam" : "Pushes toward ham"} (${item.weight})`;
    termChips.appendChild(chip);
  });

  confidenceFill.style.width = "0";
  window.requestAnimationFrame(() => {
    confidenceFill.style.width = formatPercent(result.confidence);
  });
}

function addToHistory(items) {
  items.forEach((item) => {
    history.unshift(item);
  });
  history = history.slice(0, MAX_HISTORY);
  renderHistory();
}

function renderHistory() {
  historyBody.replaceChildren();
  const total = history.length;
  historyEmpty.hidden = total > 0;
  historyTableWrap.hidden = total === 0;
  statsStrip.hidden = total === 0;

  if (total === 0) {
    return;
  }

  const spamCount = history.filter((item) => item.prediction === "spam").length;
  const hamCount = total - spamCount;
  statTotal.textContent = String(total);
  statSpam.textContent = String(spamCount);
  statHam.textContent = String(hamCount);
  statRate.textContent = formatPercent(spamCount / total, 0);

  history.forEach((item) => {
    const row = document.createElement("tr");

    const messageCell = document.createElement("td");
    messageCell.textContent = item.message;
    messageCell.title = item.message;

    const resultCell = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `result-badge ${item.prediction}`;
    badge.textContent = item.prediction;
    resultCell.appendChild(badge);

    const confidenceCell = document.createElement("td");
    confidenceCell.textContent = formatPercent(item.confidence);

    const modelCell = document.createElement("td");
    modelCell.textContent = item.model;

    row.append(messageCell, resultCell, confidenceCell, modelCell);
    historyBody.appendChild(row);
  });
}

async function submitMessage(event) {
  event.preventDefault();
  const message = messageInput.value.trim();
  const model = new FormData(form).get("model");

  formError.textContent = "";
  if (!message) {
    formError.textContent = "Enter an SMS message to analyze.";
    messageInput.focus();
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.querySelector("span").textContent = "Analyzing…";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, model }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }
    showResult(data);
    addToHistory([data]);
  } catch (error) {
    formError.textContent = error.message || "Could not reach the server.";
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector("span").textContent = "Analyze message";
  }
}

async function submitBatch(event) {
  event.preventDefault();
  const lines = batchInput.value
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  const model = new FormData(batchForm).get("batch_model");

  batchError.textContent = "";
  if (lines.length === 0) {
    batchError.textContent = "Enter at least one SMS message (one per line).";
    batchInput.focus();
    return;
  }
  if (lines.length > 20) {
    batchError.textContent = "Please analyze at most 20 messages per batch.";
    return;
  }

  batchButton.disabled = true;
  batchButton.querySelector("span").textContent = "Analyzing…";

  try {
    const response = await fetch("/api/predict-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: lines, model }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Batch prediction failed.");
    }

    batchResults.hidden = false;
    batchSummary.replaceChildren();

    const s = data.summary;
    [
      { text: `${s.total} analyzed`, cls: "" },
      { text: `${s.spam_count} spam`, cls: "spam" },
      { text: `${s.ham_count} ham`, cls: "ham" },
      { text: `${data.model}`, cls: "" },
    ].forEach((pillInfo) => {
      const span = document.createElement("span");
      span.className = `summary-pill ${pillInfo.cls}`.trim();
      span.textContent = pillInfo.text;
      batchSummary.appendChild(span);
    });

    batchBody.replaceChildren();
    data.results.forEach((item) => {
      const row = document.createElement("tr");

      const msgCell = document.createElement("td");
      msgCell.textContent = item.message;
      msgCell.title = item.message;

      const resCell = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = `result-badge ${item.prediction}`;
      badge.textContent = item.prediction;
      resCell.appendChild(badge);

      const probCell = document.createElement("td");
      probCell.textContent = formatPercent(item.spam_probability);

      const cueCell = document.createElement("td");
      cueCell.textContent =
        item.signals && item.signals.length > 0
          ? item.signals[0].label
          : "No strong cues";

      row.append(msgCell, resCell, probCell, cueCell);
      batchBody.appendChild(row);
    });

    addToHistory([...data.results].reverse());
  } catch (error) {
    batchError.textContent = error.message || "Could not reach the server.";
  } finally {
    batchButton.disabled = false;
    batchButton.querySelector("span").textContent = "Analyze batch";
  }
}

async function loadModelMetrics() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) {
      throw new Error("Metrics unavailable");
    }
    const payload = await response.json();
    const ds = payload.dataset || {};
    if (ds.unique_rows) {
      datasetSummary.textContent =
        `5-fold stratified cross-validation on ${ds.unique_rows.toLocaleString()} unique repaired messages ` +
        `(${ds.ham_count.toLocaleString()} ham, ${ds.spam_count.toLocaleString()} spam; ` +
        `${ds.duplicates_removed} duplicates removed and ${ds.repaired_truncated_rows} split CSV rows repaired — zero train/test leakage).`;
    }

    metricsBody.replaceChildren();
    const models = payload.models || {};
    Object.values(models).forEach((m) => {
      const cv = m.cv_5fold;
      if (!cv) {
        return;
      }
      const row = document.createElement("tr");

      const nameCell = document.createElement("td");
      nameCell.textContent = m.label;
      if (m.default) {
        const tag = document.createElement("span");
        tag.className = "default-tag";
        tag.textContent = "Default";
        nameCell.appendChild(tag);
      }

      const values = [
        formatPercent(cv.accuracy, 2),
        formatPercent(cv.precision, 2),
        formatPercent(cv.recall, 2),
        cv.f1.toFixed(4),
        cv.roc_auc.toFixed(4),
        String(cv.confusion_matrix.fn),
        String(cv.confusion_matrix.fp),
      ];

      row.appendChild(nameCell);
      values.forEach((val) => {
        const td = document.createElement("td");
        td.textContent = val;
        row.appendChild(td);
      });
      metricsBody.appendChild(row);
    });
  } catch {
    metricsBody.replaceChildren();
    const row = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 8;
    td.textContent = "Could not load model metrics right now.";
    row.appendChild(td);
    metricsBody.appendChild(row);
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) {
      throw new Error("Offline");
    }
    const data = await response.json();
    statusDot.classList.remove("offline");
    statusText.textContent = `${data.models.length} models ready`;
  } catch {
    statusDot.classList.add("offline");
    statusText.textContent = "API unavailable";
  }
}

async function copyLastResult() {
  if (!lastResult) {
    return;
  }
  const summary = [
    `SMS Classification: ${lastResult.prediction.toUpperCase()}`,
    `Spam score: ${formatPercent(lastResult.spam_probability)} (${lastResult.calibrated ? "calibrated" : "uncalibrated"})`,
    `Model: ${lastResult.model}`,
    `Explanation: ${lastResult.explanation}`,
  ].join("\n");

  try {
    await navigator.clipboard.writeText(summary);
    copyLabel.textContent = "Copied";
    window.setTimeout(() => {
      copyLabel.textContent = "Copy";
    }, 1600);
  } catch {
    copyLabel.textContent = "Failed";
    window.setTimeout(() => {
      copyLabel.textContent = "Copy";
    }, 1600);
  }
}

document.querySelectorAll(".example-button").forEach((button) => {
  button.addEventListener("click", () => {
    messageInput.value = button.dataset.example;
    formError.textContent = "";
    updateMessageStats();
    messageInput.focus();
  });
});

clearMessageButton.addEventListener("click", () => {
  messageInput.value = "";
  formError.textContent = "";
  updateMessageStats();
  messageInput.focus();
});

clearHistoryButton.addEventListener("click", () => {
  history = [];
  renderHistory();
});

copyButton.addEventListener("click", copyLastResult);
tabSingle.addEventListener("click", () => switchTab("single"));
tabBatch.addEventListener("click", () => switchTab("batch"));

messageInput.addEventListener("input", updateMessageStats);
batchInput.addEventListener("input", updateBatchCount);
form.addEventListener("submit", submitMessage);
batchForm.addEventListener("submit", submitBatch);

messageInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    form.requestSubmit();
  }
});

batchInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    batchForm.requestSubmit();
  }
});

updateMessageStats();
updateBatchCount();
renderHistory();
checkHealth();
loadModelMetrics();
