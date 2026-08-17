// Redline — frontend logic. Vanilla JS, no build step.

const uploadState = document.getElementById("upload-state");
const loadingState = document.getElementById("loading-state");
const resultsState = document.getElementById("results-state");

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const dropzoneLabel = document.getElementById("dropzone-label");

const chipRow = document.getElementById("chip-row");
const docTypeInput = document.getElementById("doc-type-input");

const form = document.getElementById("review-form");
const submitBtn = document.getElementById("submit-btn");
const formError = document.getElementById("form-error");

const loadingLabel = document.getElementById("loading-label");

const newReviewBtn = document.getElementById("new-review-btn");

let selectedFile = null;

// ---------------- Dropzone ----------------

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  })
);

["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
  })
);

dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) setSelectedFile(file);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setSelectedFile(fileInput.files[0]);
});

function setSelectedFile(file) {
  const okExt = /\.(txt|pdf)$/i.test(file.name);
  if (!okExt) {
    showFormError("Please upload a .txt or .pdf file.");
    return;
  }
  if (file.size > 5 * 1024 * 1024) {
    showFormError("File is larger than 5 MB — trim it down for this PoC.");
    return;
  }
  hideFormError();
  selectedFile = file;
  dropzone.classList.add("has-file");
  dropzoneLabel.textContent = file.name;
  updateSubmitState();
}

// ---------------- Document type chips ----------------

chipRow.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (!chip) return;

  const alreadySelected = chip.classList.contains("is-selected");
  [...chipRow.children].forEach((c) => c.classList.remove("is-selected"));

  if (alreadySelected) {
    docTypeInput.value = "";
  } else {
    chip.classList.add("is-selected");
    docTypeInput.value = chip.dataset.value;
  }
});

docTypeInput.addEventListener("input", () => {
  [...chipRow.children].forEach((c) => c.classList.remove("is-selected"));
});

// ---------------- Submit gating ----------------

function updateSubmitState() {
  submitBtn.disabled = !selectedFile;
}

function showFormError(msg) {
  formError.textContent = msg;
  formError.hidden = false;
}
function hideFormError() {
  formError.hidden = true;
}

// ---------------- Submit ----------------

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile) return;

  hideFormError();
  showStage(loadingState);
  animateLoadingLabel();

  const formData = new FormData();
  formData.append("file", selectedFile);
  formData.append("document_type", docTypeInput.value.trim());

  try {
    const resp = await fetch("/api/review", { method: "POST", body: formData });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: "Something went wrong." }));
      throw new Error(err.detail || `Request failed (${resp.status})`);
    }
    const report = await resp.json();
    renderResults(report);
    showStage(resultsState);
  } catch (err) {
    showStage(uploadState);
    showFormError(err.message || "The review failed. Try again.");
  }
});

function animateLoadingLabel() {
  const messages = [
    "Reading the document…",
    "Splitting it into clauses…",
    "Weighing each clause against typical terms…",
    "Deciding where it needs more context…",
    "Drafting the redline…",
  ];
  let i = 0;
  loadingLabel.textContent = messages[0];
  const interval = setInterval(() => {
    i = (i + 1) % messages.length;
    loadingLabel.textContent = messages[i];
    if (loadingState.hidden) clearInterval(interval);
  }, 2200);
}

// ---------------- Stage switching ----------------

function showStage(stage) {
  [uploadState, loadingState, resultsState].forEach((s) => (s.hidden = true));
  stage.hidden = false;
}

newReviewBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  dropzone.classList.remove("has-file");
  dropzoneLabel.textContent = "Drag a file here, or click to browse";
  docTypeInput.value = "";
  [...chipRow.children].forEach((c) => c.classList.remove("is-selected"));
  updateSubmitState();
  showStage(uploadState);
});

// ---------------- Rendering results ----------------

const RISK_LABEL = { risky: "Risky", unusual: "Unusual", standard: "Standard" };
const RISK_ORDER = { risky: 0, unusual: 1, standard: 2 };

function renderResults(report) {
  document.getElementById("result-doc-name").textContent = report.document_name;
  document.getElementById("result-doc-type").textContent =
    report.document_type || "Document type not specified";

  const concernsList = document.getElementById("top-concerns-list");
  concernsList.innerHTML = "";
  (report.top_concerns || []).forEach((concern) => {
    const li = document.createElement("li");
    li.textContent = concern;
    concernsList.appendChild(li);
  });

  const counts = { risky: 0, unusual: 0, standard: 0 };
  report.findings.forEach((f) => counts[f.risk]++);
  const countsEl = document.getElementById("summary-counts");
  countsEl.innerHTML = `
    <span class="count-pill"><span class="count-dot count-dot--risky"></span>${counts.risky} risky</span>
    <span class="count-pill"><span class="count-dot count-dot--unusual"></span>${counts.unusual} unusual</span>
    <span class="count-pill"><span class="count-dot count-dot--standard"></span>${counts.standard} standard</span>
  `;

  const clauseList = document.getElementById("clause-list");
  clauseList.innerHTML = "";

  const sorted = [...report.findings].sort((a, b) => RISK_ORDER[a.risk] - RISK_ORDER[b.risk]);

  sorted.forEach((f) => {
    const el = document.createElement("article");
    el.className = `clause clause--${f.risk}`;

    const questionHtml =
      f.question && !f.clarification
        ? `<p class="clause__question">Agent flagged: “${escapeHtml(f.question)}” — worth answering yourself.</p>`
        : "";

    el.innerHTML = `
      <div class="clause__body">
        <div class="clause__id">${escapeHtml(f.clause_id)}</div>
        <h3 class="clause__heading">${escapeHtml(f.heading)}</h3>
        <p class="clause__text">${escapeHtml(f.clause_text || "")}</p>
      </div>
      <div class="clause__note">
        <span class="badge">${RISK_LABEL[f.risk] || f.risk}</span>
        <p class="clause__plain">${escapeHtml(f.plain_english)}</p>
        <p class="clause__reasoning">${escapeHtml(f.reasoning)}</p>
        ${questionHtml}
      </div>
    `;
    clauseList.appendChild(el);
  });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}