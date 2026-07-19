"use strict";

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const statusBox = document.getElementById("status");
const resultsBox = document.getElementById("results");
const historyList = document.getElementById("history-list");
const historyEmpty = document.getElementById("history-empty");

// ---------------------------------------------------------------------------
// Upload handling
// ---------------------------------------------------------------------------

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    analyzeFile(fileInput.files[0]);
    fileInput.value = "";
  }
});

["dragenter", "dragover"].forEach((name) =>
  dropzone.addEventListener(name, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);

["dragleave", "drop"].forEach((name) =>
  dropzone.addEventListener(name, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);

dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) analyzeFile(file);
});

async function analyzeFile(file) {
  showStatus(`Analyzing "${file.name}" — this can take a few seconds…`, "info");
  resultsBox.hidden = true;

  const form = new FormData();
  form.append("file", file);

  try {
    const response = await fetch("/api/analyze", { method: "POST", body: form });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = payload?.detail ?? `Request failed (${response.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    hideStatus();
    renderRecord(payload);
    await refreshHistory(payload.id);
  } catch (err) {
    showStatus(err.message || "Something went wrong.", "error");
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function renderRecord(record) {
  document.getElementById("result-filename").textContent = record.filename;

  const badge = document.getElementById("sentiment-badge");
  badge.textContent = record.result.sentiment;
  badge.className = `badge ${record.result.sentiment}`;

  const created = new Date(record.created_at);
  document.getElementById("result-meta").textContent =
    `${record.char_count.toLocaleString()} characters analyzed · ${created.toLocaleString()}`;

  document.getElementById("result-summary").textContent = record.result.summary;
  document.getElementById("result-tone").textContent = record.result.tone;

  fillList(document.getElementById("result-key-points"), record.result.key_points);

  const actionsList = document.getElementById("result-action-items");
  const noActions = document.getElementById("no-actions");
  fillList(actionsList, record.result.action_items);
  noActions.hidden = record.result.action_items.length > 0;

  resultsBox.hidden = false;
}

function fillList(listEl, items) {
  listEl.replaceChildren(
    ...items.map((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      return li;
    })
  );
}

function showStatus(message, kind) {
  statusBox.textContent = message;
  statusBox.className = `status ${kind}`;
  statusBox.hidden = false;
}

function hideStatus() {
  statusBox.hidden = true;
}

// ---------------------------------------------------------------------------
// History
// ---------------------------------------------------------------------------

async function refreshHistory(activeId) {
  try {
    const response = await fetch("/api/history");
    if (!response.ok) return;
    const items = await response.json();

    historyEmpty.hidden = items.length > 0;
    historyList.replaceChildren(
      ...items.map((item) => {
        const li = document.createElement("li");
        li.className = "history-item" + (item.id === activeId ? " active" : "");
        li.dataset.id = item.id;

        const name = document.createElement("div");
        name.className = "h-name";
        const nameText = document.createElement("span");
        nameText.textContent = item.filename;
        const date = document.createElement("span");
        date.className = "h-date";
        date.textContent = new Date(item.created_at).toLocaleDateString();
        name.append(nameText, date);

        const summary = document.createElement("div");
        summary.className = "h-summary";
        summary.textContent = item.summary;

        li.append(name, summary);
        li.addEventListener("click", () => loadRecord(item.id));
        return li;
      })
    );
  } catch {
    /* history is non-critical; ignore fetch failures */
  }
}

async function loadRecord(id) {
  try {
    const response = await fetch(`/api/history/${encodeURIComponent(id)}`);
    if (!response.ok) return;
    const record = await response.json();
    hideStatus();
    renderRecord(record);
    document
      .querySelectorAll(".history-item")
      .forEach((el) => el.classList.toggle("active", el.dataset.id === id));
  } catch {
    /* ignore */
  }
}

refreshHistory(null);
