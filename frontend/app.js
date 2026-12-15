// The page talks to the backend at /api/... (same site: served by FastAPI now, by nginx later).
// Everything coming from the server is inserted with textContent, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const form = $("form");
const input = $("repo");
const submit = $("submit");
const statusBox = $("status");
const result = $("result");

let current = null;   // last successful answer (for copy/download/feedback)
let timer = null;

function showStatus(text, isError = false) {
  statusBox.hidden = false;
  statusBox.className = "status" + (isError ? " error" : "");
  statusBox.textContent = text;
}

function startWaiting() {
  const started = Date.now();
  const tick = () => showStatus(`Generating… ${Math.round((Date.now() - started) / 1000)} s ` +
    "(downloading the repository, detecting its setup, asking the model, checking the file)");
  tick();
  timer = setInterval(tick, 1000);
}

function stopWaiting() {
  clearInterval(timer);
  timer = null;
}

function row(table, label, value) {
  const tr = table.insertRow();
  tr.insertCell().textContent = label;
  const code = document.createElement("code");
  code.textContent = value === null || value === undefined || value === "" ? "—" : String(value);
  tr.insertCell().appendChild(code);
}

function badge(text, kind) {
  const span = document.createElement("span");
  span.className = "badge " + (kind || "");
  span.textContent = text;
  $("badges").appendChild(span);
}

function render(data) {
  current = data;
  $("badges").replaceChildren();
  if (data.lint_ok === true) badge("✓ valid workflow (actionlint)", "ok");
  else if (data.lint_ok === false) badge("✗ actionlint found problems", "bad");
  else badge("actionlint not available", "warn");
  badge(data.retries === 0 ? "first answer accepted" : `${data.retries} correction round(s)`,
        data.retries === 0 ? "ok" : "warn");
  if (data.template_fallback) badge("commands filled in from the detector", "warn");
  if (data.cached) badge("from cache", "");
  badge(`${data.seconds.total} s`, "");

  $("wf-path").textContent = data.workflow_path;
  $("workflow").textContent = data.workflow;

  const det = $("detected");
  det.replaceChildren();
  const d = data.detected;
  row(det, "Language", d.language);
  row(det, "Python version", d.version);
  row(det, "Package manager", d.package_manager);
  row(det, "Install command", d.install_command);
  row(det, "Test command", d.test_command);
  row(det, "Has a Dockerfile", d.has_dockerfile ? "yes" : "no");

  const det2 = $("details");
  det2.replaceChildren();
  row(det2, "Repository", data.repo);
  row(det2, "Commit", data.commit.slice(0, 12));
  row(det2, "Prompt version", data.version.prompt_version);
  row(det2, "Model", data.version.model);
  row(det2, "Request id", data.request_id);

  const errs = $("lint-errors");
  errs.replaceChildren();
  for (const e of data.lint_errors) {
    const li = document.createElement("li");
    li.textContent = e;
    errs.appendChild(li);
  }
  errs.hidden = data.lint_ok !== false || data.lint_errors.length === 0;

  $("feedback-msg").textContent = "";
  document.querySelectorAll("[data-rating]").forEach((b) => { b.disabled = false; b.classList.remove("chosen"); });
  result.hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submit.disabled = true;
  result.hidden = true;
  startWaiting();
  try {
    const resp = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo_url: input.value.trim() }),
    });
    const data = await resp.json().catch(() => ({}));
    stopWaiting();
    if (!resp.ok) {
      const message = data.message || (Array.isArray(data.detail) ? data.detail[0].msg : null) ||
        `the server answered ${resp.status}`;
      showStatus(`Could not generate: ${message}`, true);
      return;
    }
    statusBox.hidden = true;
    render(data);
  } catch (err) {
    stopWaiting();
    showStatus("Could not reach the server. Is the backend running?", true);
  } finally {
    submit.disabled = false;
  }
});

$("copy").addEventListener("click", async () => {
  if (!current) return;
  try {
    await navigator.clipboard.writeText(current.workflow);
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Copy failed";
  }
  setTimeout(() => { $("copy").textContent = "Copy"; }, 1500);
});

$("download").addEventListener("click", () => {
  if (!current) return;
  const blob = new Blob([current.workflow], { type: "text/yaml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "ci.yml";
  a.click();
  URL.revokeObjectURL(a.href);
});

document.querySelectorAll("[data-rating]").forEach((button) => {
  button.addEventListener("click", async () => {
    if (!current) return;
    document.querySelectorAll("[data-rating]").forEach((b) => { b.disabled = true; });
    try {
      const resp = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: current.request_id, rating: button.dataset.rating }),
      });
      if (!resp.ok) throw new Error(String(resp.status));
      button.classList.add("chosen");
      $("feedback-msg").textContent = "Thanks, recorded.";
    } catch {
      $("feedback-msg").textContent = "Could not send feedback.";
      document.querySelectorAll("[data-rating]").forEach((b) => { b.disabled = false; });
    }
  });
});

// Footer: which generator answers, and whether it is the version the gate accepted.
fetch("/api/version")
  .then((r) => r.json())
  .then((v) => {
    const s = v.served;
    let text = `Generator: prompt ${s.prompt_version}, model ${s.model}`;
    if (v.accepted) {
      text += v.matches_accepted
        ? ` — the version accepted by the quality gate (run pass rate ${Math.round(v.accepted.run_pass_rate * 100)}% on the dev repos)`
        : " — not the version accepted by the quality gate";
    }
    $("version").textContent = text;
  })
  .catch(() => {});
