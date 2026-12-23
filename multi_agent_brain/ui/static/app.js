/* Multi-Agent OS dashboard client.
   No framework and no CDN: the whole point of the server is that it runs offline
   against a local Ollama, so the UI must not need the network either. */

const $ = (id) => document.getElementById(id);

const el = {
  status: $("status"), statusText: $("status-text"),
  goal: $("goal"), run: $("run"),
  plan: $("plan"), runPlan: $("run-plan"), cancel: $("cancel"),
  notice: $("notice"),
  progress: $("progress"), phase: $("phase"), counts: $("counts"),
  timer: $("timer"), fill: $("fill"), goalEcho: $("goal-echo"),
  pipeline: $("pipeline"), tasks: $("tasks"),
  result: $("result"), final: $("final"), artifacts: $("artifacts"), copy: $("copy"),
  streamToggle: $("stream-toggle"), streamBody: $("stream-body"),
  log: $("log"), streamCount: $("stream-count"),
  roster: $("agent-roster"),
  drop: $("drop"), fileInput: $("file-input"), files: $("files"),
  dropRules: $("drop-rules"), browse: $("browse"),
};

const GLYPH = {
  pending:   "\u25cb",  // ○
  running:   "\u25d0",  // ◐
  succeeded: "\u2713",  // ✓
  failed:    "\u2715",  // ✕
  blocked:   "\u2014",  // —
  // ⊘, not ✕: nothing broke here. The work was never possible, and the
  // glyph should not invite the user to hit retry.
  unsupported: "\u2298",
};

let socket = null;
let phase = "idle";
let tickHandle = null;
let baseElapsed = 0;
let baseStamp = 0;
let logCount = 0;
let finalText = "";

/* Uploads held by the server for this run. Ids only -- the browser is never
   given a filesystem path, and never sends one. */
let uploads = [];
let uploadRules = null;
let countdownHandle = null;

/* ---- markdown -------------------------------------------------------- */

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/* Emphasis uses CommonMark's left-flanking rule rather than the naive `\*\*(.+?)\*\*`.
   The reasoning agent answers `d/dx of x**3 + 2*x is 3*x**2 + 2`; the naive pattern
   pairs the two `**` and renders `d/dx of x3 + 2x is 3x2 + 2`, deleting the exponents
   from an answer about exponents. Requiring the opening delimiter to follow a space
   or bracket leaves `x**3` alone, because `x` is not one.

   The content class is the flat `[^*\n]+` and not something cleverer like
   `\S(?:[^*]*\S)?`: the two quantifiers in that version can match the same
   characters, so on a long line with an opening `**` and no closing one the engine
   explores every split and the tab locks up. The first line of a real report --
   a 160-character heading -- was enough to hang it for over a minute. */
function inline(s) {
  return s
    .replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`)
    .replace(/(^|[\s(\[{])\*\*([^*\n]+)\*\*(?=[\s).,;:!?\]}]|$)/g,
             "$1<strong>$2</strong>")
    // Single-* italic, same flanking guard. `3*x**2` is untouched because the `*`
    // there follows a digit, which cannot open emphasis; the report's `*byline*`
    // opens at the start of the line, which can.
    .replace(/(^|[\s(\[{])\*([^*\n]+)\*(?=[\s).,;:!?\]}]|$)/g, "$1<em>$2</em>")
    .replace(/(^|[\s(\[{])_([^_\n]+)_(?=[\s).,;:!?\]}]|$)/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
             '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}

/* A small block renderer. The writing agent emits headings, bold, bullets, tables,
   rules and fenced code, so those are what this covers. Everything is escaped first,
   so agent output can never inject markup. */
function markdown(src) {
  // Line endings are normalised first. A document written on Windows arrives with
  // CRLF, and splitting on "\n" alone leaves a trailing "\r" on every line. In JS
  // `.` does not match `\r`, so an inner pattern anchored with `(.*)$` -- the one the
  // list branch uses -- silently stops matching, the index stops advancing, and the
  // outer loop appends `<ul>` until the array overflows.
  const lines = escapeHtml(src).replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;

  const isTableRule = (s) => /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(s) && s.includes("-");
  const cells = (s) => s.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map(c => c.trim());

  while (i < lines.length) {
    const line = lines[i];

    if (/^\s*```/.test(line)) {                       // fenced code
      const buf = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push(`<pre><code>${buf.join("\n")}</code></pre>`);
      continue;
    }

    if (/^\s*$/.test(line)) { i++; continue; }

    if (/^\s*(---+|___+|\*\*\*+)\s*$/.test(line)) { out.push("<hr>"); i++; continue; }

    const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = Math.min(heading[1].length, 3);
      out.push(`<h${level}>${inline(heading[2].trim())}</h${level}>`);
      i++;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableRule(lines[i + 1])) {
      const head = cells(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && !/^\s*$/.test(lines[i])) {
        rows.push(cells(lines[i++]));
      }
      out.push(
        "<table><thead><tr>" +
        head.map(h => `<th>${inline(h)}</th>`).join("") +
        "</tr></thead><tbody>" +
        rows.map(r => "<tr>" + r.map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") +
        "</tbody></table>");
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        buf.push(lines[i++].replace(/^\s*>\s?/, ""));
      }
      out.push(`<blockquote>${inline(buf.join(" "))}</blockquote>`);
      continue;
    }

    const bullet = line.match(/^(\s*)([-*+]|\d+\.)\s+/);
    if (bullet) {
      const ordered = /\d/.test(bullet[2]);
      out.push(ordered ? "<ol>" : "<ul>");
      let depth = bullet[1].length;
      let consumed = 0;
      while (i < lines.length) {
        const m = lines[i].match(/^(\s*)([-*+]|\d+\.)\s+(.*)$/);
        if (!m) {
          // The outer test said this is a list item and the inner one disagrees:
          // belt and braces against another such mismatch, take the line anyway
          // rather than leave the index where it was.
          if (consumed === 0) { out.push(`<li>${inline(lines[i].trim())}</li>`); i++; }
          break;
        }
        consumed++;
        if (m[1].length > depth + 1) {
          // Nested item: fold it into the parent rather than building a real tree.
          out.push(`<ul><li>${inline(m[3])}</li></ul>`);
        } else {
          out.push(`<li>${inline(m[3])}</li>`);
          depth = m[1].length;
        }
        i++;
      }
      out.push(ordered ? "</ol>" : "</ul>");
      continue;
    }

    const buf = [];
    while (i < lines.length && !/^\s*$/.test(lines[i]) &&
           !/^\s*(#{1,6}\s|```|>|(-{3,}|_{3,}))/.test(lines[i]) &&
           !/^(\s*)([-*+]|\d+\.)\s+/.test(lines[i])) {
      buf.push(lines[i++]);
    }
    // Guaranteed progress. A line that every branch above declines and that this
    // guard also excludes -- `--- trailing text` is one, since the rule branch wants
    // the dashes alone on the line -- would otherwise leave `i` untouched and spin
    // forever. Taking it as a paragraph is both a safe reading and an exit.
    if (!buf.length) buf.push(lines[i++]);
    out.push(`<p>${inline(buf.join(" "))}</p>`);
  }
  return out.join("\n");
}

/* ---- rendering ------------------------------------------------------- */

function setStatus(state, text) {
  el.status.dataset.state = state;
  el.statusText.textContent = text;
}

function taskRow(task) {
  const row = document.createElement("li");
  row.className = "task";
  row.id = "task-" + task.task_id;
  paintRow(row, task);
  return row;
}

function paintRow(row, task) {
  row.dataset.state = task.state;
  const agent = task.agent_id || task.agent_type || "unassigned";
  const took = task.elapsed != null ? task.elapsed.toFixed(1) + "s"
             : task.state === "running" ? "running" : "";
  const retry = task.attempt > 1 ? `<span class="badge">retry ${task.attempt}</span>` : "";
  const always = task.always_run ? `<span class="badge">always</span>` : "";
  const detail = task.detail
    ? `<span class="detail">${escapeHtml(task.detail)}</span>` : "";

  row.innerHTML =
    `<span class="glyph">${GLYPH[task.state] || GLYPH.pending}</span>` +
    `<span class="tid">${escapeHtml(task.task_id)}</span>` +
    `<span class="body"><span class="agent">${escapeHtml(agent)}${retry}${always}</span>` +
    `<span class="desc" title="${escapeHtml(task.description)}">${escapeHtml(task.description)}</span>` +
    `${detail}</span>` +
    `<span class="took">${took}</span>`;
}

function upsertTask(task) {
  const existing = $("task-" + task.task_id);
  if (existing) paintRow(existing, task);
  else el.tasks.appendChild(taskRow(task));
  refreshCounts();
}

function refreshCounts() {
  const rows = [...el.tasks.children];
  if (!rows.length) return;
  const by = (s) => rows.filter(r => r.dataset.state === s).length;
  const done = by("succeeded");
  const failed = by("failed");
  const blocked = by("blocked");
  const total = rows.length;

  const bits = [`${done}/${total} done`];
  if (failed)  bits.push(`${failed} failed`);
  if (blocked) bits.push(`${blocked} blocked`);
  el.counts.textContent = bits.join("  \u00b7  ");
  el.fill.style.width = (((done + failed + blocked) / total) * 100).toFixed(1) + "%";
}

function appendLog(entry) {
  const line = document.createElement("div");
  line.className = "line";
  line.dataset.kind = entry.event;
  line.innerHTML =
    `<span class="t">${escapeHtml(entry.ts)}</span>` +
    `<span class="e">${escapeHtml(entry.event)}</span>` +
    `<span class="k">${escapeHtml(entry.task_id || "")}</span>` +
    `<span class="d">${escapeHtml(entry.details || "")}</span>`;
  const atBottom = el.log.scrollHeight - el.log.scrollTop - el.log.clientHeight < 40;
  el.log.appendChild(line);
  if (atBottom) el.log.scrollTop = el.log.scrollHeight;
  logCount += 1;
  el.streamCount.textContent = logCount;
}

function startTimer(from) {
  baseElapsed = from || 0;
  baseStamp = performance.now();
  stopTimer();
  tickHandle = setInterval(() => {
    const secs = baseElapsed + (performance.now() - baseStamp) / 1000;
    el.timer.textContent = secs.toFixed(1) + "s";
  }, 100);
}

function stopTimer(final) {
  if (tickHandle) { clearInterval(tickHandle); tickHandle = null; }
  if (final != null) el.timer.textContent = final.toFixed(1) + "s";
}

function setRunning(active) {
  el.run.disabled = active;
  el.runPlan.disabled = active;
  el.plan.disabled = active;
  el.cancel.hidden = !active;
  el.run.textContent = active ? "Running" : "Run";
}

function showNotice(message) {
  el.notice.textContent = message;
  el.notice.hidden = !message;
  if (message) setTimeout(() => { el.notice.hidden = true; }, 5000);
}

function renderResult(text, summary) {
  finalText = text || "";
  el.result.hidden = !text;
  if (text) el.final.innerHTML = markdown(text);

  renderArtifacts((summary && summary.artifacts) || []);
}

/* The files a run produced. The server decides which of them may be sent --
   an agent's artifact list also names the files it read, which can be
   anywhere on the disk -- so a row is a link only when `downloadable` says
   so. The rest are still listed: knowing what the run read is worth having.

   Older servers sent plain path strings. A string is read as a path with
   nothing known about it, so a dashboard pointed at one still shows the run's
   files instead of rendering "[object Object]". */
function artifactRow(item) {
  const info = typeof item === "string" ? { path: item, name: item } : (item || {});
  const path = info.path || "";
  const name = info.name || path;
  const row = document.createElement("li");
  row.className = "artifact";

  const label = document.createElement("span");
  label.className = "artifact-name";
  label.textContent = name;
  label.title = path;
  row.appendChild(label);

  const meta = [info.kind, info.size != null ? humanSize(info.size) : null]
    .filter(Boolean).join(" · ");
  if (meta) {
    const small = document.createElement("small");
    small.className = "artifact-meta";
    small.textContent = meta;
    row.appendChild(small);
  }

  if (info.downloadable) {
    const query = "/api/artifact?path=" + encodeURIComponent(path);
    if (info.viewable) {
      const view = document.createElement("a");
      view.className = "ghost tiny";
      view.href = query + "&view=1";
      view.target = "_blank";
      view.rel = "noopener";
      view.textContent = "View";
      row.appendChild(view);
    }
    const save = document.createElement("a");
    save.className = "ghost tiny";
    save.href = query;
    // The server sets the filename; this makes the browser save rather than
    // navigate even for a type it would happily render.
    save.setAttribute("download", name);
    save.textContent = "Download";
    row.appendChild(save);
  } else {
    const note = document.createElement("small");
    note.className = "artifact-meta dim";
    note.textContent = "read, not produced here";
    row.appendChild(note);
  }
  return row;
}

function group(title, items, documents) {
  const heading = document.createElement("span");
  heading.className = "artifact-heading";
  heading.textContent = title;
  const list = document.createElement("ul");
  list.className = "artifact-list" + (documents ? " documents" : "");
  items.forEach(item => list.appendChild(artifactRow(item)));
  el.artifacts.appendChild(heading);
  el.artifacts.appendChild(list);
}

/* The file the person asked for is listed apart from the ones the run left
   behind. A request that said "generate a PDF report" and answered with ten
   rows of report.md and result.json has buried its own answer; the working
   files are still listed, because knowing what a run wrote is worth having,
   but they are not what the person came for. */
function renderArtifacts(artifacts) {
  el.artifacts.hidden = artifacts.length === 0;
  el.artifacts.innerHTML = "";
  if (!artifacts.length) return;

  const documents = artifacts.filter(a => a && a.role === "document");
  const rest = artifacts.filter(a => !a || a.role !== "document");

  if (documents.length) {
    group(documents.length === 1 ? "your file" : "your files", documents, true);
  }
  if (rest.length) {
    const label = documents.length
      ? (rest.length === 1 ? "1 working file" : rest.length + " working files")
      : (rest.length === 1 ? "1 file" : rest.length + " files");
    group(label, rest, false);
  }
}

/* ---- message handling ------------------------------------------------- */

function applySnapshot(s) {
  phase = s.phase;
  el.tasks.innerHTML = "";
  el.log.innerHTML = "";
  logCount = 0;
  el.streamCount.textContent = "0";

  (s.tasks || []).forEach(t => el.tasks.appendChild(taskRow(t)));
  (s.log || []).forEach(appendLog);

  el.pipeline.hidden = !(s.tasks && s.tasks.length);
  el.progress.hidden = s.phase === "idle";
  el.goalEcho.textContent = s.goal || "";
  el.phase.textContent = s.phase;

  renderResult(s.final_output, s.summary);
  refreshCounts();

  const live = s.phase === "planning" || s.phase === "executing";
  setRunning(live);
  setStatus(live ? "working" : s.phase === "error" ? "error" : "live",
            live ? s.phase : "ready");
  if (live) startTimer(s.elapsed); else stopTimer(s.elapsed || 0);
  if (s.error) showNotice(s.error);
}

function handle(message) {
  switch (message.type) {
    case "snapshot":
      applySnapshot(message);
      break;

    case "phase":
      phase = message.phase;
      el.phase.textContent = message.detail || message.phase;
      el.progress.hidden = false;
      if (message.phase === "planning" || message.phase === "executing") {
        setRunning(true);
        setStatus("working", message.phase);
      }
      break;

    case "task":
      el.pipeline.hidden = false;
      upsertTask(message.task);
      break;

    case "log":
      appendLog(message.entry);
      break;

    case "finished": {
      const s = message.summary || {};
      stopTimer(message.elapsed);
      el.phase.textContent = s.status || "done";
      renderResult(message.final_output, s);
      setRunning(false);
      setStatus("live", "ready");
      refreshCounts();
      break;
    }

    case "error":
      stopTimer(message.elapsed);
      el.phase.textContent = "error";
      setRunning(false);
      setStatus("error", "error");
      showNotice(message.message);
      break;

    case "rejected":
      showNotice(message.message);
      break;
  }
}

/* ---- socket ----------------------------------------------------------- */

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${proto}://${location.host}/ws`);

  socket.onopen = () => setStatus("live", "ready");
  socket.onmessage = (e) => {
    try { handle(JSON.parse(e.data)); } catch (err) { console.error(err); }
  };
  socket.onclose = () => {
    setStatus("idle", "reconnecting");
    setRunning(false);
    setTimeout(connect, 1200);
  };
  socket.onerror = () => socket.close();
}

function send(payload) {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    showNotice("Not connected to the server.");
    return;
  }
  socket.send(JSON.stringify(payload));
}

/* ---- uploads ----------------------------------------------------------

   The whole system is local, but "local" is not the same as "reachable": the
   browser knows a file as bytes, not as a path on the machine running the
   server, and a path typed into the box is only right by coincidence. So the
   dashboard sends the bytes, the server keeps them for a day, and the run refers
   to each file by the id the server gave back. */

function humanSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

/* "23h left", "41m left", "expiring". Deliberately not a timestamp: the promise
   made to the person is a duration, so the duration is what is shown. */
function humanTTL(seconds) {
  if (seconds <= 0) return "expiring";
  if (seconds < 3600) return Math.max(1, Math.round(seconds / 60)) + "m left";
  return Math.round(seconds / 3600) + "h left";
}

function renderUploads() {
  el.files.hidden = uploads.length === 0;
  el.files.innerHTML = "";
  for (const file of uploads) {
    const row = document.createElement("li");
    row.className = "file";

    const name = document.createElement("span");
    name.className = "file-name";
    name.textContent = file.filename;
    name.title = file.original_name || file.filename;

    const meta = document.createElement("span");
    meta.className = "file-meta";
    meta.textContent = humanSize(file.size) + " \u00b7 " + humanTTL(file.seconds_left);
    if (file.seconds_left <= 3600) meta.classList.add("expiring");

    const remove = document.createElement("button");
    remove.className = "file-remove";
    remove.type = "button";
    remove.title = "Delete this file from the server now";
    remove.setAttribute("aria-label", "Delete " + file.filename);
    remove.textContent = "\u00d7";
    remove.addEventListener("click", () => removeUpload(file.upload_id));

    row.append(name, meta, remove);
    el.files.append(row);
  }
  startCountdown();
}

/* One timer for the whole list, not one per row, and it stops when the list is
   empty so an idle tab is not waking up every half minute forever. */
function startCountdown() {
  if (countdownHandle) { clearInterval(countdownHandle); countdownHandle = null; }
  if (!uploads.length) return;
  countdownHandle = setInterval(() => {
    let changed = false;
    for (const file of uploads) {
      if (file.seconds_left > 0) { file.seconds_left -= 30; changed = true; }
    }
    // A file past its deadline is dropped from the list here, but the server is
    // what actually deletes it; this only stops the UI offering it.
    const live = uploads.filter((f) => f.seconds_left > 0);
    if (live.length !== uploads.length) { uploads = live; renderUploads(); return; }
    if (changed) renderUploads();
  }, 30000);
}

function describeRules() {
  if (!uploadRules) return;
  const { max_mb, ttl_hours, max_files } = uploadRules;
  el.dropRules.textContent =
    `several at once, up to ${max_mb} MB each (${max_files} held) \u00b7 ` +
    `deleted automatically after ${ttl_hours}h`;
  el.drop.title = "Accepted: " + (uploadRules.extensions || []).join(" ");
}

/* Uploading is off: say why on the panel itself rather than letting someone drop
   a file onto a target that cannot take it. */
function disableUploads(reason) {
  el.drop.classList.add("unavailable");
  el.dropRules.textContent = reason;
  el.browse.disabled = true;
}

/* A response that is not JSON is not a protocol error to shrug at -- it is the
   one failure this feature actually has in practice. A dashboard left running
   across an update keeps serving the new page (StaticFiles reads the files per
   request) from a process whose routes are frozen at import, so the new page
   calls an endpoint the old process has never heard of and gets Starlette's
   plain-text "Not Found". The raw parser error for that was
   `Unexpected token 'N', "Not Found" is not valid JSON`, which tells the person
   nothing they can act on. */
async function readJson(response, what) {
  const body = await response.text();
  try {
    return JSON.parse(body);
  } catch (err) {
    if (response.status === 404) {
      throw new Error(
        `this server has no upload endpoint (HTTP 404). If the dashboard was ` +
        `left running while the code changed, restart it: the page updates on ` +
        `its own but the server's routes do not.`);
    }
    throw new Error(
      `${what} failed with HTTP ${response.status} and the reply was not JSON: ` +
      `${body.slice(0, 120)}`);
  }
}

async function refreshUploads() {
  let response;
  try {
    response = await fetch("/api/uploads");
  } catch (err) {
    disableUploads("uploads unavailable: cannot reach the server");
    return;
  }
  try {
    const data = await readJson(response, "Listing uploads");
    uploads = data.uploads || [];
    uploadRules = data;
    el.browse.disabled = false;
    el.drop.classList.remove("unavailable");
    describeRules();
    renderUploads();
  } catch (err) {
    // Said once, on the panel, instead of once per attempted upload.
    disableUploads("uploads unavailable \u2014 " + err.message);
  }
}

async function sendFiles(fileList) {
  const chosen = Array.from(fileList || []);
  if (!chosen.length) return;

  const body = new FormData();
  for (const file of chosen) body.append("files", file, file.name);

  el.drop.classList.add("busy");
  try {
    const response = await fetch("/api/uploads", { method: "POST", body });
    const data = await readJson(response, "Upload");
    if (data.uploads) {
      uploads = data.uploads;
      uploadRules = data;
      describeRules();
      renderUploads();
    }
    // Every rejection is reported with its reason. A file silently missing from
    // the list is the one thing that must not happen: the person would run the
    // task believing the server has it.
    const rejected = data.rejected || [];
    if (rejected.length) {
      showNotice(rejected.map((r) => `${r.filename}: ${r.reason}`).join("  "));
    } else if (data.error) {
      showNotice(data.error);
    }
  } catch (err) {
    showNotice("Upload failed: " + err.message);
  } finally {
    el.drop.classList.remove("busy");
    el.fileInput.value = "";
  }
}

async function removeUpload(uploadId) {
  try {
    const response = await fetch("/api/uploads/" + encodeURIComponent(uploadId),
                                 { method: "DELETE" });
    const data = await readJson(response, "Delete");
    uploads = data.uploads || uploads.filter((f) => f.upload_id !== uploadId);
    renderUploads();
  } catch (err) {
    showNotice("Could not delete the file: " + err.message);
  }
}

el.browse.addEventListener("click", () => el.fileInput.click());
el.fileInput.addEventListener("change", (e) => sendFiles(e.target.files));

for (const type of ["dragenter", "dragover"]) {
  el.drop.addEventListener(type, (e) => {
    e.preventDefault();
    el.drop.classList.add("over");
  });
}
for (const type of ["dragleave", "drop"]) {
  el.drop.addEventListener(type, (e) => {
    e.preventDefault();
    el.drop.classList.remove("over");
  });
}
el.drop.addEventListener("drop", (e) => {
  if (e.dataTransfer && e.dataTransfer.files) sendFiles(e.dataTransfer.files);
});

/* A file dropped anywhere else on the page would otherwise be opened by the
   browser, replacing the dashboard mid-run. */
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, (e) => {
    if (!el.drop.contains(e.target)) e.preventDefault();
  });
}

/* ---- wiring ----------------------------------------------------------- */

el.run.addEventListener("click", () => {
  const goal = el.goal.value.trim();
  if (!goal) { showNotice("Type an instruction first."); return; }
  send({ action: "run_goal", goal,
         upload_ids: uploads.map((f) => f.upload_id) });
});

el.runPlan.addEventListener("click", () => {
  const path = el.plan.value;
  if (!path) { showNotice("Pick a plan first."); return; }
  send({ action: "run_plan", path });
});

el.cancel.addEventListener("click", () => send({ action: "cancel" }));

el.goal.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); el.run.click(); }
});

el.goal.addEventListener("input", () => {
  el.goal.style.height = "auto";
  el.goal.style.height = Math.min(el.goal.scrollHeight, 180) + "px";
});

el.streamToggle.addEventListener("click", () => {
  const open = el.streamToggle.getAttribute("aria-expanded") === "true";
  el.streamToggle.setAttribute("aria-expanded", String(!open));
  el.streamBody.hidden = open;
  if (!open) el.log.scrollTop = el.log.scrollHeight;
});

el.copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(finalText);
    el.copy.textContent = "Copied";
    setTimeout(() => { el.copy.textContent = "Copy"; }, 1400);
  } catch { showNotice("Clipboard blocked by the browser."); }
});

/* ---- bootstrap -------------------------------------------------------- */

fetch("/api/plans").then(r => r.json()).then(({ plans }) => {
  el.plan.innerHTML = '<option value="">select a plan\u2026</option>';
  plans.forEach(p => {
    const option = document.createElement("option");
    option.value = p.path;
    option.textContent = `${p.plan_id}  (${p.task_count} tasks)`;
    option.title = p.goal;
    el.plan.appendChild(option);
  });
  if (!plans.length) el.plan.innerHTML = '<option value="">no plans found</option>';
}).catch(() => { el.plan.innerHTML = '<option value="">unavailable</option>'; });

fetch("/api/agents").then(r => r.json()).then(({ agents }) => {
  el.roster.textContent = agents.length
    ? `${agents.length} agents registered \u00b7 ` + agents.map(a => (a.name || a.agent_id).replace(/\s*Agent$/i, "").replace(/_agent$/, "")).join("  \u00b7  ")
    : "";
}).catch(() => {});

// What the server is already holding, so a reload mid-day shows the files still
// attached rather than an empty panel and a person uploading them twice.
refreshUploads();

connect();
