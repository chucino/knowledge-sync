const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="local-token"]').content;
let asking = false;
let running = false;
const welcome = $("welcome").cloneNode(true);

async function request(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Local-Token": token},
    body: JSON.stringify(body)
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function showView(view) {
  $("chat-view").hidden = view !== "chat";
  $("pipeline-view").hidden = view !== "pipeline";
  $("crumb").textContent = view === "chat" ? "OptiBot chat" : "Sync pipeline";
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === view);
  });
}
document.querySelectorAll(".nav-item").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

function inlineText(parent, text) {
  const cleaned = text.replace(/\[([^\]]+)\]\(https?:\/\/[^)]+\)/g, "$1");
  cleaned.split(/(\*\*[^*]+\*\*)/g).forEach((part) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      parent.append(strong);
    } else parent.append(document.createTextNode(part));
  });
}

function renderAnswer(parent, text) {
  let list = null;
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*([-*]|\d+\.)\s+(.+)$/);
    if (bullet) {
      const type = /\d/.test(bullet[1]) ? "OL" : "UL";
      if (!list || list.tagName !== type) {
        list = document.createElement(type.toLowerCase());
        parent.append(list);
      }
      const item = document.createElement("li");
      inlineText(item, bullet[2]);
      list.append(item);
    } else if (line.trim()) {
      list = null;
      const p = document.createElement("p");
      inlineText(p, line.trim());
      parent.append(p);
    } else list = null;
  }
}

function addMessage(role, text, citations = []) {
  $("welcome")?.remove();
  const box = document.createElement("div");
  box.className = "message " + role;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = role === "user" ? "You" : role === "error" ? "Request error" : "OptiBot";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (role === "bot") renderAnswer(bubble, text);
  else bubble.textContent = text;
  box.append(who, bubble);
  if (citations.length) {
    const sources = document.createElement("div");
    sources.className = "sources";
    citations.filter((url) => url.startsWith("https://support.optisigns.com/")).forEach((url, i) => {
      const link = document.createElement("a");
      link.className = "source";
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Source " + (i + 1) + " · " + url;
      sources.append(link);
    });
    box.append(sources);
  }
  $("messages").append(box);
  $("messages").scrollTop = $("messages").scrollHeight;
  return box;
}

async function ask(question) {
  question = question.trim();
  if (!question || asking) return;
  asking = true;
  $("send").disabled = true;
  $("clear-chat").disabled = true;
  $("question").value = "";
  addMessage("user", question);
  const pending = addMessage("bot", "Searching the knowledge base…");
  try {
    const result = await request("/api/ask", {question});
    pending.remove();
    addMessage("bot", result.answer, result.citations);
  } catch (error) {
    pending.remove();
    addMessage("error", error.message);
  } finally {
    asking = false;
    $("send").disabled = false;
    $("clear-chat").disabled = false;
    $("question").focus();
  }
}

$("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask($("question").value);
});
$("messages").addEventListener("click", (event) => {
  const button = event.target.closest("[data-question]");
  if (button) ask(button.dataset.question);
});
$("clear-chat").addEventListener("click", () => {
  $("messages").replaceChildren(welcome.cloneNode(true));
});

async function refreshStatus() {
  try {
    const result = await request("/api/status");
    $("config-status").textContent = result.configured ? "Configured" : "Setup required";
    const job = result.job;
    running = job.state === "running";
    $("job-state").textContent = ({idle:"Idle", running:"Running", complete:"Complete", failed:"Failed"})[job.state] || job.state;
    $("job-log").textContent = job.output || (running ? "Starting synchronization…" : "No job has run in this session.");
    if (running || job.state === "complete" || job.state === "failed") {
      $("job-log").scrollTop = $("job-log").scrollHeight;
    }
    $("dry-run").disabled = running;
    $("live-run").disabled = running;
  } catch (_) {
    $("config-status").textContent = "Server unavailable";
  }
}
async function startJob(dryRun) {
  if (running) return;
  $("dry-run").disabled = true;
  $("live-run").disabled = true;
  try {
    await request("/api/sync", {dry_run: dryRun});
    await refreshStatus();
  } catch (error) {
    $("job-log").textContent = error.message;
    $("dry-run").disabled = false;
    $("live-run").disabled = false;
  }
}
$("dry-run").addEventListener("click", () => startJob(true));
$("live-run").addEventListener("click", () => $("confirm-dialog").showModal());
$("cancel-live").addEventListener("click", () => $("confirm-dialog").close());
$("confirm-live").addEventListener("click", () => {
  $("confirm-dialog").close();
  startJob(false);
});
refreshStatus();
setInterval(refreshStatus, 1500);
