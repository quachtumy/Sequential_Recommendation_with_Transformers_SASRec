// Project: CineNext AI — Team 39
// Responsible Student: Both students | Purpose: Bind original Stitch layouts to real session data
let data, busy = false, initialized = false;
const labels = {sasrec: "SASRec", gru4rec: "GRU4Rec", popularity: "Popularity"};
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
const fmt = value => Number(value).toFixed(4);
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const button = (text, action, value, disabled = false) => `<button type="button" class="cn-button" data-action="${action}" data-value="${esc(value)}" ${disabled ? "disabled" : ""}>${esc(text)}</button>`;
function send(action, value = null) {
  if (busy) return;
  busy = true;
  document.body.classList.add("cn-busy");
  $("#live-status").textContent = action === "generate" ? "Running model inference…" : "Updating…";
  parent.postMessage({type:"cinenext:event", value:{id:crypto.randomUUID(), action, value}}, "*");
}
function initialize() {
  const status = document.createElement("div");
  status.id = "live-status"; status.setAttribute("role", "status"); status.setAttribute("aria-live", "polite");
  $("main").prepend(status);
  const indicator = $("aside [title='Inference Ready']");
  if (indicator) indicator.title = "Local checkpoints loaded";
  document.addEventListener("click", event => {
    const target = event.target.closest("[data-action]");
    if (!target || target.disabled) return;
    const action = target.dataset.action;
    const raw = target.dataset.value;
    send(action, ["up", "down", "remove"].includes(action) ? Number(raw) : raw);
  });
  initializeRecommendations();
  initialized = true;
}
function initializeRecommendations() {
  all("[data-preset]").forEach(b => b.onclick = () => send("preset", b.dataset.preset));
  all("[data-model]").forEach(b => b.onclick = () => send("model", b.dataset.model.toLowerCase()));
  $("#mode-custom").onclick = () => send("mode", "custom");
  $("#mode-user").onclick = () => send("mode", "user");
  $("#generate-btn").onclick = () => send("generate");
  $("#add-movie-btn").onclick = () => send("add", Number($("#movie-selector").value));
  const search = document.createElement("input");
  search.id = "catalog-search"; search.type="search"; search.placeholder="Search by movie title or genre…";
  search.setAttribute("aria-label", "Search movie catalog"); search.oninput = populateCatalog;
  $("#movie-selector").closest(".flex.gap-2").before(search);
  const users = document.createElement("div"); users.id="existing-user";
  users.innerHTML = '<label for="user-selector">MovieLens user (training history only)</label><select id="user-selector"></select><button type="button" class="cn-button" id="load-user">Load user history</button>';
  $("#mode-user").parentElement.after(users);
  $("#user-selector").innerHTML = data.users.map(id=>`<option value="${esc(id)}">User ${esc(id)}</option>`).join("");
  $("#load-user").onclick = () => send("load_user", $("#user-selector").value);
  $("#watch-history-list").insertAdjacentHTML("beforebegin", button("Clear history", "preset", "empty"));
  $("#recommendations-list").parentElement.insertAdjacentHTML("beforeend", '<p class="cn-result-note">Scores are raw model outputs, not probabilities. Score scales differ between models.</p>');
  populateCatalog();
}
function populateCatalog() {
  const query = $("#catalog-search").value.trim().toLowerCase();
  const movies = data.catalog.filter(m => `${m.title} ${m.genres}`.toLowerCase().includes(query));
  const select = $("#movie-selector"), selected = select.value;
  select.innerHTML = movies.length ? movies.map(m=>`<option value="${m.item_id}">${esc(m.title)} · ${esc(m.genres)}</option>`).join("") : '<option value="">No matching movies</option>';
  if (movies.some(m=>String(m.item_id)===selected)) select.value=selected;
  $("#add-movie-btn").disabled = !movies.length;
}
function recommendations() {
  const state = data.state, lookup = new Map(data.catalog.map(m=>[m.item_id,m]));
  $("header .font-label span:last-child").textContent = `PyTorch CPU · Sequence window: ${data.max_seq_lens.sasrec}`;
  $("#existing-user").hidden = state.input_mode !== "user";
  ["custom", "user"].forEach(mode=>$("#mode-"+mode).setAttribute("aria-selected", String(mode===state.input_mode)));
  all("[data-model]").forEach(b => {
    const active = b.dataset.model.toLowerCase() === state.model;
    b.classList.toggle("cn-selected",active); b.setAttribute("aria-selected",String(active));
  });
  $("#history-count-badge").textContent = `${state.history.length} items`;
  $("#watch-history-list").innerHTML = state.history.length ? state.history.map((id,i)=>`<div class="cn-history-row"><span class="cn-index">${i+1}</span><span class="cn-movie-title">${esc(lookup.get(id)?.title ?? id)}</span><div class="cn-history-actions">${button("↑", "up", i, i===0)}${button("↓", "down", i, i===state.history.length-1)}${button("×", "remove", i)}</div></div>`).join("") : '<p class="cn-empty">Your history is empty. Generate recommendations to use the Popularity fallback.</p>';
  all('[data-action="up"]').forEach(b=>b.setAttribute("aria-label",`Move movie ${Number(b.dataset.value)+1} earlier`));
  all('[data-action="down"]').forEach(b=>b.setAttribute("aria-label",`Move movie ${Number(b.dataset.value)+1} later`));
  all('[data-action="remove"]').forEach(b=>b.setAttribute("aria-label",`Remove movie ${Number(b.dataset.value)+1}`));
  const entries = Object.entries(state.results);
  $("#active-model-label").textContent = state.dirty ? "Generate to refresh predictions" : `Model: ${state.model === "comparison" ? "Three-model comparison" : labels[state.model]}`;
  $("#latency-badge").textContent = entries.length && !state.dirty ? `CPU: ${entries.reduce((s,[,r])=>s+r.latency_ms,0).toFixed(2)} ms${entries.length>1?" total":""}` : "Ready for inference";
  const container = $("#recommendations-list");
  container.classList.toggle("cn-comparison",entries.length===3 && !state.dirty);
  if(state.dirty) {
    container.innerHTML = '<p class="cn-empty">Choose your history and model, then select Generate Recommendations.</p>';
    return;
  }
  container.innerHTML = entries.map(([name,res])=>`<section class="cn-result"><h3>${labels[name]}</h3>${res.fallback_used ? `<p class="cn-warning">${esc(res.fallback_reason)} Model used: ${labels[res.model_used]}.</p>` : ""}<p class="cn-result-note">${res.latency_ms.toFixed(2)} ms · Window ${res.truncated_to} / ${res.valid_history_count}</p>${res.recommendations.length ? res.recommendations.map(rec=>`<article class="cn-rec-card" data-item-id="${rec.item_id}"><div class="cn-rec-heading"><span class="cn-rank">#${rec.rank}</span><strong>${esc(rec.title)}</strong></div><div class="cn-genres">${rec.genres.split("|").map(g=>`<span class="cn-pill">${esc(g)}</span>`).join("")}</div><span class="cn-score">Score ${fmt(rec.score)}</span></article>`).join("") : '<p>No unseen movies remain in the catalog.</p>'}</section>`).join("");
  if(entries.length===3) {
    const ids = name => new Set(state.results[name].recommendations.map(r=>r.item_id));
    const overlap = (a,b) => [...ids(a)].filter(id=>ids(b).has(id)).length;
    container.insertAdjacentHTML("afterbegin", `<p class="cn-overlap">Top-10 overlap: SASRec / GRU4Rec ${overlap("sasrec","gru4rec")}/10 · SASRec / Popularity ${overlap("sasrec","popularity")}/10 · GRU4Rec / Popularity ${overlap("gru4rec","popularity")}/10</p>`);
  }
}
window.addEventListener("message", event=>{
  if(event.source !== parent || event.data.type !== "cinenext:state") return;
  data=event.data.payload; busy=false; document.body.classList.remove("cn-busy");
  try {
    if(!initialized) initialize();
    recommendations();
    $("#live-status").textContent=data.state.notice || "Connected to local Python models";
    document.body.classList.add("cn-ready");
  } catch(error) {
    document.body.classList.add("cn-ready");
    $("#live-status").textContent="Unable to render this screen: " + error.message;
    console.error(error);
  }
});
let lastHeight=0;
new ResizeObserver(()=>{
  const height=Math.ceil(document.body.scrollHeight);
  if(height!==lastHeight) {lastHeight=height;parent.postMessage({type:"cinenext:height",height},"*");}
}).observe(document.body);
parent.postMessage({type:"cinenext:ready"},"*");
