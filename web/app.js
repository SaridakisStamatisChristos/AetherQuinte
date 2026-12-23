"use strict";
const el = id => document.getElementById(id);
const put = (id, value) => { el(id).textContent = value; };
const pct = n => (100*n).toFixed(1) + "%";
const fmt = new Intl.DateTimeFormat("en-GB", {
  timeZone:"Europe/Paris", day:"numeric", month:"short", hour:"2-digit", minute:"2-digit"
});
const time = iso => fmt.format(new Date(iso));
let data;

function row(table, cells) {
  const tr = el(table).insertRow();
  cells.forEach(value => { tr.insertCell().textContent = value; });
  return tr;
}

function audit() {
  put("metrics", "");
  for (const [key, m] of Object.entries(data.metrics).sort()) {
    if (key.endsWith("-"+el("sample").value)) {
      row("metrics", [key.slice(0,4), m.races.toLocaleString(), pct(m.winner),
        m.hits.toFixed(2), m.randomHits.toFixed(2)]);
    }
  }
  put("method", "The production models use "+data.training.toLocaleString()+
    " races across two groups, trot and gallop. A conditional logit model compares recent finishes, incidents, career record, earnings, driver, trainer, age and draw within each field.");
  const p = data.payout;
  put("payout", p ? "Replayed on published dividends for "+p.quinteTicket.races.toLocaleString()+
    " Quinté+ races since 2023, one line per race on these five returned "+pct(p.quinteTicket.roi)+
    ". A win bet on the first pick returned "+pct(p.quinteWin.roi)+"." : "");
  const done = data.history.filter(x => x.evaluation);
  const paired = done.map(x=>x.evaluation).filter(e=>e.marketWin && e.formWin);
  el("comparison").hidden = !paired.length;
  put("paired","");
  if (paired.length) {
    for (const [label, key] of [["Blend",null],["Form","formWin"],["Market","marketWin"]]) {
      const mean = name => paired.reduce((s,e)=>s+(key ? e[key] : e)[name],0)/paired.length;
      row("paired",[label,paired.length,mean("hits").toFixed(2),mean("logLoss").toFixed(3)]);
    }
  }
  put("forward", done.length ? "Scored forecasts · "+done.length+
    " races · "+(done.reduce((a,x)=>a+x.evaluation.hits,0)/done.length).toFixed(2)+
    " hits per race. The most recent saved forecast before each start is scored." :
    "Forward results will appear after the first official finish is confirmed.");
}

function render() {
  if (!data) return;
  const r = data.history.find(c=>c.id===el("race").value);
  el("card").hidden = !r;
  const notes = [...data.issues];
  if (!r) notes.push("No verified pre-race forecast available. Last check "+time(data.updated)+".");
  put("alert", notes.join(" · "));
  if (!r) return;
  const closed = Date.now() >= Date.parse(r.start);
  const stale = Date.now()-Date.parse(r.captured) > 3600000;
  put("status", "Quinté+  /  "+(r.evaluation ? "Scored" : closed ? "Archived" :
    stale ? "Stale snapshot" : "Pre-race"));
  put("venue", r.venue);
  put("meta", [r.code, time(r.start)+" Paris", r.discipline, r.distance+" m",
    r.rows.length+" runners", r.withdrawn+" withdrawn"].join("  ·  "));
  put("picks","");
  for (const p of r.rows.slice(0,5)) {
    const b = document.createElement("b");
    b.textContent = p.number;
    el("picks").append(b);
  }
  put("source", (r.blend ? "Form + market" : "Form only · incomplete or stale odds")+
    " · Captured "+time(r.captured)+" Paris · PMU "+r.service);
  const key = el("sort").value;
  put("rows","");
  const list = [...r.rows].sort((a,b)=>key==="win" ? b.win-a.win : a[key]-b[key]);
  for (const p of list) {
    const tr = row("rows",[r.rows.indexOf(p)+1, "#"+p.number, pct(p.win),
      pct(p.top3), pct(p.top5), p.formRank, p.marketRank ?? "—"]);
    tr.cells[4].style.setProperty("--p",pct(p.top5));
    tr.cells[5].className = tr.cells[6].className = "extra";
  }
  put("evaluation", r.evaluation ? "Official result · "+r.evaluation.hits+
    " of 5 matched · Winner "+(r.evaluation.winner?"matched":"missed") :
    closed ? "Unscored · awaiting a verifiable result." :
    "Runner numbers follow the official card. Refresh before the start to check for changes.");
}

async function load() {
  el("reload").disabled = true;
  try {
    const response = await fetch("./data.json",{cache:"no-store"});
    if (!response.ok) throw Error("Feed");
    const fresh = await response.json();
    const previous = el("race").value;
    data = fresh;
    el("race").replaceChildren(...data.history.map(r=>new Option(time(r.start)+" · "+r.code,r.id)));
    if (data.history.some(x=>x.id===previous)) el("race").value=previous;
    audit();
    render();
  } catch {
    put("alert","Refresh failed. Any visible forecast is a previous snapshot.");
  } finally { el("reload").disabled = false; }
}
el("race").onchange = el("sort").onchange = render;
el("sample").onchange = audit;
el("reload").onclick = load;
load();
setInterval(load,300000);
