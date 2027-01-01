import { explain, rule } from "./explain.js";

const $ = (id) => document.getElementById(id);
const count = (n) => typeof n === "number" ? n.toLocaleString("en") : String(n); // a damaged shape can hold anything
const some = (n, one, many = `${one}s`) => `${count(n)} ${n === 1 ? one : many}`;
const EXAMPLES = [
  ["CMIP6 rain", "gs://cmip6/CMIP6/CMIP/MPI-M/MPI-ESM1-2-LR/historical/r1i1p1f1/Amon/pr/gn/v20190710"],
  ["HRRR weather analysis, 1000 hPa", "s3://hrrrzarr/sfc/20210601/20210601_12z_anl.zarr/1000mb"],
];
const ROWS = 500, NAMES = 12;

let checked = ""; // the address of the running or last check
let worker, loaded = false, broken = "", since = 0, last; // `since`: when the running check was started, 0 if none runs

function say(text, error = false) { $("status").textContent = text; $("status").classList.toggle("error", error); }
function buttons() { $("go").hidden = since > 0; $("stop").hidden = !since; }

/** A new worker. Loading takes some seconds, so it starts before an address is typed. */
function startWorker() {
  worker?.terminate();
  loaded = false; broken = "";
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data }) => receive[data.kind](data);
  worker.onerror = () => receive.broken({ text: "The checker could not be loaded. Is there a connection to cdn.jsdelivr.net?" });
}

const receive = {
  ready({ version }) { loaded = true; $("version").textContent = version; if (since) say("Reading the metadata…"); },
  broken({ text }) { broken = text; since = 0; buttons(); say(text, true); },
  progress({ phase, requests, objects, waiting }) {
    if (!since) return;
    const what = { metadata: `Reading the metadata… ${some(requests, "request")}`, listing: `Listing the chunks… ${some(objects, "file")}`,
      rules: `Applying the rules to ${some(objects, "file")}…` }[phase];
    say(what + (waiting ? " The server is slow to answer, trying again." : ""));
  },
  answer({ report, error, unexpected }) {
    const seconds = (performance.now() - since) / 1000;
    since = 0; buttons();
    if (unexpected) startWorker(); // Python may be unusable now
    if (!error || error.includes("(CORS)")) { $("command").textContent = command(checked); $("region").hidden = !/^s3:|^https:\/\/[^/]+\.s3\.amazonaws\.com\//.test(checked); $("again").hidden = false; }
    if (error) { say(error, true); return; }
    show(report);
    say(`Done in ${seconds.toFixed(1)} s.`);
    history.replaceState(null, "", `#${encodeURIComponent(report.store)}`);
  },
};

/** The same check for a terminal. */
function command(address) {
  const quoted = /^[\w:/.,=@%+-]+$/.test(address) ? address : `'${address.replaceAll("'", "'\\''")}'`;
  return ["uvx zarr-checkup", quoted, /^(s3|gs):/.test(address) && "--anon"].filter(Boolean).join(" ");
}

const isOdd = (a) => a.findings.some((f) => f.level === "check");

/** An element with text or other elements in it. Never HTML: names and messages come from the store. */
function make(tag, className, ...content) { const e = document.createElement(tag); e.className = className; e.append(...content); return e; }

/** The chunks from first to last, in one strip. A gap is always at least one pixel wide, so a single chunk is not lost. */
function strip(a) {
  const c = document.createElement("canvas");
  c.width = 480; c.height = 1;
  c.setAttribute("role", "img");
  c.setAttribute("aria-label", `${some(a.expected - a.present, "chunk")} missing of ${count(a.expected)}`);
  const g = c.getContext("2d");
  const paint = (name) => { const probe = document.createElement("i"); probe.style.color = `var(${name})`; document.body.append(probe); const v = getComputedStyle(probe).color; probe.remove(); return v; };
  g.fillStyle = paint("--there"); g.fillRect(0, 0, c.width, 1);
  g.fillStyle = paint("--gone");
  for (const [from, to] of a.missing) {
    const x = Math.floor(from / a.expected * c.width);
    g.fillRect(x, 0, Math.max(1, Math.ceil((to + 1) / a.expected * c.width) - x), 1);
  }
  return c;
}

/** The findings of one level, those of the whole store first. Arrays with the same finding share one entry. */
function findings(report, level) {
  const same = new Map();
  for (const [name, list] of [["", report.findings], ...report.arrays.map((a) => [a.name, a.findings])]) {
    for (const f of list) {
      if (f.level !== level) continue;
      const key = `${name ? "array" : "store"} ${f.kind} ${f.message}`;
      if (!same.has(key)) same.set(key, { ...f, names: [] });
      same.get(key).names.push(name || "The whole store");
    }
  }
  return [...same.values()].map(({ kind, message, names }) => {
    const rest = names.length - NAMES;
    const who = names.slice(0, NAMES).join(", ") + (rest > 0 ? ` and ${count(rest)} more` : "");
    const { title, text, lists } = explain({ kind, message });
    const entry = make("li", "", make("h4", "", title), make("p", "who", who), make("p", "", text));
    for (const { label, places, more } of lists) {
      const list = make("ul", "places", ...places.map((p) => make("li", "", p)));
      if (more) list.append(make("li", "more", `and ${count(more)} more`));
      entry.append(make("p", "label", label), list);
    }
    const why = make("a", "", "Why does it say this?");
    why.href = rule(kind);
    entry.append(make("p", "why", why));
    if (text !== message) entry.append(make("details", "exact", make("summary", "", `Exact message (${kind})`), make("p", "", message)));
    return entry;
  });
}

function table() {
  const wanted = last.arrays.filter((a) => !$("only").checked || isOdd(a));
  $("arrays").closest("table").classList.toggle("no-gaps", !wanted.some((a) => a.missing.length));
  $("arrays").replaceChildren(...wanted.slice(0, ROWS).map((a) => {
    const kinds = a.findings.flatMap((f, i) => [i ? ", " : "", make("span", f.level === "check" ? "gone" : "soft", f.kind)]);
    const extra = [a.sharded && "whole shards checked", a.sizes_not_checked && `sizes not fully checked: ${a.sizes_not_checked}`].filter(Boolean).join("; ");
    if (extra) kinds.push(make("div", "soft", extra));
    const cells = [[a.name], [a.shape.map(count).join(" × ") || "single value"], [a.chunks.map(count).join(" × ")], [count(a.present)], [count(a.expected)],
      a.missing.length ? [strip(a)] : [], kinds];
    return make("tr", "", ...cells.map((c) => make("td", "", ...c)));
  }));
  $("more").textContent = wanted.length > ROWS ? `The first ${ROWS} of ${count(wanted.length)} arrays. The saved report has all of them.` : "";
}

function show(report) {
  last = report;
  const odd = report.arrays.filter(isOdd).length, whole = report.findings.some((f) => f.level === "check");
  $("verdict").textContent = odd ? `${some(odd, "array")} of ${count(report.arrays.length)} to look at` : whole ? "Something to look at" : "Nothing to look at";
  $("summary").textContent = `${some(report.arrays.length, "array")}, ${some(report.objects, "file")} in ${report.store}`;
  $("checks").replaceChildren(...findings(report, "check"));
  const notes = findings(report, "note");
  $("notes").hidden = !notes.length; $("notes").open = false;
  $("notes").firstElementChild.textContent = `${some(notes.length, "note")}, usually fine`;
  $("notes").lastElementChild.replaceChildren(...notes);
  $("only").checked = odd > 0 && report.arrays.length > 20;
  table();
  URL.revokeObjectURL($("download").href);
  $("download").href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
  $("result").hidden = false;
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (since) return;
  const address = $("address").value.trim();
  $("result").hidden = true; $("again").hidden = true;
  if (!/^(https|s3|gs):\/\/[^/]/.test(address)) { say("Use an address with https://, s3:// or gs://. Example: gs://bucket/path/store.zarr", true); return; }
  if (broken) startWorker();
  checked = address;
  since = performance.now(); buttons();
  say(loaded ? "Reading the metadata…" : "Loading the checker, about 11 MB the first time…");
  worker.postMessage({ address });
});
$("stop").addEventListener("click", () => { since = 0; buttons(); startWorker(); say("Stopped."); });
$("only").addEventListener("change", table);
for (const b of document.querySelectorAll(".copy")) {
  const label = b.textContent;
  b.addEventListener("click", async () => {
    const text = b.dataset.copy === "link" ? `${location.origin}${location.pathname}#${encodeURIComponent(checked)}` : $("command").textContent;
    try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; } catch { b.textContent = "Copying is not allowed here"; }
    setTimeout(() => { b.textContent = label; }, 2000);
  });
}
for (const [name, address] of EXAMPLES) {
  const b = make("button", "", name);
  b.type = "button";
  b.addEventListener("click", () => { if (since) return; $("address").value = address; $("form").requestSubmit(); });
  $("examples").append(b);
}
// A link can carry an address. It is only filled in: a link alone should not start hundreds of requests.
if (location.hash.length > 1) { try { $("address").value = decodeURIComponent(location.hash.slice(1)); } catch { /* not an address */ } }
startWorker();
