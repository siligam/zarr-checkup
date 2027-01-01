// A finding in plain words. The message of the checker stays the source: what doesn't have the expected form is shown as it is.

const TITLES = {
  "month-edge": "One end of every month looks incomplete",
  missing: "Chunks are missing",
  empty: "There is no data at all",
  layer: "A whole member, level or step is missing",
  constant: "Probably the same value everywhere",
  "long-gap": "A long stretch is nearly empty",
  small: "Some chunks are nearly empty",
  smaller: "Some chunks are much smaller than usual",
  seasonal: "Nearly empty in the same season every year",
  dip: "Single steps are smaller than their neighbours",
  sparse: "Probably a mostly constant field",
  "never-written": "Some places were never written",
  outside: "Files outside the shape of the array",
  "zero-bytes": "Files with a size of 0 bytes",
  "wrong-size": "Files with the wrong size",
  skipped: "Not checked",
  damaged: "The metadata can't be read",
  gone: "In the consolidated metadata, but not in the store",
  "no-arrays": "The store has no arrays",
  "not-consolidated": "No consolidated metadata",
};
const SECTIONS = {
  "the-store-and-its-metadata": ["no-arrays", "not-consolidated", "gone", "damaged", "skipped"],
  "missing-and-broken-chunks": ["missing", "empty", "layer", "never-written", "zero-bytes", "wrong-size", "outside"],
  "suspicious-sizes": ["constant", "sparse", "small", "long-gap", "seasonal", "smaller"],
  "small-drops": ["month-edge", "dip"],
};
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const DATE = String.raw`-?\d+-\d\d-\d\d \d\d:\d\d`;
const RANGE = String.raw`\d+(?:\.\.\d+)?(?: \(${DATE}(?: to ${DATE})?\))?`;
// "... : time 736..751 (2010-01-31 16:00 to 2010-02-01 07:00), 1408..1423 (...), and 197 more ranges", or the same in brackets
const PLACES = new RegExp(String.raw`^(.*?)(?:: | \()([^\s:()]+) (${RANGE}(?:, ${RANGE})*)(?:, and (\d+) more ranges)?\)?$`);
// "... value: time 0..9 (...); partly: time 20..29 (...)", where either list can be absent: "... value: partly: time 20..29 (...)"
const PARTLY = /^(.*)(: |; )partly: (.*)$/;
const EDGE = /^the (\w+) with the (first|last) time step of the month are smaller than those before and after: (\d+) of (\d+), typically by ([\d.]+) %$/;

/** The address of the section that explains a kind of finding. */
export function rule(kind) {
  const section = Object.keys(SECTIONS).find((s) => SECTIONS[s].includes(kind));
  return `https://github.com/siligam/zarr-checkup/blob/main/docs/rules.md${section ? `#${section}` : ""}`;
}

const count = (n) => Number(n).toLocaleString("en");

// Not the Date of JavaScript: model calendars have days such as 30 February.
function day(text, clock) {
  const [, y, m, d, time] = text.match(/^(-?\d+)-(\d\d)-(\d\d) (\d\d:\d\d)$/);
  return `${Number(d)} ${MONTHS[m - 1]} ${y}${clock ? `, ${time}` : ""}`;
}

function period(r) {
  if (!r.from) return r.lo === r.hi ? count(r.lo) : `${count(r.lo)} to ${count(r.hi)}`;
  const clock = [r.from, r.to].some((t) => !t.endsWith(" 00:00"));
  return r.from === r.to ? day(r.from, clock) : `${day(r.from, clock)} to ${day(r.to, clock)}`;
}

/** The places at the end of a message, and the text before them. Nothing if the message has another form. */
function split(message) {
  const found = message.match(PLACES);
  if (!found) return null;
  const [, text, dim, list, more = "0"] = found;
  const ranges = [...list.matchAll(new RegExp(String.raw`(\d+)(?:\.\.(\d+))?(?: \((${DATE})(?: to (${DATE}))?\))?`, "g"))]
    .map(([, lo, hi = lo, from, to = from]) => ({ lo: Number(lo), hi: Number(hi), from, to }));
  const dated = ranges.every((r) => r.from);
  return { text, ranges, dated, list: { label: dated ? "When" : `Where (${dim})`, places: ranges.map(period), more: Number(more) } };
}

/** Two lists: the steps where everything is missing, and those where only a part is. */
function missing(message) {
  const [, before, sign, after] = message.match(PARTLY) ?? [];
  const part = after && split(`: ${after}`);
  const whole = sign === "; " ? split(before) : { text: before };
  if (!part || !whole) return null;
  const lists = [[whole.list, "completely missing"], [part.list, "partly missing"]].filter(([list]) => list);
  return { text: whole.text, lists: lists.map(([list, what]) => ({ ...list, label: `${list.label}, ${what}` })) };
}

/** {title, text, lists}, a list is {label, places, more}: `places` are the first few, `more` says how many others there are. */
export function explain({ kind, message }) {
  const title = TITLES[kind] ?? kind, raw = { title, text: message, lists: [] };
  if (kind === "missing" && PARTLY.test(message)) return { ...raw, ...missing(message) };
  const found = split(message);
  if (!found) return raw;
  const { text, ranges, dated, list } = found;
  const plain = { title, text, lists: [list] };
  const edge = kind === "month-edge" && text.match(EDGE);
  if (!edge) return plain;

  const [, what, end, bad, all, percent] = edge;
  const one = what.replace(/s$/, ""), steps = Math.max(...ranges.map((r) => r.hi - r.lo + 1));
  const often = bad === all ? `In all ${count(all)} months checked` : `In ${count(bad)} of ${count(all)} months checked`;
  const sentence = `${often}, the ${one} with the ${end} time step is smaller than the ${what} before and after it, typically by ${percent} %. ` +
    (steps > 1 ? `Up to ${count(steps)} time steps are stored together, so even a small drop can mean that one of them is empty. ` : "") +
    `To be sure, read the ${end} time step of one of these months.`;
  // The month is clear if the edge is inside or next to the range, so not for ranges as long as a month or joined ones.
  const month = ({ from, to }) => { const [y, m] = (end === "last" ? from : to).split(/(?<=\d)-/); return `${MONTHS[m - 1]} ${y}`; };
  const names = ranges.map((r) => r.from && month(r));
  const clear = dated && new Set(names).size === names.length && ranges.every((r) => near(r));
  return { ...plain, title: `The ${end} time step of ${bad === all ? "every month" : "many months"} is probably incomplete`, text: sentence,
    lists: [clear ? { ...list, label: "Months", places: names } : list] };
}

/** True if a range lies in one month or reaches from one into the next. */
function near({ from, to }) {
  const number = (t) => { const [y, m] = t.split(/(?<=\d)-/); return y * 12 + Number(m); };
  return number(to) - number(from) <= 1;
}
