// Render smoke test for the data-browser pages: load the page's own scripts,
// stub just enough DOM, and run the renderers on real payload files.
// Usage: node tests/tools/render_smoke.js <page.html> <payload.json>...
// Prints SMOKE_JSON / SMOKE_LABELS / SMOKE_ROUTE lines; the pytest wrapper
// asserts on them.  This is deliberately not just a syntax check: a runtime
// error in the renderer is what makes the page look "empty" in a browser.
const fs = require("fs");

const page = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(
  (m) => m[1]);
if (scripts.length !== 2) {
  console.error("page shape changed: expected 2 scripts, got " + scripts.length);
  process.exit(2);
}
const prelude = scripts[0];      // window.__SERIES__ / __PAGES__ / __PROFILE_META__
const renderer = scripts[1];

const payloads = process.argv.slice(3).map((f) => ({
  file: f.split("/").pop(), doc: JSON.parse(fs.readFileSync(f, "utf8")),
}));

const stub = { textContent: "", innerHTML: "", hidden: true, value: "",
               addEventListener() {} };
const _els = {};
globalThis.document = { addEventListener() {},
  getElementById(id) {
    return (_els[id] = _els[id] || Object.assign({ id: id }, stub));
  },
  querySelectorAll() { return []; } };
globalThis.window = {};
globalThis.location = { search: "", replace() {} };
globalThis.fetch = async () => { throw new Error("no network"); };

// the page assigns its globals in the prelude script; run it for real so a
// broken injection is caught here too
new Function("window", "document", prelude)(globalThis.window,
                                            globalThis.document);

const tail = `
const P = PAYLOADS;
P.forEach((p) => { p.series = seriesOf(p.doc); });
const cap = P.filter((p) => p.series === "capacity");
const ben = P.filter((p) => p.series === "benefit");
const RESULT = {};
let total = 0;
function check(name, set, fn) {
  if (!set.length) return;
  const out = fn();
  const joined = out.join("");
  const svg = (joined.match(/<svg /g) || []).length;
  const rows = (joined.match(/<tr>/g) || []).length;
  const notes = out.filter((x) => /^<li/.test(x)).length;
  const warn = out.filter((x) => /warn/.test(x)).length;
  /* series colours actually used on <path>/<circle> (grid/axis excluded):
     the charts must tell series apart by colour, not only by dash */
  const uniq = new Set(
    [...joined.matchAll(/<(?:path|polyline|circle)[^>]*stroke="(#[0-9a-fA-F]{6})"/g)]
      .map((m) => m[1].toLowerCase()));
  RESULT[name] = { runs: set.length, blocks: out.length, svg: svg, tr: rows,
                   notes: notes, warn: warn, chars: joined.length,
                   facets: out.filter((x) => x.indexOf("<h3") === 0).length,
                   span: joined.indexOf("完成所有请求的时间") >= 0,
                   mixed: joined.indexOf("本图包含形态") >= 0,
                   daggers: (joined.match(/†/g) || []).length,
                   colors: uniq.size,
                   /* one engine/detect table per loaded run */
                   eng: (joined.match(/class="eng"/g) || []).length };
  total += joined.length;
  if (svg === 0 || joined.length < 800) {
    throw new Error(name + " rendered nothing");
  }
}
check("capacity", cap, () => capRender(cap));
check("benefit", ben, () => benRender(ben));
const sum = summaryTable(P);
console.log("SMOKE_JSON " + JSON.stringify({
  series: RESULT,
  summaryRows: (sum.match(/<tr>/g) || []).length - 1,
}));
console.log("SMOKE_LABELS " + JSON.stringify({
  device: profMeta("device").label,
  live: profMeta("live").label,
  liveLeak: capLeak({ measure: { tier_tokens:
    { device: 1, host: 2, storage: 3 } } }, "live"),
}));
console.log("SMOKE_ROUTE " + JSON.stringify({
  capacity: routeTarget([{ series: "capacity" }]),
  benefit: routeTarget([{ series: "benefit" }]),
  mixed: routeTarget([{ series: "capacity" }, { series: "benefit" }]),
}));
// home list: default order is newest first, and every row links into the
// page of its own series
const SAMPLE = [
  { file: "e2e-capacity-b.json", series: "capacity", mtime: "2026-12-01 10:00:00" },
  { file: "e2e-cache-benefit-c.json", series: "benefit", mtime: "2026-12-09 09:00:00" },
  { file: "e2e-capacity-a.json", series: "capacity", mtime: "2026-12-05 12:00:00" },
];
// picker: the keyword box narrows the list above it (it no longer loads by
// name), and files that are already loaded come back checked
const PICK = [
  { file: "x-a.json", series: SERIES || "capacity", label: "alpha" },
  { file: "x-b.json", series: SERIES || "capacity", label: "beta" },
  { file: "y-c.json", series: (SERIES || "capacity") === "capacity"
      ? "benefit" : "capacity", label: "gamma" },
];
STATE.files = PICK;
STATE.runs = [{ file: "x-b.json", series: SERIES || "capacity", doc: {} }];
STATE.q = "";
renderPicker();
const pickAll = document.getElementById("picker").innerHTML;
STATE.q = "beta";
renderPicker();
const pickNarrow = document.getElementById("picker").innerHTML;
console.log("SMOKE_PICK " + JSON.stringify({
  rows: (pickAll.match(/data-file=/g) || []).length,
  checked: (pickAll.match(/ checked/g) || []).length,
  narrow_rows: (pickNarrow.match(/data-file=/g) || []).length,
  narrow_has_b: pickNarrow.indexOf("x-b.json") >= 0,
  narrow_has_a: pickNarrow.indexOf("x-a.json") >= 0,
  status: document.getElementById("status").textContent,
}));
console.log("SMOKE_LIST " + JSON.stringify({
  default_order: fileOrder(SAMPLE, "time_desc").map((r) => r.file),
  oldest_first: fileOrder(SAMPLE, "time_asc").map((r) => r.file),
  by_name: fileOrder(SAMPLE, "name").map((r) => r.file),
  only_benefit: fileFilter(SAMPLE, { series: "benefit" }).map((r) => r.file),
  search_a: fileFilter(SAMPLE, { q: "capacity-a" }).map((r) => r.file),
  link_capacity: openURL(SAMPLE[0]),
  link_benefit: openURL(SAMPLE[1]),
}));
`;
new Function("PAYLOADS", renderer + "\n" + tail)(payloads);
