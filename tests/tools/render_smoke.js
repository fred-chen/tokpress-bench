// Render smoke test for the data-browser page: loads the page's own JS,
// stubs just enough DOM, and runs the renderers on real payload files.
// Usage: node tests/tools/render_smoke.js <page.html> <payload.json>...
// Prints one JSON object; the pytest wrapper asserts on it.
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const m = html.match(/window\.__PROFILE_META__ = ([\s\S]*?);<\/script><script>([\s\S]*?)<\/script><\/body>/);
if (!m) { console.error("page shape changed: no meta/js pair"); process.exit(2); }
const js = m[2];
const stub = { textContent: "", innerHTML: "", hidden: true, value: "",
               addEventListener() {} };
globalThis.document = { addEventListener() {},
  getElementById() { return Object.assign({}, stub); },
  querySelectorAll() { return []; } };
globalThis.window = { __PROFILE_META__: null };
globalThis.location = { search: "" };
globalThis.fetch = async () => { throw new Error("no network"); };
const meta = JSON.parse(m[1].trim().replace(/;\s*$/, ""));
const payloads = process.argv.slice(3).map((f) => ({
  file: f.split("/").pop(), doc: JSON.parse(fs.readFileSync(f, "utf8")),
}));
const tail = `
const P = PAYLOADS;
P.forEach((p) => { p.series = seriesOf(p.doc); });
const cap = P.filter((p) => p.series === "capacity");
const ben = P.filter((p) => p.series === "benefit");
let total = 0;
const RESULT = {};
function check(name, set, fn) {
  if (!set.length) return;
  const out = fn();
  const joined = out.join("");
  const svg = (joined.match(/<svg /g) || []).length;
  const rows = (out.join("").match(/<tr>/g) || []).length;
  const notes = out.filter((x) => /^<li/.test(x)).length;
  const warn = out.filter((x) => /warn/.test(x)).length;
  const chars = out.join("").length;
  total += chars;
  RESULT[name] = { runs: set.length, blocks: out.length, svg: svg,
                  tr: rows, notes: notes, warn: warn, chars: chars,
                  facets: out.filter((x) => x.indexOf("<h3") === 0).length };
console.log(name + ": runs=" + set.length + " blocks=" + out.length +
              " svg=" + svg + " tr=" + rows + " notes=" + notes +
              " warn=" + warn + " chars=" + chars);
  if (svg === 0 || chars < 800) { throw new Error(name + " rendered nothing"); }
}
check("capacity", cap, () => capRender(cap));
check("benefit", ben, () => benRender(ben));
const sum = summaryTable(P);
console.log("summary rows:", (sum.match(/<tr>/g) || []).length - 1);
console.log("TOTAL chars:", total);
console.log("SMOKE_JSON " + JSON.stringify(
  { series: RESULT, summaryRows: (sum.match(/<tr>/g) || []).length - 1 }));
console.log("SMOKE_LABELS " + JSON.stringify({
  device: profMeta("device").label,
  live: profMeta("live").label,
  liveLeak: capLeak({ measure: { tier_tokens:
    { device: 1, host: 2, storage: 3 } } }, "live"),
}));
`;
window.__PROFILE_META__ = meta;
new Function("META", "PAYLOADS", js + "\n" + tail)(
  meta, payloads);
