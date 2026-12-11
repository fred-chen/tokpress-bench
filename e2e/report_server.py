#!/usr/bin/env python3
"""Catalogue-aware report server over runs/.

    python3 report_server.py RUNS_DIR PORT

A bare `python3 -m http.server` cannot notice that the operator deleted or
copied payloads between sweeps: `report-catalogue.json` is a snapshot written
at run time, and the picker kept listing files that no longer exist (and
missing files that were added or renamed by hand).  This server answers THAT
one request from a fresh scan of the disk -- incremental, because an entry is
still reused while size+mtime are unchanged -- and marks every response with
`X-KVPress-Report` so `serve_report()` can tell "our" server from anything
else squatting the port.

The pages are answered the same way, and for the same reason: the browser
HTML is CODE (viewer.py), not a run artefact.  `/`, the series pages and
their aliases are rendered from that code at request time; runs/ therefore
holds only the JSON payloads the pages fetch.  Nothing here ever writes a
file -- the server is a pure observer of the directory plus a renderer of
the shipped viewer.
"""

import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_series as rs       # noqa: E402
import viewer                    # noqa: E402

# series id -> the identity the series' switch bar highlights
_SWITCHER = {"capacity": "capacity", "benefit": "cache-benefit"}
_CSS: Optional[str] = None
_CAPACITY_META: Optional[dict] = None
_PAGES: dict = {}


def _css() -> str:
    global _CSS
    if _CSS is None:
        try:
            import cache_benefit as cb
            _CSS = cb.HTML_CSS
        except Exception:                        # noqa: BLE001
            _CSS = ""
    return _CSS


def _capacity_meta() -> dict:
    """The capacity page's profile labels, derived from the planner's own
    PROFILES -- one source, no drift with what the sweeps actually ran."""
    global _CAPACITY_META
    if _CAPACITY_META is None:
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "_capacity_page_meta", HERE / "multi_turn_gain.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _CAPACITY_META = {
                k: {"label": v["label"], "tiers": list(v["tiers"]),
                    "missing": list(v.get("missing") or [])}
                for k, v in mod.PROFILES.items()}
        except Exception:                        # noqa: BLE001
            _CAPACITY_META = {}
    return _CAPACITY_META


def page_html(path: str) -> Optional[str]:
    """The browser page for a route, rendered from the viewer code (cached:
    it carries no run data, so one render serves every reader).  None when
    the path is not one of the viewer's own pages -- those stay static."""
    key = path.split("?")[0].lstrip("/") or "index.html"
    if key in _PAGES:
        return _PAGES[key]
    html = None
    if key == rs.HOME_FILE:
        html = viewer.render_page(series=None, css=_css(),
                                  switcher=rs.switcher_bar("home"))
    else:
        for ser in viewer.SERIES:
            if key in (ser["page"], ser.get("alias")):
                html = viewer.render_page(
                    series=ser["id"], css=_css(),
                    switcher=rs.switcher_bar(
                        _SWITCHER.get(ser["id"], ser["id"])),
                    profile_meta=(_capacity_meta()
                                  if ser["id"] == "capacity" else None))
                break
    if html is not None:
        _PAGES[key] = html
    return html


class Handler(SimpleHTTPRequestHandler):
    server_version = "KVPressReport/1"

    def end_headers(self):
        self.send_header("X-KVPress-Report", "1")
        if self.path.split("?")[0].endswith(".json"):
            self.send_header("Cache-Control", "no-store")
        SimpleHTTPRequestHandler.end_headers(self)

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        route = self.path.split("?")[0]
        if route == "/" + viewer.CATALOGUE_NAME:
            try:
                body = json.dumps(
                    viewer.build_catalogue(Path(self.directory)),
                    ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
            except Exception as exc:  # noqa: BLE001 -- serve the file instead
                self.log_message("catalogue rebuild failed: %s", exc)
                return SimpleHTTPRequestHandler.do_GET(self)
            return self._send(body, "application/json; charset=utf-8")
        page = page_html(route)
        if page is not None:
            return self._send(page.encode("utf-8"),
                              "text/html; charset=utf-8")
        return SimpleHTTPRequestHandler.do_GET(self)


def main(argv):
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    httpd = ThreadingHTTPServer(
        ("0.0.0.0", int(argv[2])),
        partial(Handler, directory=str(Path(argv[1]).resolve())))
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
