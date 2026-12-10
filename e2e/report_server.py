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
else squatting the port.  Everything else is still plain static serving: the
page remains a read-only observer, and no request writes anything.
"""

import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import viewer  # noqa: E402


class Handler(SimpleHTTPRequestHandler):
    server_version = "KVPressReport/1"

    def end_headers(self):
        self.send_header("X-KVPress-Report", "1")
        if self.path.split("?")[0].endswith(".json"):
            self.send_header("Cache-Control", "no-store")
        SimpleHTTPRequestHandler.end_headers(self)

    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] == "/" + viewer.CATALOGUE_NAME:
            try:
                body = json.dumps(
                    viewer.build_catalogue(Path(self.directory)),
                    ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
            except Exception as exc:  # noqa: BLE001 -- serve the file instead
                self.log_message("catalogue rebuild failed: %s", exc)
                return SimpleHTTPRequestHandler.do_GET(self)
            self.send_response(200)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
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
