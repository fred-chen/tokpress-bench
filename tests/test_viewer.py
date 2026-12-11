"""Data/presentation split: the pages ship WITHOUT data and load it in place.

A frozen page could not show a run written after it was generated, nor two runs
side by side; these tests pin the replacement contract -- an empty page + a
catalogue + payloads fetched at read time -- for BOTH e2e series.
"""

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "e2e"))

import multi_turn_gain as cs          # noqa: E402
import tier_hit_gain as cb          # noqa: E402
def test_catalogue_lists_one_row_per_run_not_per_facet(tmp_path):
    """facets (split_of) are the external-tool contract; the picker shows
    exactly one row per run, the bundle."""
    doc = {"schema": "kvpress.e2e.capacity-sweep/1", "stamp": "S",
           "cells": {"c": {"cell": "c", "conc": 1,
                           "measure": {"requests": 1}}}}
    (tmp_path / "e2e-capacity-S.json").write_text(json.dumps(doc),
                                                  encoding="utf-8")
    facet = dict(doc, split_of="e2e-capacity-S")
    (tmp_path / "e2e-capacity-S-coding-t2.json").write_text(
        json.dumps(facet), encoding="utf-8")
    cat = vw.build_catalogue(tmp_path)
    assert [e["file"] for e in cat["runs"]] == ["e2e-capacity-S.json"]
    assert cat["schema"].endswith("/2")


import viewer as vw                 # noqa: E402


def _capacity_payload(stamp="C1", label="a100-l1-l2"):
    return {"schema": cs.SCHEMA, "stamp": stamp, "label": label,
            "generated_at": "2026-12-09T11:24:13", "flat": False, "turns": 2,
            "endpoint": "http://10.128.58.20:19000", "engine": "sglang",
            "profiles": ["device", "device+host"], "concurrency": [1, 4],
            "workloads": {"len8193xd128-t2": {"id": "len8193xd128-t2",
                                              "label": "自定义 8193×128 tok",
                                              "prompt": 8193, "decode": 128,
                                              "turns": 2}},
            "capacities": {"device_tokens": 798848, "host_tokens": 1597728,
                           "cache_layers": ["device", "host"]},
            "cells": {
                "device-len8193xc1xd128t2": {
                    "cell": "device-len8193xc1xd128t2", "conc": 1,
                    "profile": "device", "workload": "len8193xd128-t2",
                    "hits": 0, "beyond": 1, "shared_by": 2,
                    "measure": {"requests": 1, "per_req_ttft_mean": 200.0,
                                "ttft_mean_ms": 200.0, "tpot_mean_ms": 12.0,
                                "agg_tps": 5000.0, "prefill_tps_wall": 4800.0,
                                "decode_tps_wall": 74.0, "wall_s": 1.7,
                                "tier_tokens": {"device": 0, "host": 8192}}},
                "device+host-len8193xc1xd128t2": {
                    "cell": "device+host-len8193xc1xd128t2", "conc": 1,
                    "profile": "device+host", "workload": "len8193xd128-t2",
                    "hits": 1, "beyond": 0, "shared_by": 2,
                    "measure": {"requests": 1, "per_req_ttft_mean": 200.0,
                                "ttft_mean_ms": 200.0, "tpot_mean_ms": 12.0,
                                "agg_tps": 5000.0, "prefill_tps_wall": 4800.0,
                                "decode_tps_wall": 74.0, "wall_s": 1.7,
                                "tier_tokens": {"device": 0, "host": 8192}}}}}


def _benefit_payload(stamp="B1"):
    return {"schema": "kvpress.e2e.cache-benefit/4", "stamp": stamp,
            "endpoint": "http://ai4090:30000", "layers": ["device", "host"],
            "scenarios": {"coding": {"label": "编程 (Coding)",
                                     "prompt_tokens": 56000,
                                     "decode_tokens": 700}},
            "specs": {}, "prompt_tokens": [56000], "concurrency": [1],
            "decode_tokens": [700],
            "cells": {"coding-len56000xc1xd700": {
                "scenario": "coding",
                "aggregate": {"miss": {"ttft_mean_ms": 11980.0,
                                       "decode_tokens_per_s": 34.6,
                                       "requests": 1},
                              "host": {"ttft_mean_ms": 2268.0,
                                       "decode_tokens_per_s": 83.0,
                                       "requests": 1}},
                "benefits": {"layers": {"host": {
                    "gain_vs_recompute_pct": 81.1,
                    "speedup_vs_recompute_x": 5.28}}},
                "capacity_blocked": [], "structural_tiers": [],
                "storage_shortcut_repeats": [], "measurements": []}}}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs")
    (d / "e2e-capacity-C1-a100-l1-l2.json").write_text(
        json.dumps(_capacity_payload()), encoding="utf-8")
    (d / "e2e-cache-benefit-B1.json").write_text(
        json.dumps(_benefit_payload()), encoding="utf-8")
    # a --compare product must NOT appear: it has facets, not cells
    (d / "e2e-capacity-cmp-X.json").write_text(json.dumps(
        {"schema": cs.SCHEMA, "kind": "compare", "stamp": "X",
         "facets": []}), encoding="utf-8")
    # an unrelated analysis file sitting in the same directory
    (d / "kvpress-cap-abc.analysis.json").write_text("{}", encoding="utf-8")
    return d


def test_catalogue_covers_both_series_and_skips_compare(runs):
    cat = json.loads(vw.write_catalogue(runs).read_text(encoding="utf-8"))
    by_file = {r["file"]: r for r in cat["runs"]}
    assert by_file["e2e-capacity-C1-a100-l1-l2.json"]["series"] == "capacity"
    assert by_file["e2e-capacity-C1-a100-l1-l2.json"]["turns"] == 2
    assert by_file["e2e-cache-benefit-B1.json"]["series"] == "benefit"
    assert "e2e-capacity-cmp-X.json" not in by_file
    assert "kvpress-cap-abc.analysis.json" not in by_file


def test_both_pages_ship_without_data(runs):
    for series, page in ((None, "index.html"),
                         ("capacity", "capacity-index.html"),
                         ("benefit", "cache-benefit.html")):
        paths = vw.write_page(runs, series, css="body{}",
                              switcher='<div class="series">nav</div>')
        html = paths[page].read_text(encoding="utf-8")
        # the page itself carries no run: no endpoint, no cell payload
        assert "http://10.128.58.20:19000" not in html
        assert "http://ai4090:30000" not in html
        assert "ttft_mean_ms" in html           # ... but the renderer knows it
        assert "report-catalogue.json" in html  # it reads the catalogue
        assert 'class="series"' in html
        assert html.count("<script>") == 2
        if series is None:
            # the home page is a single-click index: its markup has no
            # multi-select widgets (the renderer still knows how to draw them)
            assert "<button id=load" not in html
            assert "<section id=out" not in html
            assert "<button id=clear" not in html
            assert "data-sort=time_desc" in html and "data-series=" in html
    # stable aliases exist next to the canonical names
    assert (runs / "capacity-viewer.html").is_file()
    assert (runs / "benefit-viewer.html").is_file()


def test_js_parses(runs):
    """The client renderer is the whole point of the page: a syntax error there
    would render an empty page with a console error and look like 'no data'."""
    node = subprocess.run(["sh", "-c", "command -v node"], capture_output=True,
                          text=True)
    if node.returncode != 0 or not node.stdout.strip():
        pytest.skip("node not installed")
    for series in ("capacity", "benefit"):
        html = vw.render_page(series=series, css="")
        parts = re.findall(r"<script>(.*?)</script>", html, re.S)
        js = parts[-1]
        p = runs / ("%s-viewer.js" % series)
        p.write_text(js, encoding="utf-8")
        got = subprocess.run(["node", "--check", str(p)],
                             capture_output=True, text=True)
        assert got.returncode == 0, got.stderr[:800]


def test_pages_work_over_the_report_server(runs):
    """Exactly the deployment the user runs: `http.server` over runs/.  The page
    must find its catalogue and the payloads through relative URLs."""
    import socket

    # self-contained: do not depend on another test having written the
    # catalogue (workers under -n auto each get their own tmp dir and run in a
    # different order)
    vw.refresh(runs, "capacity", css="body{}")
    vw.refresh(runs, "benefit", css="body{}")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1",
         "--directory", str(runs)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = "http://127.0.0.1:%d/" % port
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "report-catalogue.json", timeout=1)
                break
            except (urllib.error.URLError, urllib.error.HTTPError,
                    ConnectionError):
                time.sleep(0.1)
        page = urllib.request.urlopen(base + "capacity-index.html",
                                     timeout=5).read().decode("utf-8")
        assert "report-catalogue.json" in page
        cat = json.loads(urllib.request.urlopen(
            base + "report-catalogue.json", timeout=5).read())
        assert {r["series"] for r in cat["runs"]} == {"capacity", "benefit"}
        payload = json.loads(urllib.request.urlopen(
            base + "e2e-capacity-C1-a100-l1-l2.json", timeout=5).read())
        assert payload["cells"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_the_renderers_actually_draw_payloads(runs):
    """Not just syntax: run the page's own renderer over both payload kinds and
    assert it produces charts and tables. A runtime error here is exactly what
    would make the page look 'empty' in the browser."""
    node = subprocess.run(["sh", "-c", "command -v node"], capture_output=True,
                          text=True)
    if node.returncode != 0 or not node.stdout.strip():
        pytest.skip("node not installed")
    page = vw.write_page(runs, "capacity", css="body{}")[
        "capacity-index.html"]
    got = subprocess.run(
        ["node", str(ROOT / "tests" / "tools" / "render_smoke.js"), str(page),
         str(runs / "e2e-capacity-C1-a100-l1-l2.json"),
         str(runs / "e2e-cache-benefit-B1.json")],
        capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr[-1500:]
    line = [ln for ln in got.stdout.splitlines() if ln.startswith("SMOKE_JSON ")]
    assert line, got.stdout[-500:]
    smoke = json.loads(line[0][len("SMOKE_JSON "):])
    cap, ben = smoke["series"]["capacity"], smoke["series"]["benefit"]
    assert cap["svg"] >= 3 and cap["tr"] >= 2   # trend + bars + span charts, tables
    assert cap["span"] is True                  # 块 3：请求完成时间分析
    assert cap["eng"] >= 1                      # 引擎与缓存（detect）卡片
    assert ben["svg"] >= 2 and ben["tr"] >= 2        # TTFT + decode speed
    assert smoke["summaryRows"] == 2                 # both loaded runs listed
    # the capacity line missing host is flagged, not silently published
    assert cap["warn"] >= 1
    # the page's own vocabulary must be in effect (a broken injection once made
    # every deployment render as its raw key, which also invented ⚠ marks)
    label_line = [ln for ln in got.stdout.splitlines()
                  if ln.startswith("SMOKE_LABELS ")]
    labels = json.loads(label_line[0][len("SMOKE_LABELS "):])
    assert labels["device"] == "仅 HBM（device）"
    assert labels["live"] == ""           # flat: no deployment to name
    assert labels["liveLeak"] == 0        # a line with every tier leaks nothing


def test_home_list_sorts_filters_and_links_into_the_right_page(runs):
    """Default order newest-first, sort buttons reorder, filter/search narrow,
    and every row points at that file's own series page with `?run=`."""
    node = subprocess.run(["sh", "-c", "command -v node"], capture_output=True,
                          text=True)
    if node.returncode != 0 or not node.stdout.strip():
        pytest.skip("node not installed")
    page = vw.write_page(runs, None, css="body{}")["index.html"]
    got = subprocess.run(
        ["node", str(ROOT / "tests" / "tools" / "render_smoke.js"), str(page),
         str(runs / "e2e-capacity-C1-a100-l1-l2.json"),
         str(runs / "e2e-cache-benefit-B1.json")],
        capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr[-1200:]
    line = lambda tag: json.loads(
        [ln for ln in got.stdout.splitlines() if ln.startswith(tag + " ")][0]
        [len(tag) + 1:])
    route = line("SMOKE_ROUTE")
    assert route["capacity"] == "capacity-index.html"
    assert route["benefit"] == "cache-benefit.html"
    assert route["mixed"] is None            # mixed set stays on the home page
    order = line("SMOKE_LIST")
    assert order["default_order"][0] == "e2e-cache-benefit-c.json"   # newest
    assert order["oldest_first"][0] == "e2e-capacity-b.json"
    assert order["only_benefit"] == ["e2e-cache-benefit-c.json"]
    assert order["search_a"] == ["e2e-capacity-a.json"]
    assert order["link_capacity"] == "capacity-index.html?run=e2e-capacity-b.json"
    assert order["link_benefit"] == (
        "cache-benefit.html?run=e2e-cache-benefit-c.json")
    # and the home page really renders rows from a catalogue file
    assert "renderHomeList" in str(page.read_text(encoding="utf-8"))


def test_two_runs_of_the_same_deployment_get_two_colours(tmp_path):
    """A multi-run chart used to draw both runs of the same deployment in one
    colour and tell them apart only by dash pattern; the page must give every
    series its own hue instead."""
    a = _capacity_payload("C1", "a100-l1")
    b = _capacity_payload("C2", "a100-l2")
    (tmp_path / "e2e-capacity-C1-a100-l1.json").write_text(json.dumps(a),
                                                           encoding="utf-8")
    (tmp_path / "e2e-capacity-C2-a100-l2.json").write_text(json.dumps(b),
                                                           encoding="utf-8")
    page = vw.write_page(tmp_path, "capacity", css="body{}")[
        "capacity-index.html"]
    smoke = _smoke(page, [tmp_path / "e2e-capacity-C1-a100-l1.json"])
    one = smoke["series"]["capacity"]["colors"]
    smoke = _smoke(page, [tmp_path / "e2e-capacity-C1-a100-l1.json",
                          tmp_path / "e2e-capacity-C2-a100-l2.json"])
    two = smoke["series"]["capacity"]["colors"]
    assert one >= 1 and two > one, (one, two)


def _smoke(page, payloads):
    node = subprocess.run(["sh", "-c", "command -v node"], capture_output=True,
                          text=True)
    if node.returncode != 0 or not node.stdout.strip():
        pytest.skip("node not installed")
    got = subprocess.run(
        ["node", str(ROOT / "tests" / "tools" / "render_smoke.js"), str(page)]
        + [str(p) for p in payloads],
        capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr[-1500:]
    line = [ln for ln in got.stdout.splitlines()
            if ln.startswith("SMOKE_JSON ")]
    assert line, got.stdout[-500:]
    out = json.loads(line[0][len("SMOKE_JSON "):])
    pick = [ln for ln in got.stdout.splitlines()
            if ln.startswith("SMOKE_PICK ")]
    if pick:
        out["pick"] = json.loads(pick[0][len("SMOKE_PICK "):])
    return out


def test_recalc_baseline_and_warm_runs_share_one_panel(tmp_path):
    """The no-warmup recompute run (turns=1, workload id without -t2) and the
    warm runs of the SAME shape -- same scenario + prompt + decode -- must
    render on the SAME charts: that comparison (recompute baseline vs hit
    curves) is exactly why the runs were made.  Panels used to group by the
    workload's display label, whose ×N 轮 wording differs between turns=1
    and turns=2, so the baseline vanished onto its own panels and looked
    "selected but not drawn"."""
    warm = _capacity_payload("C1", "g1")
    rec = _capacity_payload("C2", "recalc")
    warm["workloads"]["len8193xd128-t2"]["label"] = (
        "自定义 8193×128 tok ×2 轮（记录第 2 轮，前缀 8321）")
    rec["turns"] = 1
    rec["profiles"] = ["nocache"]
    rec["workloads"] = {"len8193xd128": {
        "id": "len8193xd128", "label": "自定义 8193×128 tok",
        "prompt": 8193, "decode": 128, "turns": 1}}
    rec["cells"] = {"nocache-len8193xc1xd128": {
        "cell": "nocache-len8193xc1xd128", "conc": 1, "profile": "nocache",
        "workload": "len8193xd128", "hits": 0, "beyond": 0,
        "measure": {"requests": 1, "ttft_mean_ms": 900.0,
                    "per_req_ttft_mean": 900.0, "tpot_mean_ms": 14.0,
                    "agg_tps": 4000.0, "prefill_tps_wall": 5100.0,
                    "decode_tps_wall": 70.0, "wall_s": 2.6}}}
    w = tmp_path / "e2e-capacity-C1-g1.json"
    r = tmp_path / "e2e-capacity-C2-recalc.json"
    w.write_text(json.dumps(warm), encoding="utf-8")
    r.write_text(json.dumps(rec), encoding="utf-8")
    page = vw.write_page(tmp_path, "capacity", css="body{}")[
        "capacity-index.html"]
    cap = _smoke(page, [w, r])["series"]["capacity"]
    assert cap["facets"] == 1          # ONE shape, ONE panel set
    assert cap["mixed"] is True        # and it says so: both labels named
    assert cap["svg"] >= 7             # six metrics + the hits chart together
    # a lone turns=1 run also renders -- the shape key must not need -t2
    assert _smoke(page, [r])["series"]["capacity"]["facets"] == 1


def test_series_page_filters_the_list_and_keeps_loaded_checked(tmp_path):
    """The old "type a filename to load it" box is gone: the keyword box
    narrows the file list above it, and runs that are already loaded come
    back checked -- otherwise 刷新清单 would silently drop the reader's
    selection mid-comparison."""
    page = vw.write_page(tmp_path, "capacity", css="body{}")[
        "capacity-index.html"]
    html = page.read_text(encoding="utf-8")
    assert "addmanual" not in html and "按名字加载" not in html
    assert 'id=q' in html and "筛选上面的文件" in html
    payload = tmp_path / "e2e-capacity-C1-a100-l1.json"
    payload.write_text(json.dumps(_capacity_payload("C1", "a100")),
                       encoding="utf-8")
    pick = _smoke(page, [payload])["pick"]
    assert pick["rows"] == 2 and pick["checked"] == 1
    assert pick["narrow_rows"] == 1 and pick["narrow_has_b"]
    assert not pick["narrow_has_a"]
    assert "筛出 1 个" in pick["status"]


def test_timeout_cut_cells_are_marked_in_the_browser_page(tmp_path):
    """The chart draws a 600 s plateau when a request hits the client timeout;
    the page must mark that point (†) and explain that the rate is a floor."""
    doc = _capacity_payload("C1", "a100-l1")
    cell = doc["cells"]["device-len8193xc1xd128t2"]
    cell["measure"] = dict(cell["measure"], requests=4, ok=3,
                           warnings=["request 2 failed: timeout: "
                                     "ReadTimeout('')"])
    (tmp_path / "e2e-capacity-C1.json").write_text(json.dumps(doc),
                                                   encoding="utf-8")
    page = vw.write_page(tmp_path, "capacity", css="body{}")[
        "capacity-index.html"]
    got = subprocess.run(
        ["node", str(ROOT / "tests" / "tools" / "render_smoke.js"), str(page),
         str(tmp_path / "e2e-capacity-C1.json")],
        capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr[-1200:]
    smoke = json.loads([ln for ln in got.stdout.splitlines()
                        if ln.startswith("SMOKE_JSON ")][0][11:])
    cap = smoke["series"]["capacity"]
    assert cap["daggers"] >= 1
    assert cap["warn"] >= 1          # the note says why the point is a floor


def test_same_scenario_wins_over_a_changed_workload_id(tmp_path):
    """A flat run and a tiered run record the same scenario under different
    payload ids (`len8193xd128` vs `len8193xd128-t2`). Faceting on the id split
    them across two charts, so "compare these two runs" silently showed one run
    per chart; facets are keyed by the human label instead."""
    a = _capacity_payload("C1", "a100-l1")
    b = _capacity_payload("C2", "a100-l1+l2")
    b["workloads"] = {"len8193xd128": dict(
        a["workloads"]["len8193xd128-t2"])}
    b["cells"] = {k.replace("len8193xd128-t2", "len8193xd128"):
                  dict(v, workload="len8193xd128")
                  for k, v in a["cells"].items()}
    for doc, name in ((a, "e2e-capacity-C1.json"), (b, "e2e-capacity-C2.json")):
        (tmp_path / name).write_text(json.dumps(doc), encoding="utf-8")
    page = vw.write_page(tmp_path, "capacity", css="body{}")[
        "capacity-index.html"]
    got = subprocess.run(
        ["node", str(ROOT / "tests" / "tools" / "render_smoke.js"), str(page),
         str(tmp_path / "e2e-capacity-C1.json"),
         str(tmp_path / "e2e-capacity-C2.json")],
        capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr[-1200:]
    smoke = json.loads([ln for ln in got.stdout.splitlines()
                        if ln.startswith("SMOKE_JSON ")][0][11:])
    cap = smoke["series"]["capacity"]
    assert cap["runs"] == 2 and cap["facets"] == 1     # one chart, both runs
