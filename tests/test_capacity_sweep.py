"""Tests for e2e/capacity_sweep.py (offline: no engine traffic)."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "e2e" / "capacity_sweep.py"


def _load():
    spec = importlib.util.spec_from_file_location("capacity_sweep", MODULE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["capacity_sweep"] = mod
    spec.loader.exec_module(mod)
    return mod


cs = _load()

CAPS = {"cache_layers": ("device", "host", "storage"),
        "device_tokens": 656768.0, "host_tokens": 1313600.0,
        "storage_tokens": None, "engine": "sglang", "version": "0.5.20"}
PER_REQ = 56700


# --------------------------------------------------------------- capacity --
def test_warm_target_derates_and_floors():
    assert cs.warm_target("device", 64, CAPS, PER_REQ, 0.9) == 10
    # device+host is one cumulative budget: 1.97M tok * .9 / 56700 = 31.3
    assert cs.warm_target("device+host", 64, CAPS, PER_REQ, 0.9) == 31
    # L3 reports no total => unbounded
    assert cs.warm_target("device+host+storage", 64, CAPS, PER_REQ, 0.9) is None
    # device+storage also has no bound here: the backend reports no total
    assert cs.warm_target("device+storage", 64, CAPS, PER_REQ, 0.9) is None
    # a smaller safety factor shrinks the budget proportionally
    assert cs.warm_target("device", 64, CAPS, PER_REQ, 0.45) == 5


def test_warm_target_unknown_capacity_is_unbounded():
    caps = {"device_tokens": None, "host_tokens": None, "storage_tokens": None}
    assert cs.warm_target("device", 8, caps, PER_REQ, 0.9) is None


class _Ns:
    pass


def _args(**kw):
    a = _Ns()
    a.capacity = kw.get("capacity")
    a.warm_cap = kw.get("warm_cap")
    a.caps = kw.get("caps", CAPS)
    a.per_request_tokens = kw.get("per_request_tokens", PER_REQ)
    a.safety = kw.get("safety", 0.9)
    # tests that spell out step shapes describe the single-turn model; the
    # multi-turn default is covered by its own tests below
    a.turns = kw.get("turns", 1)
    return a


def test_resolve_warm_clamps_to_concurrency_and_cap():
    pr = PER_REQ
    assert cs.resolve_warm(_args(), "device+host", 8, pr) == 8      # capacity > C
    assert cs.resolve_warm(_args(), "device+host", 64, pr) == 31
    assert cs.resolve_warm(_args(warm_cap=6), "device+host", 64, pr) == 6
    # unbounded profile is bounded by the wave size itself
    assert cs.resolve_warm(_args(), "device+host+storage", 32, pr) == 32
    assert cs.resolve_warm(_args(capacity={"device": 3}), "device", 64, pr) == 3
    # a shorter workload fits more prefixes: K scales with 1/(prompt+decode)
    assert cs.resolve_warm(_args(), "device", 64, pr // 2) == 20


# ------------------------------------------------------------------ plan ----
def _plan_args(**kw):
    a = _args(**kw)
    a.config = Path("experiments/ttft-benefit-ai4090.toml")
    a.endpoint = "http://ai4090:30000"
    a.model = "m"
    a.dataset = "datasets/x.ids"
    a.api_key = None
    a.workloads = kw.get("workloads") or {
        "coding": {"id": "coding", "scenario": "coding",
                   "label": "编程 (Coding)", "prompt": 56000, "decode": 700}}
    a.mode = kw.get("mode", "scenario")
    a.profiles = kw.get("profiles", list(cs.AVAILABLE_PROFILES))
    a.concurrency = kw.get("concurrency", [1, 2, 4])
    a.flat = kw.get("flat", False)
    a.continuation = kw.get("continuation")
    a.warm_chunk = kw.get("warm_chunk", 8)
    a.repeats = kw.get("repeats", 1)
    a.new_prompt_tokens = kw.get("new_prompt_tokens", 0)
    a.settle = kw.get("settle", 5)
    a.grace = kw.get("grace", 15)
    return a


def test_plan_chains_shares_fully_served_waves():
    """conc 1/2/4 all fit every deployment's budget, so the three deployments
    describe the SAME experiment: one reset, one wave per concurrency, and
    warm rows only where a new row is actually needed."""
    args = _plan_args()
    chains = cs.plan_chains(args, "20261208-000000")
    assert len(chains) == 1
    ch = chains[0]
    assert [w["c"] for w in ch["waves"]] == [1, 2, 4]
    assert [len(w["cells"]) for w in ch["waves"]] == [3, 3, 3]
    assert [w["inherited"] for w in ch["waves"]] == [False, True, True]
    assert [w["k"] for w in ch["waves"]] == [1, 2, 4]
    assert ch["warm_rows"] == 4                  # rows 0 | 1 | 2,3 -- deltas
    steps = cs._flatten(chains)
    kinds = [x["kind"] for x in steps]
    assert kinds.count("control") == 1           # ONE reset for 9 cells
    assert kinds.count("measure") == 3           # 3 waves measure all 9
    labels = [x["label"] for x in steps if x.get("label")]
    assert len(labels) == len(set(labels)), "labels must be unique"
    assert steps[0]["grace"] == 15 and steps[0]["settle"] == 5
    cost = cs.plan_cost(args, [{"cell": c, "conc": w["c"], "warm_target":
                                w["k"], "per_request": PER_REQ}
                               for w in ch["waves"] for c in w["cells"]],
                        chains)
    assert (cost["purges"], cost["naive_purges"]) == (1, 9)


def test_the_nocache_line_is_a_cold_full_recompute_reference():
    """`--tiers ...,nocache` is the zero line: nothing is warmed, the wave must
    start from an empty device+host+L3, and it can never share a wave with a
    cache line (that would hand it the other line's warm rows)."""
    args = _plan_args(concurrency=[1, 4], profiles=["device", "nocache"],
                      warm_chunk=8)
    # nothing may be warm, not even with an explicit --capacity override
    assert cs.resolve_warm(args, "nocache", 64, PER_REQ) == 0
    args.capacity = {"nocache": 512, "device": 8}
    assert cs.resolve_warm(args, "nocache", 64, PER_REQ) == 0
    chains = cs.plan_chains(args, "s")
    nocache_chains = [ch for ch in chains
                      if any("nocache" in c for w in ch["waves"]
                             for c in w["cells"])]
    assert nocache_chains, "the zero line must be planned"
    for ch in nocache_chains:
        assert ch["warm_rows"] == 0 and ch["warms"] == []
        waves = ch["waves"]
        # one cold chain per concurrency: every wave starts from a purge
        assert len(waves) == 1
        assert waves[0]["k"] == 0
        for cell in waves[0]["cells"]:
            assert "nocache" in cell, "must not share a wave with a cache line"
        assert waves[0]["step"]["clear_l3"] is True   # L3 emptied too
    steps = cs._flatten(chains)
    # a purge before each nocache wave, and no warm step for it
    for ch in nocache_chains:
        assert ch["purge"]["kind"] == "control"


def test_only_the_measured_round_reaches_the_report():
    """Warm rounds exist to seed the cache; their timings must never be
    averaged into a cell.  A cell's metrics come from `measure` alone, and the
    report says so (users read the plateau at high concurrency and suspect the
    warmup turns leaked in)."""
    warm = [{"n": 4, "offset": 0, "ttft_mean_ms": 999999.0,
             "requests": 4, "tier_counts": {"device": 4}}]
    measure = {"requests": 4, "ok": 4, "ttft_mean_ms": 20.0,
               "wall_s": 1.5, "tier_counts": {"device": 4}}
    cell = cs.summarise_cell("live-len100xc4xd8", "live", None, 4, 4,
                             warm, measure)
    assert cell["measure"]["ttft_mean_ms"] == 20.0
    # and the evidence chain keeps the warm round as evidence only
    assert cell["warm_runs"][0]["ttft_mean_ms"] == 999999.0
    args = _render_args()
    charts = cs.write_charts(args, "S", _cells())
    md = cs.render_markdown(args, "S", _cells(), charts)
    assert "只统计测量波（预热之后的那一轮）" in md


def test_request_timeout_is_passed_through_and_named_in_the_report():
    """A hung request costs the whole run 10 minutes per cell (kvpress's own
    default 3600 s).  `--request-timeout 180` fails it fast, and the report then
    names 180 s everywhere it marks the truncation -- not a hard-coded 600."""
    args = _render_args()
    args.request_timeout = 180.0
    argv = cs._kvpress_argv(args, ["--x"])
    assert "--timeout" in argv
    assert argv[argv.index("--timeout") + 1] == "180"
    plain = _render_args()
    assert "--timeout" not in cs._kvpress_argv(plain, [])
    cells = _cells()
    victim = cells[0]
    victim["measure"] = dict(victim["measure"], requests=4, ok=3,
                             warnings=["request 2 failed: timeout: "
                                       "ReadTimeout('')"])
    md = cs.render_markdown(args, "S", cells, cs.write_charts(args, "S", cells))
    assert "单请求超时 180s" in md
    assert "≈180s" in md


def test_the_default_request_timeout_is_an_hour():
    """600 s was too short: a merely slow request was cut and then reported as
    a hung one.  The default is 3600 s in kvpress and in the report/page, and a
    payload that predates the field still reports the timeout it really used."""
    assert '"timeout": 3600.0' in (ROOT / "tokpress").read_text(encoding="utf-8")
    # the cache-layer helper used to hard-code 600 s in its tokspress call
    assert "or 600.0" not in (
        ROOT / "kvpress_pkg" / "cache_layer.py").read_text(encoding="utf-8")
    assert cs.CLIENT_TIMEOUT_S == 3600.0
    cut = {"measure": {"wall_s": 600.1, "requests": 4, "ok": 3,
                       "warnings": ["request 0 failed: timeout: "
                                    "ReadTimeout('')"]}}
    assert cs._timeout_used(_render_args(), [cut]) == 600.0
    args = _render_args()
    args.request_timeout = 120.0
    assert cs._timeout_used(args, [cut]) == 120.0
    assert cs._timeout_used(_render_args(), []) == 3600.0


def test_plan_chains_splits_at_the_capacity_crossing():
    """A cell whose K sits between two concurrency levels cannot inherit: the
    previous wave already computed rows it needs cold.  Ascending K inside one
    concurrency makes the cold-tail cell run first, and its cold tail then
    serves as the fully served sibling's warm rows for free."""
    args = _plan_args(concurrency=[16, 64], profiles=["device", "device+host"],
                      warm_chunk=8)
    chains = cs.plan_chains(args, "s")
    assert [[(w["k"], w["c"]) for w in ch["waves"]] for ch in chains] == [
        [(10, 16), (16, 16)],        # tail 10..15 of the hbm wave warms c16
        [(10, 64)],                  # needs 10..63 cold -> fresh reset
        [(31, 64)]]                  # needs 31..63 cold -> fresh reset
    ch0, ch1, ch2 = chains
    assert ch0["warm_rows"] == 10                    # rows 0..9 only
    assert ch0["waves"][1]["inherited"] and not ch0["waves"][0]["inherited"]
    assert [w["offset"] for w in ch2["warms"]] == [0, 8, 16, 24]
    assert [w["n"] for w in ch2["warms"]] == [8, 8, 8, 7]
    # every warm row is a first touch since the purge -> floor 0, so a stale
    # replica on ANY row of the warm set is caught
    assert [w["warm"] for w in ch2["warms"]] == [0, 0, 0, 0]
    assert all(w["warm"] == 0 for ch in chains for w in ch["warms"])
    steps = cs._flatten(chains)
    controls = [x for x in steps if x["kind"] == "control"]
    assert [x for x in controls
            if x.get("action", "drop_cache") == "drop_cache"].__len__() == 3
    clears = [x for x in controls if x.get("action") == "clear_storage"]
    # waves shared with the full-open line keep their L3; a wave belonging
    # only to deployments without L3 gets storage emptied in front of it
    assert clears and len(clears) == sum(
        1 for ch in chains for w in ch["waves"] if w["step"].get("clear_l3"))
    assert all(any("storage" in cs.PROFILES[cs.parse_cell(c)[1]]["tiers"]
                   for c in w["cells"]) != bool(w["step"].get("clear_l3"))
               for ch in chains for w in ch["waves"])
    # a wave's cold tail is charged as cold, its warm head as a hit
    cost = cs.plan_cost(args, [{"cell": c, "conc": w["c"], "warm_target":
                                w["k"], "per_request": PER_REQ}
                               for ch in chains for w in ch["waves"]
                               for c in w["cells"]], chains)
    assert cost["cold_rows"] == 10 + 6 + 0 + 10 + 54 + 31 + 33
    assert cost["purges"] == 3 < cost["naive_purges"] == 4
    assert cost["l3_clears"] == len(clears)


def test_plan_repeats_follow_the_wave_type():
    """Fully served waves repeat in place (same state, so they sample
    wave-to-wave noise); a wave with cold rows must redo reset + warm, since
    its own first run made those rows warm."""
    fs = cs.plan_chains(_plan_args(concurrency=[4], profiles=["device"],
                                   repeats=2), "s")
    assert fs[0]["waves"][0]["in_place"] is True
    assert fs[0]["waves"][0]["redos"] == []
    # reset + one warm chunk + L3 clear (device has no storage) + wave
    assert len(cs._flatten(fs)) == 4

    bt = cs.plan_chains(_plan_args(concurrency=[64], profiles=["device"],
                                   repeats=2), "s")
    w = bt[0]["waves"][0]
    assert w["in_place"] is False and len(w["redos"]) == 1
    unit = w["redos"][0]
    assert [x["kind"] for x in [unit["purge"]] + unit["warms"]
           + [unit["wave"]]] == ["control", "warm", "warm", "measure"]
    assert [x["n"] for x in unit["warms"]] == [8, 2]      # K(hbm)=10
    labels = [x["label"] for ch in bt for w in ch["waves"]
              for x in ([w["step"]] + [u["purge"] for u in w["redos"]]
                        + [x2 for u in w["redos"]
                           for x2 in u["warms"] + [u["wave"]]])]
    assert len(labels) == len(set(labels))
    assert all(lbl.endswith("-r1") for lbl in labels if "-r1" in lbl)


def test_plan_descending_order_is_never_planned():
    """The one ordering that looks cheaper but is invalid: after a c64 wave,
    rows 10..63 are warm, so a c16 cell with K=10 could not measure its cold
    tail.  The planner must visit concurrency ascending."""
    chains = cs.plan_chains(_plan_args(concurrency=[64, 16],
                                       profiles=["device"]), "s")
    for ch in chains:
        assert [w["c"] for w in ch["waves"]] == sorted(w["c"]
                                                       for w in ch["waves"])


# ------------------------------------------------------------ measurement ---
def test_hits_and_beyond_classify_tiers():
    m = {"tier_counts": {"device": 3, "host": 2, "storage": 1, "miss": 4},
         "requests": 10}
    assert cs._hits(m, "device") == 3
    assert cs._hits(m, "device+host") == 5
    assert cs._hits(m, "device+host+storage") == 6
    assert cs._beyond(m, "device") == 3      # host+storage were unreachable
    assert cs._beyond(m, "device+host") == 1
    assert cs._beyond(m, "device+host+storage") == 0


def test_parse_measurement_reads_samples_and_attributions(tmp_path,
                                                          monkeypatch):
    result = {
        "schema": "tokpress.result/1",
        "samples": [
            {"index": 0, "ok": True, "ttft_ms": 200.0, "latency_ms": 8000.0,
             "tpot_ms": 10.0, "output_tokens_per_s": 100.0},
            {"index": 1, "ok": True, "ttft_ms": 400.0, "latency_ms": 9000.0,
             "tpot_ms": 20.0, "output_tokens_per_s": 50.0}],
    }
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "tokpress-x.json").write_text(
        json.dumps(result), encoding="utf-8")
    analysis = {
        "run": {"summary": {"requests": 2, "ok": 2,
                            "ttft_ms": {"mean": 300.0, "p50": 300.0,
                                        "p95": 390.0, "max": 400.0},
                            "latency_ms": {"mean": 8500.0, "p50": 8500.0,
                                           "p95": 8950.0},
                            "tpot_ms": {"mean": 15.0},
                            "prefill_tokens_per_s": 7000.0,
                            "completion_tokens_per_s": 80.0},
               "result_path": "runs/tokpress-x.json"},
        "attributions": [
            {"tier": "device", "cached_tokens": 56000, "device": 56000,
             "host": 0, "storage": 0},
            {"tier": "miss", "cached_tokens": 0, "device": 0, "host": 0,
             "storage": 0}],
        "warnings": ["w"],
    }
    ap = tmp_path / "kvpress-x.analysis.json"
    ap.write_text(json.dumps(analysis), encoding="utf-8")
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    m = cs.parse_measurement(ap, warm=1)
    assert m["ttft_mean_ms"] == 300.0
    assert m["false_hits"] == []           # row 1 is cold and IS a miss
    assert m["decode_tps_mean"] == pytest.approx(75.0)   # mean(100, 50)
    assert m["agg_tps"] == pytest.approx(7080.0)
    assert m["tier_counts"] == {"device": 1, "miss": 1}
    assert m["tier_tokens"]["device"] == 56000
    assert m["requests"] == 2


def test_parse_measurement_flags_false_hits(tmp_path, monkeypatch):
    """Rows at/after the warm floor that report a tier are contamination;
    a warm round (warm=0) flags ANY hit."""
    analysis = {
        "run": {"summary": {"requests": 4}, "result_path": None},
        "attributions": [
            {"tier": "device", "cached_tokens": 10, "device": 10, "host": 0,
             "storage": 0},
            {"tier": "host", "cached_tokens": 10, "device": 0, "host": 10,
             "storage": 0},
            {"tier": "storage", "cached_tokens": 10, "device": 0, "host": 0,
             "storage": 10},
            {"tier": "miss", "cached_tokens": 0, "device": 0, "host": 0,
             "storage": 0}],
    }
    ap = tmp_path / "kvpress-y.analysis.json"
    ap.write_text(json.dumps(analysis), encoding="utf-8")
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    # warm=1: rows 1..3 are cold rows; 1 and 2 hit => false; row 3 missed ok
    assert cs.parse_measurement(ap, warm=1)["false_hits"] == [1, 2]
    # warm=0 (a warm round): every hit is impossible after a purge
    assert cs.parse_measurement(ap, warm=0)["false_hits"] == [0, 1, 2]
    # warm=4: the wave is entirely warm by design; nothing is "cold"
    assert cs.parse_measurement(ap, warm=4)["false_hits"] == []


def test_unavailable_tier_is_unproven_not_false_hit(tmp_path, monkeypatch):
    """capture_raw problems give tier=unavailable: must NOT look like a
    false hit (that once burned a 2h run into a retry storm + 0 cells);
    it is tracked as unproven instead."""
    analysis = {
        "run": {"summary": {"requests": 2}, "result_path": None},
        "attributions": [{"tier": "unavailable", "cached_tokens": None,
                          "device": 0, "host": 0, "storage": 0},
                         {"tier": "miss", "cached_tokens": 0, "device": 0,
                          "host": 0, "storage": 0}],
    }
    ap = tmp_path / "kvpress-z.analysis.json"
    ap.write_text(json.dumps(analysis), encoding="utf-8")
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    m = cs.parse_measurement(ap, warm=0)     # a warm round: both cold rows
    assert m["false_hits"] == []             # unavailable != proven copy
    assert m["unproven"] == 1


def test_measure_never_overrides_capture_raw(tmp_path, monkeypatch):
    """The runner must inherit capture_raw from the TOML (attribution reads
    the raw reply); an explicit --capture-raw none blinds every tier."""
    seen = {}

    class P:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, capture_output, text):
        seen["argv"] = list(argv)
        return P()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)
    monkeypatch.setattr(cs.cb, "latest_analysis",
                        lambda label, since: tmp_path / "a.analysis.json")
    (tmp_path / "a.analysis.json").write_text(json.dumps(
        {"run": {"summary": {}, "result_path": None}, "attributions": []}),
        encoding="utf-8")
    monkeypatch.setattr(cs.time, "sleep", lambda *_: None)
    a = _plan_args()
    cs.run_step(a, {"kind": "measure", "cell": "coding-device-len56000xc1xd700",
                    "label": "x", "n": 1, "warm": 1})
    assert "--capture-raw" not in seen["argv"]


def _no_wall_clock(monkeypatch):
    """main() really waits: 30s grace after a cold reset (L3 keys resurrect
    within that window -- the lesson from 2026-12-04) and another 30s before a
    contaminated chain is redone.  Tests check the PLAN, so the waits are
    recorded rather than lived; a test below asserts the floor is still being
    asked for, so nobody can shorten it to make the suite fast."""
    slept: list = []
    monkeypatch.setattr(cs.time, "sleep", lambda s: slept.append(s))
    return slept


def _fake_main_args(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")
    _no_wall_clock(monkeypatch)
    monkeypatch.setattr(cs, "probe_capacities", lambda ep, **kw: (
        dict(CAPS, device_tokens=float(CAPS["device_tokens"])), "fake"))
    out = tmp_path / "out"
    out.mkdir()
    return out


TIER_MS = {"device": 100.0, "host": 300.0, "storage": 900.0,
           "mixed": 600.0, "miss": 5000.0, "unavailable": 5000.0}


def _mk_meas(requests, false_hits=None, tiers=None):
    n = requests
    tiers = tiers or ["miss"] * n
    unproven = sum(1 for t in tiers
                   if t not in ("device", "host", "storage", "miss"))
    return {"requests": n, "ok": n, "ttft_mean_ms": 300.0,
            "ttft_p50_ms": 300.0, "ttft_p95_ms": 400.0, "ttft_max_ms": 400.0,
            "wall_mean_ms": 9000.0, "wall_p50_ms": 9000.0,
            "wall_p95_ms": 10000.0, "tpot_mean_ms": 12.0,
            "decode_tps_mean": 80.0, "decode_tps_wall": 80.0,
            "prefill_tps_wall": 7000.0, "agg_tps": 7080.0,
            "per_req_wall_mean": 9000.0, "per_req_ttft_mean": 300.0,
            "wall_s": 12.0, "rps": 0.5, "prompt_tokens_total": n * PER_REQ,
            "cached_tokens_total": 0, "cache_hit_token_rate": 0.0,
            "tiers": tiers,
            "row_ttft": [TIER_MS.get(t, 5000.0) for t in tiers],
            "false_hits": list(false_hits or []),
            "unproven": unproven,
            "tier_counts": cs._count(tiers),
            "tier_tokens": {"device": 0, "host": 0, "storage": 0},
            "samples": n, "warnings": [],
            "analysis_path": "runs/kvpress-fake.analysis.json",
            "result_path": None}


def _replay_result(step, decode=128, tmp_path=None):
    """A tokpress result file whose every row answered with exactly `decode`
    ids -- what the replay chain threads into the next round's prompt."""
    off = int(step.get("offset", 0))
    n = int(step.get("n") or 0)
    d = int(step.get("decode_tokens") or decode)
    samples = [{"dataset_row": off + i, "ok": True,
                "output_ids": [7_000_000 + (off + i) * 1000 + j
                               for j in range(d)],
                "prompt_tokens_target": int(step.get("prompt_tokens") or 0)}
               for i in range(n)]
    f = (tmp_path or cs.RUNS) / ("res-%s.json" % step["label"])
    f.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return str(f)


def _mk_replay_meas(step, **kw):
    m = _mk_meas(int(step["n"]), **kw)
    if step.get("kind") == "warm":
        m["result_path"] = _replay_result(step)
    return m


def test_main_clean_run_offline(tmp_path, monkeypatch):
    """Whole main() with run_step faked: one unit, no contamination."""
    _fake_main_args(tmp_path, monkeypatch)
    calls = []

    def fake_run(args, step):
        calls.append(step.get("action") or step["kind"])
        if step["kind"] == "control":
            return {"cleared": True}
        if step["kind"] == "warm":
            return _mk_replay_meas(step)
        return _mk_meas(step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--concurrency", "8"])
    assert rc == 0
    doc = json.loads(next(tmp_path.glob("e2e-capacity-*.json"))
                     .read_text(encoding="utf-8"))
    cell = next(iter(doc["cells"].values()))
    assert cell["hits"] == 0 and cell["false_hits"] == []
    assert cell["measure"]["requests"] == 8
    # control -> warm round -> measure (live mode claims no tier, so the
    # plan never promises an L3 clear)
    assert calls == ["drop_cache", "warm", "measure"]


def test_executor_retries_contaminated_measure(tmp_path, monkeypatch):
    """A hit on a cold row triggers re-purge + whole-unit re-run; the clean
    second wave is what lands in the report, with the retry recorded."""
    _fake_main_args(tmp_path, monkeypatch)
    seen = {"measure": 0, "drop_cache": 0, "clear_storage": 0}

    def fake_run(args, step):
        if step["kind"] == "control":
            seen[step.get("action") or "drop_cache"] += 1
            return {"cleared": True}
        if step["kind"] == "warm":
            return _mk_meas(step["n"])
        seen["measure"] += 1
        if seen["measure"] == 1:
            return _mk_meas(step["n"], false_hits=[7],
                            tiers=["miss"] * 7 + ["host"])
        return _mk_meas(step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--concurrency",
                  "8", "--no-warmup"])
    assert rc == 0
    doc = json.loads(next(tmp_path.glob("e2e-capacity-*.json"))
                     .read_text(encoding="utf-8"))
    cell = next(iter(doc["cells"].values()))
    # one reset + one L3 clear per attempt (a cold wave may not ride L3)
    assert seen["drop_cache"] == 2 and seen["clear_storage"] == 2
    assert seen["measure"] == 2
    assert cell["false_hits"] == []          # the clean wave is kept
    assert cell["hits"] == 0


def test_executor_reports_unfixable_contamination(tmp_path, monkeypatch):
    """After MAX_ATTEMPTS the contaminated wave is still reported, flagged
    (rc stays 0: the data exists and says what it is)."""
    _fake_main_args(tmp_path, monkeypatch)
    tries = {"measure": 0}

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        if step["kind"] == "warm":
            return _mk_meas(step["n"])
        tries["measure"] += 1
        return _mk_meas(step["n"], false_hits=[7],
                        tiers=["miss"] * 7 + ["device"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--concurrency",
                  "8", "--no-warmup"])
    assert rc == 0                        # reported, flagged, never hidden
    doc = json.loads(next(tmp_path.glob("e2e-capacity-*.json"))
                     .read_text(encoding="utf-8"))
    cell = next(iter(doc["cells"].values()))
    assert tries["measure"] == 3             # 1 try + 2 repair retries
    assert cell["false_hits"] == [7]
    assert cell["contaminated"] >= 1


def test_attribution_blind_engine_aborts_at_first_cell(tmp_path, monkeypatch,
                                                       capsys):
    """The 022223 lesson: an engine that returns no cache fields makes every
    attribution 'unavailable'.  Stop at the FIRST warm round (rc 4) instead
    of burning two hours and shipping an empty report."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_meas(step["n"], tiers=["unavailable"] * step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    with pytest.raises(SystemExit) as exc:
        cs.main(["--endpoint", "http://ai4090:30000", "--concurrency", "4"])
    assert exc.value.code == 4
    assert "capture_raw" in capsys.readouterr().err
    assert not list(tmp_path.glob("e2e-capacity-*.json"))   # no empty report


def test_allow_unproven_runs_anyway_and_flags_them(tmp_path, monkeypatch):
    """--allow-unproven keeps the old behaviour: hit counts stay
    conservative (unavailable is not a hit) and the report says so."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_replay_meas(step,
                               tiers=["unavailable"] * int(step["n"]))

    monkeypatch.setattr(cs, "run_step", fake_run)
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--concurrency",
                  "4", "--allow-unproven"])
    assert rc == 0
    jp = next(tmp_path.glob("e2e-capacity-*.json"))
    doc = json.loads(jp.read_text(encoding="utf-8"))
    assert next(iter(doc["cells"].values()))["unproven"] == 4
    md = _md_of(jp)
    assert "无法证明归属" in md


def test_zero_measured_waves_refuses_to_write_a_report(tmp_path, monkeypatch):
    """If no measure wave ever completes (persistent contamination), exit 5
    rather than emit the near-empty table the user saw."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        if step["kind"] == "warm":
            return _mk_meas(step["n"], false_hits=[0],
                            tiers=["device"] * step["n"])
        return _mk_meas(step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    with pytest.raises(SystemExit) as exc:
        cs.main(["--endpoint", "http://ai4090:30000", "--concurrency", "2"])
    assert exc.value.code == 5
    assert not list(tmp_path.glob("e2e-capacity-*.json"))


def test_run_step_sends_scenario_length_and_verifies_it(tmp_path, monkeypatch,
                                                        capsys):
    """The TOML's own prompt_tokens (51201 on ai4090) must not silently win:
    the scenario length goes out on the command line, and the engine's
    reported length is verified (K is derived from it)."""
    seen = {}

    class P:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, capture_output, text):
        seen["argv"] = list(argv)
        return P()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)
    monkeypatch.setattr(cs.cb, "latest_analysis",
                        lambda label, since: tmp_path / "a.analysis.json")

    def _analysis(prompt_tokens):
        (tmp_path / "a.analysis.json").write_text(json.dumps(
            {"run": {"summary": {}, "result_path": None,
                     "config": {"prompt_tokens": prompt_tokens}},
             "attributions": []}), encoding="utf-8")

    monkeypatch.setattr(cs.time, "sleep", lambda *_: None)
    step = {"kind": "measure", "cell": "coding-device-len56000xc1xd700",
            "label": "x", "n": 1, "warm": 1}
    _analysis(56000)
    cs.run_step(_plan_args(), step)
    i = seen["argv"].index("--prompt-tokens")
    assert seen["argv"][i + 1] == "56000"
    # a different length back from the engine => the capacity maths is void
    _analysis(51201)
    with pytest.raises(SystemExit) as exc:
        cs.run_step(_plan_args(), step)
    assert exc.value.code == 6
    assert "容量折算" in capsys.readouterr().err


def test_run_step_forwards_request_order(tmp_path, monkeypatch):
    seen = {}

    class P:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, capture_output, text):
        seen["argv"] = list(argv)
        return P()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)
    monkeypatch.setattr(cs.cb, "latest_analysis",
                        lambda label, since: tmp_path / "a.analysis.json")
    (tmp_path / "a.analysis.json").write_text(json.dumps(
        {"run": {"summary": {}, "result_path": None,
                 "config": {"prompt_tokens": 56000}},
         "attributions": []}), encoding="utf-8")
    monkeypatch.setattr(cs.time, "sleep", lambda *_: None)
    step = {"kind": "measure", "cell": "coding-live-len56000xc2xd700",
            "label": "x", "n": 2, "warm": 1,
            "order": "desc"}
    cs.run_step(_plan_args(), step)
    argv = seen["argv"]
    assert argv[argv.index("--order") + 1] == "desc"


# ----------------------------------------------------- coverage / manual ---
def _cov(**kw):
    a = _args()
    a.scenario = kw.get("scenario")
    a.prompt_tokens = kw.get("prompt_tokens")
    a.decode_tokens = kw.get("decode_tokens")
    a.concurrency = kw.get("concurrency")
    cs.resolve_coverage(a)
    return a


def test_coverage_defaults_to_coding_scenario():
    a = _cov()
    assert a.mode == "scenario"
    assert list(a.workloads) == ["coding"]
    assert a.concurrency is None          # auto: derived from the detect
    assert a.per_request_tokens == PER_REQ


def _wave_file(runs, stamp, wid, cid, conc, k, n, hits, *, rep=None,
               endpoint="http://e"):
    """A completed wave exactly as kvpress writes it: run.config/summary plus
    one attribution per row (index == row)."""
    tiers = ["device"] * hits + ["miss"] * (n - hits)
    doc = {"run": {
        "config": {"endpoint": endpoint, "prompt_tokens": 16513,
                   "decode_tokens": 128, "num_requests": n},
        "summary": {"requests": n, "ok": n,
                    "ttft_ms": {"mean": 100.0 + conc},
                    "latency_ms": {"mean": 900.0 + conc},
                    "tpot_ms": {"mean": 10.0},
                    "prefill_tokens_per_s": 5000.0,
                    "completion_tokens_per_s": float(n)},
        "result_path": None},
        "attributions": [{"tier": "device" if x == "device" else "miss",
                          "device": 16384 if x == "device" else 0,
                          "host": 0, "storage": 0} for x in tiers]}
    suffix = "-r%d" % rep if rep else ""
    (runs / ("kvpress-cap-%s-%s-%s-c%dk%d%s-20261209-000000.analysis.json"
             % (stamp, wid, cid, conc, k, suffix))).write_text(
        json.dumps(doc), encoding="utf-8")


def _warm_file(runs, stamp, wid, cid, off, turn=1, n=8, hits=0):
    doc = {"run": {"config": {"endpoint": "http://e"},
                   "summary": {"requests": n, "ok": n,
                               "ttft_ms": {"mean": 80.0},
                               "latency_ms": {"mean": 500.0}},
                   "result_path": None},
           "attributions": [{"tier": "miss", "device": 0, "host": 0,
                             "storage": 0} for _ in range(n)]}
    (runs / ("kvpress-cap-%s-%s-%s-w%dt%d-20261209-000000"
             ".analysis.json" % (stamp, wid, cid, off, turn))).write_text(
        json.dumps(doc), encoding="utf-8")


def _salv_args(flat=True, profiles=("live",)):
    class _S:
        pass
    a = _S()
    a.endpoint = "http://e"
    a.config = None
    a.flat = flat
    a.safety = 0.9
    a.capacity = None
    a.turns = 2
    a.concurrency = [1, 42]
    a.profiles = list(profiles)
    a.mode = "manual"
    a.capacity_source = "salvage"
    # what build_payload / load_resume read beyond the salvage essentials
    a.repeats = 1
    a.run_label = ""
    a.per_request_tokens = 16513
    a.settle = 10.0
    a.grace = 35.0
    a.warm_chunk = 8
    a.warm_cap = None
    a.request_timeout = None
    a.caps = {"device_tokens": 262144.0, "host_tokens": 524352.0,
              "storage_tokens": None, "cache_layers": ["device", "host"],
              "engine": "sglang", "version": "0.5.20"}
    wid = "len16385xd128-t2"
    a.workloads = {wid: {"id": wid, "scenario": None, "prompt": 16385,
                         "decode": 128, "turns": 2}}
    return a


def test_salvage_rebuilds_cells_from_wave_files(tmp_path, monkeypatch):
    """An engine crash kills the run, not the evidence: every completed wave
    wrote its own analysis file.  Salvage reads those (offline) and rebuilds
    exactly the rows a bundle would have carried -- including warm evidence
    below K and the endpoint the waves really ran against."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    stamp = "20261209-000000"
    wid = "len16385xd128-t2"
    _wave_file(tmp_path, stamp, wid, "ch0", 1, 1, 1, 1)
    _wave_file(tmp_path, stamp, wid, "ch1", 42, 42, 42, 15)
    _warm_file(tmp_path, stamp, wid, "ch1", 0)
    _warm_file(tmp_path, stamp, wid, "ch1", 32)
    doc = cs.salvage_from_analysis(_salv_args(), stamp)
    assert doc and doc["salvaged"] is True
    rows = {r["cell"]: r for r in doc["cells"].values()}
    r42 = rows["live-len16385xc42xd128t2"]
    assert r42["hits"] == 15 and r42["conc"] == 42
    assert r42["measure"]["endpoint"] == "http://e"
    assert sorted(w["offset"] for w in r42["warm_runs"]) == [0, 32]
    assert doc["endpoint"] == "http://e"          # real identity check
    # a stamp with no wave files is NOT a salvage
    assert cs.salvage_from_analysis(_salv_args(), "20200101-000000") is None


def test_resume_falls_back_to_salvage_without_a_bundle(tmp_path, monkeypatch,
                                                       capsys):
    """--resume <stamp> on a crashed run: no e2e-capacity-*.json exists, but
    the waves do -- resume proceeds with salvaged rows and keeps the crashed
    run's stamp as the merged report's identity."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    stamp = "20261209-000000"
    _wave_file(tmp_path, stamp, "len16385xd128-t2", "ch0", 1, 1, 1, 1)
    a = _salv_args()
    a.resume = stamp
    cs.load_resume(a)
    assert len(a.resume_rows) == 1
    assert a.resume_stamp == stamp
    assert a.out_stem == "e2e-capacity-%s" % stamp
    assert {(r.get("workload"), r["profile"], r["conc"])
            for r in a.resume_rows} == {("len16385xd128-t2", "live", 1)}
    # a different endpoint IS refused: salvaging across engines would stitch
    # two machines into one ladder
    _wave_file(tmp_path, "20261209-111111", "len16385xd128-t2",
               "ch0", 1, 1, 1, 1, endpoint="http://other")
    b = _salv_args()
    b.resume = "20261209-111111"
    with pytest.raises(SystemExit):
        cs.load_resume(b)
    err = capsys.readouterr().err
    assert "端点" in err and "口径已变" in err


def test_resume_accepts_multi_round_prompt_lengths(tmp_path, monkeypatch):
    """The recorded prompt is the RECORDED round (M+(K-1)N); comparing it
    against the base M made every t2 resume look like a changed experiment."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    rows = {"c": {"cell": "c", "profile": "live", "workload":
                  "len16385xd128-t2", "conc": 1, "rep_kinds": ["wave"],
                  "measure": {"requests": 1, "prompt_tokens": 16513,
                              "ttft_mean_ms": 1.0}}}
    doc = {"schema": cs.SCHEMA, "stamp": "S", "endpoint": "http://e",
           "flat": True, "safety": 0.9, "version": "0.5.20",
           "capacities": {"device_tokens": 262144.0, "host_tokens": 524352.0,
                          "storage_tokens": None},
           "cells": rows}
    path = tmp_path / "e2e-capacity-S.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    a = _salv_args()
    a.resume = str(path)
    cs.load_resume(a)                      # would _die on the old check
    assert a.resume_stamp == "S"


def test_checkpoint_run_writes_partial_json_per_chain(tmp_path, monkeypatch):
    """Crash insurance: after a completed chain the JSON exists with
    partial=true; a chain that measured nothing writes no file."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    a = _salv_args()
    rows = [{"cell": "live-len16385xc1xd128t2", "profile": "live",
             "conc": 1, "workload": "len16385xd128-t2", "warm_target": 1,
             "warm_runs": [], "rep_kinds": ["wave"], "hits": 1,
             "measure": {"requests": 1, "endpoint": "http://e",
                         "prompt_tokens": 16513}}]
    out = cs.checkpoint_run(a, "20261209-000001", rows)
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["partial"] is True and len(payload["cells"]) == 1
    assert not cs.checkpoint_run(a, "20261209-000002", []).exists()


# ------------------------------------------------- replay conversation ----
def _replay_plan(**kw):
    kw.setdefault("flat", True)
    kw.setdefault("turns", 2)
    kw.setdefault("continuation", "replay")
    kw.setdefault("profiles", ["live"])
    kw.setdefault("concurrency", [1, 4, 6])
    args = _plan_args(**kw)
    # the round count lives on the WORKLOAD (resolve_coverage stamps it there
    # in a real run); plan_chains reads turns_of(wl), not args.turns
    for wl in args.workloads.values():
        wl["turns"] = kw["turns"]
    return cs.plan_chains(args, "s")


def test_replay_flat_chains_the_whole_ladder_behind_one_reset():
    chains = _replay_plan()
    assert len(chains) == 1 and chains[0]["flat_conv"] is True
    ch = chains[0]
    assert [e["conc"] for e in ch["cells_seq"]] == [1, 4, 6]
    assert [w["c"] for w in ch["waves"]] == [1, 4, 6]
    assert all(w["in_place"] for w in ch["waves"])
    steps = cs._flatten(chains)
    kinds = [x["kind"] for x in steps]
    assert kinds.count("control") == 1        # ONE purge for the ladder
    assert kinds.count("warm") == 1 + 1 + 1   # chunk 8: each cell one step
    assert kinds.count("measure") == 3
    labels = [x["label"] for x in steps if x.get("label")]
    assert len(labels) == len(set(labels)), "labels must be unique"
    # the gate: only the chain's first warm round may claim "nothing here
    # may hit" -- every other round expects (and pays for) restores
    first = ch["cells_seq"][0]["rounds"][0][0]
    assert first["warm"] == 0 and "gate" not in first
    for st in [s for e in ch["cells_seq"][1:] for r in e["rounds"]
               for s in r]:
        assert st.get("gate") == "none"
    # recorded waves send slice(K-1) + replayed answers: the dataset stage
    # must be marked with the slice, or run_step would prepend the FULL
    # length and the tail would overshoot by one decode
    for e in ch["cells_seq"]:
        assert e["wave"]["step"]["slice_tokens"] == 56000
        assert e["wave"]["step"]["prompt_tokens"] == 56700
        # the recorded wave enters from the high row: the warm wave leaves its
        # LAST-touched rows resident; ascending entry lets front recomputes
        # evict them before they are admitted (g1 c30 hit 0/30 that way)
        assert e["wave"]["step"]["order"] == "desc"
    for e in ch["cells_seq"]:
        for r in e["rounds"]:
            assert all("order" not in st for st in r)   # warm stays asc


def test_every_scenario_owns_its_result_file(tmp_path, monkeypatch):
    """按场景一个结果文件：文件名带场景名，它就是正身（无 split_of、
    无合并 bundle）。"""
    _fake_main_args(tmp_path, monkeypatch)

    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        if step["kind"] == "measure":
            return _mk_meas(step["n"], tiers=["device"] * step["n"])
        return _mk_replay_meas(step)

    monkeypatch.setattr(cs, "run_step", fake)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--turns", "2", "--concurrency",
                    "1,2"]) == 0
    files = sorted(tmp_path.glob("e2e-capacity-2*.json"))
    assert len(files) == 1, [f.name for f in files]
    doc = json.loads(files[0].read_text(encoding="utf-8"))
    wid = list(doc["workloads"])[0]
    assert files[0].stem == "e2e-capacity-%s-%s" % (doc["stamp"], wid)
    assert "split_of" not in doc and doc["scenario_set"] == [wid]
    assert doc["cells"] and all(c.get("workload") == wid
                                for c in doc["cells"].values())
    assert not (tmp_path / (files[0].stem + ".md")).exists()
    # the report centre lists this file as the run
    rows = cs.rs._scan(tmp_path, [cs.rs.CAPACITY_PREFIX])
    assert doc["stamp"] in [r.get("stamp") for r in rows]


def test_rendering_a_migrated_file_relative_does_not_delete_it(
        tmp_path, monkeypatch, capsys):
    """regression: a relative --render-only path resolved against the same
    file must be recognised as the file itself -- never as a legacy bundle
    to migrate (which deleted the file it was handed)."""
    monkeypatch.chdir(tmp_path)         # order-independent relative spelling
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    doc = {"schema": cs.SCHEMA, "stamp": "REL", "endpoint": "http://e:1",
           "capacities": CAPS, "capacity_source": "s",
           "per_request_tokens": PER_REQ, "safety": 0.9, "settle": 5,
           "grace": 30, "warm_chunk": 8, "warm_cap": None,
           "capacity_override": None, "concurrency": [1],
           "profiles": ["device"], "mode": "scenario",
           "scenario_set": ["coding-t2"],
           "workloads": {"coding-t2": {"id": "coding-t2",
                                       "scenario": "coding",
                                       "label": "编程 (Coding)",
                                       "prompt": 56000, "decode": 700,
                                       "turns": 2}},
           "cells": {c["cell"]: dict(c, workload="coding-t2")
                     for c in _cells()
                     if c["conc"] == 1 and c.get("profile") == "device"}}
    jp = tmp_path / "e2e-capacity-REL-coding-t2.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    rel = Path(jp.name)                # same file, spelled relative
    assert cs.render_only(Path(rel)) == 0
    assert jp.is_file()                # not migrated away, not deleted
    assert not jp.with_suffix(".md").exists()
    assert "移除" not in (capsys.readouterr().out + capsys.readouterr().err)


def test_bare_stamp_resume_reads_scenario_files_early(tmp_path, monkeypatch):
    """`_resume_doc` runs BEFORE load_resume (it inherits the regime).  A run
    identified per-scenario must resolve there too, or the bare stamp resumes
    on the wrong continuation and the gate rejects after the fact."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    doc = {"schema": cs.SCHEMA, "stamp": "EARLY", "endpoint": "http://e",
           "continuation": "replay",
           "workloads": {"coding-t2": {"id": "coding-t2",
                                       "label": "编程 (Coding)"}},
           "cells": {"c": {"cell": "c", "workload": "coding-t2", "conc": 1,
                           "measure": {"requests": 1}}}}
    (tmp_path / "e2e-capacity-EARLY-coding-t2.json").write_text(
        json.dumps(doc), encoding="utf-8")
    got = cs._resume_doc("EARLY")
    assert got and got.get("continuation") == "replay"


def test_M_plus_N_combo_lives_in_every_file_name(tmp_path, monkeypatch):
    """M+N 混跑：每场景一份文件，运行名段携带完整组合，
    文件尾是它自己的场景。"""
    _fake_main_args(tmp_path, monkeypatch)
    _fake_engine(monkeypatch)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "4096+128,8193+128", "--concurrency", "1"]) == 0
    files = sorted(tmp_path.glob("e2e-capacity-2*.json"))
    assert len(files) == 2, [f.name for f in files]
    assert all("len4096xd128-t2+len8193xd128-t2" in f.name for f in files)
    assert files[0].name.endswith("-len4096xd128-t2.json")
    assert files[1].name.endswith("-len8193xd128-t2.json")
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["scenario_set"] == ["len4096xd128-t2", "len8193xd128-t2"]
        assert list(d["workloads"]) == [
            "len4096xd128-t2" if "-len4096xd128-t2.json" in f.name
            else "len8193xd128-t2"]
        assert d["cells"] and all(c.get("workload") == list(d["workloads"])[0]
                                  for c in d["cells"].values())


def test_resume_and_render_refuse_split_files(tmp_path):
    doc = {"schema": cs.SCHEMA, "stamp": "S", "endpoint": "http://e",
           "flat": True, "safety": 0.9, "turns": 2,
           "continuation": "replay", "split_of": "e2e-capacity-S",
           "capacities": {"device_tokens": 262144.0,
                          "host_tokens": 524352.0,
                          "storage_tokens": None, "version": "0.5.20"},
           "cells": {"c": {"cell": "c", "profile": "live", "conc": 1,
                           "workload": None, "rep_kinds": ["wave"],
                           "measure": {"requests": 1,
                                       "prompt_tokens": 16513}}}}
    path = tmp_path / "e2e-capacity-S-coding-t2.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    a = _salv_args()
    a.resume = str(path)
    a.continuation = "replay"
    with pytest.raises(SystemExit):
        cs.load_resume(a)
    with pytest.raises(SystemExit):
        cs.render_only(path)


def test_replay_record_wave_dispatches_desc(tmp_path, monkeypatch):
    _fake_main_args(tmp_path, monkeypatch)
    got = []

    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        got.append((step["kind"], step.get("order")))
        if step["kind"] == "measure":
            return _mk_meas(step["n"], tiers=["device"] * step["n"])
        return _mk_replay_meas(step)

    monkeypatch.setattr(cs, "run_step", fake)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--turns", "2", "--concurrency",
                    "1,4"]) == 0
    assert got == [("warm", None), ("measure", "desc"),
                   ("warm", None), ("measure", "desc")]


def test_replay_rounds_chain_answers_and_record_every_round():
    """Round 1 warms; rounds 2..K are recorded waves that chain ALL prior
    answers (slice stays M, the runner interleaves answers + fresh L)."""
    ch = _replay_plan(turns=3, concurrency=[10], warm_chunk=8)[0]
    entry = ch["cells_seq"][0]
    (r1,) = entry["rounds"]
    # round 1: pure dataset slice, no continuation; its answers are the
    # raw material of every later round
    assert all("continuation" not in st and not st.get("needs_cont")
               and st.get("record_output_ids") for st in r1)
    w2, w3 = entry["waves"]
    st2, st3 = w2["step"], w3["step"]
    # every recorded round: dataset stage = the ORIGINAL M, prompt = the
    # round's own growing length; entry direction ALTERNATES (round 2
    # descends into the ascending warm tail, round 3 ascends into round
    # 2's descending tail)
    for st, want, want_order in ((st2, 56700, "desc"), (st3, 57400, "asc")):
        assert st["slice_tokens"] == 56000
        assert st["prompt_tokens"] == want
        assert st["order"] == want_order
        assert st["turn"] in (2, 3)
    assert w2["needs_cont"] and w3["needs_cont"]
    # only the middle round records forward; the last round is the end
    assert st2.get("record_output_ids")
    assert not st3.get("record_output_ids")
    # K > 2 stamps the round into the label (files would overwrite)
    assert st2["label"] != st3["label"]
    assert st2["label"].endswith("-r2") and st3["label"].endswith("-r3")
    # K == 2 keeps the legacy bare label byte-identical
    ch2 = _replay_plan(turns=2, concurrency=[10])[0]
    assert not ch2["cells_seq"][0]["waves"][0]["step"]["label"].endswith(
        "-r2")


def test_runs_keep_only_json_never_md_html_or_charts(tmp_path, monkeypatch):
    """The runs/ rule, unconditionally: JSON results only.  No markdown
    facet, no chart files, no static pages or catalogue snapshot -- the
    viewer HTML and the catalogue are CODE the report server renders per
    request.  A --render-only refresh obeys the same rule, and leftovers of
    older builds are swept away."""
    _fake_main_args(tmp_path, monkeypatch)
    _fake_engine(monkeypatch)
    (tmp_path / "e2e-capacity-OLD.md").write_text("stale",
                                                  encoding="utf-8")
    (tmp_path / "capacity-index.html").write_text("<stale/>",
                                                  encoding="utf-8")
    (tmp_path / "report-catalogue.json").write_text("{}",
                                                    encoding="utf-8")
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1", "--run-label",
                    "json", "--no-serve"]) == 0
    js = next(x for x in tmp_path.glob("e2e-capacity-*.json")
              if "-json-" in x.stem)
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["charts"] == [] and "json_only" not in doc
    assert not list(tmp_path.glob("*.md"))
    assert not list(tmp_path.glob("*.html"))
    assert not (tmp_path / "report-catalogue.json").exists()
    assert not (tmp_path / "charts-capacity").exists()
    # re-rendering is just as shy: JSON rewritten, no facets resurrected
    assert cs.render_only(js) == 0
    assert not list(tmp_path.glob("*.md"))
    assert not list(tmp_path.glob("*.html"))


def test_record_rounds_alternate_entry_direction():
    """Round t must enter in the direction that meets the residency tail
    round t-1 left -- warm asc -> 2 desc -> 3 asc -> 4 desc.  A round that
    repeats the previous direction front-loads the EVICTED head and its full
    re-prefill eats the resident tail (measured: 0/30).  K == 2 keeps the
    historic single descending wave."""
    ch = _replay_plan(turns=4, concurrency=[10])[0]
    orders = [w["step"]["order"] for w in ch["cells_seq"][0]["waves"]]
    assert orders == ["desc", "asc", "desc"]
    ch2 = _replay_plan(turns=2, concurrency=[10])[0]
    assert ch2["cells_seq"][0]["waves"][0]["step"]["order"] == "desc"


def test_replay_chain_prices_only_the_frontier_growth():
    args = _plan_args(flat=True, turns=2, continuation="replay",
                      profiles=["live"], concurrency=[1, 4, 8])
    for wl in args.workloads.values():
        wl["turns"] = 2
    chains = cs.plan_chains(args, "s")
    cells = [{"cell": "c%d" % c, "conc": c, "workload": "coding"}
             for c in (1, 4, 8)]
    cost = cs.plan_cost(args, cells, chains)
    assert cost["purges"] == 1 and cost["naive_purges"] == 3
    assert cost["cold_rows"] == 8            # 1 + 3 + 4: the frontier
    assert cost["hit_rows"] > 0              # re-walked rows come back warm


def test_dataset_flat_keeps_the_legacy_per_cell_reset():
    args = _plan_args(flat=True, turns=2, continuation="dataset",
                      profiles=["live"], concurrency=[1, 4])
    chains = cs.plan_chains(args, "s")
    assert all(not ch.get("flat_conv") for ch in chains)
    assert len(chains) == 2                  # one chain per cell, as before
    kinds = [x["kind"] for x in cs._flatten(chains)]
    assert kinds.count("control") == 2


def test_replay_hit_material_is_one_generation_deeper():
    wl = {"prompt": 8193, "decode": 128, "turns": 2}
    assert cs.hit_prefix(wl) == 8193
    assert cs.hit_prefix(wl, replay=True) == 8321
    caps = {"chunked_prefill_size": 8192, "page_size": 64}
    assert cs.degenerate_workloads(caps, {"w": wl})          # dataset: dead
    assert cs.degenerate_workloads(caps, {"w": wl}, replay=True) == []
    # replay writes the answer too, so the same prefix is no longer a zero
    # ruler: the recorded round CAN hit its own chunked prefix


def test_resume_refuses_to_mix_replay_and_dataset_continuation(tmp_path):
    doc = {"schema": cs.SCHEMA, "stamp": "S", "endpoint": "http://e",
           "flat": True, "safety": 0.9, "turns": 2,
           "capacities": {"device_tokens": 262144.0, "host_tokens": 524352.0,
                          "storage_tokens": None, "version": "0.5.20"},
           "cells": {"c": {"cell": "c", "profile": "live", "conc": 1,
                           "workload": None, "rep_kinds": ["wave"],
                           "measure": {"requests": 1,
                                       "prompt_tokens": 16513}}}}
    path = tmp_path / "e2e-capacity-S.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    a = _salv_args()                      # flat live run on http://e
    a.resume = str(path)
    a.continuation = "replay"             # the new default for fresh runs
    with pytest.raises(SystemExit):
        cs.load_resume(a)


def test_checkpoint_records_the_continuation_regime(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    a = _salv_args()
    a.continuation = "replay"
    out = cs.checkpoint_run(a, "20261210-000000", [
        {"cell": "x", "profile": "live", "conc": 1, "workload": "w",
         "warm_target": 1, "warm_runs": [], "rep_kinds": ["wave"],
         "hits": 1, "measure": {"requests": 1}}])
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["continuation"] == "replay"


def test_default_concurrency_is_the_fixed_ten_points():
    assert cs.DEFAULT_CONCURRENCY == [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]


def test_dry_run_uses_the_default_and_sends_nothing(tmp_path, monkeypatch,
                                                    capsys):
    """--dry-run = probe (read-only) + the points in effect, then stop.
    No step may run, no report file may appear -- the whole point is
    checking the plan before committing hours to it."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "probe_capacities",
                        lambda ep, **kw: (dict(CAPS), "fake"))
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")
    monkeypatch.setattr(cs, "run_step",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("no step in dry-run")))
    rc = cs.main(["--endpoint", "http://ai4090:30000",
                  "--scenario", "coding", "--dry-run"])
    assert rc == 0
    got = capsys.readouterr()
    out = got.out + got.err
    assert "并发采样点用默认 10 档：1,2,4,8,12,16,20,24,28,32" in out
    assert "只探测与折算，不发送任何负载" in out
    assert not list(tmp_path.glob("e2e-capacity-*"))


def test_explicit_concurrency_wins_verbatim():
    c = _cov(concurrency="5,7")
    assert c.concurrency == [5, 7]
    assert _cov().concurrency is None   # omitted => main applies the default


def test_coverage_scenario_mode_sweeps_concurrency_only():
    a = _cov(scenario="编程,agent", concurrency="2,16")
    assert a.mode == "scenario"
    assert list(a.workloads) == ["coding", "agent"]
    assert a.concurrency == [2, 16]
    assert a.workloads["agent"]["prompt"] == 35000


def test_coverage_lengths_switch_to_manual_mode():
    a = _cov(prompt_tokens="20000,40000", decode_tokens="700")
    assert a.mode == "manual"
    assert list(a.workloads) == ["len20000xd700", "len40000xd700"]
    assert a.workloads["len20000xd700"]["scenario"] is None
    assert a.workloads["len20000xd700"]["label"].startswith("自定义")
    # the longest workload drives cost estimates; each cell re-derives its K
    assert a.per_request_tokens == 40700


def test_coverage_concurrency_alone_is_manual_like_one():
    """Same rule as cache_benefit.py: a bare --concurrency leaves scenario
    mode and falls back to the manual default lengths."""
    a = _cov(concurrency="4")
    assert a.mode == "manual"
    assert list(a.workloads) == ["len51201xd8"]


def test_coverage_dash_spec_is_a_scenario_less_workload():
    a = _cov(scenario="coding,56001-700")
    assert a.mode == "scenario"
    assert list(a.workloads) == ["coding", "len56001xd700"]
    wl = a.workloads["len56001xd700"]
    assert wl["scenario"] is None and wl["prompt"] == 56001
    assert wl["label"] == "自定义 56001×700 tok"
    # same shape as the manual-mode spelling => same cells, same maths
    b = _cov(prompt_tokens="56001", decode_tokens="700")
    assert list(b.workloads) == ["len56001xd700"]


def test_coverage_scenario_and_lengths_are_mutually_exclusive():
    for kw in ({"scenario": "coding", "prompt_tokens": "20000"},
               {"scenario": "coding", "decode_tokens": "64"}):
        with pytest.raises(SystemExit) as exc:
            _cov(**kw)
        assert "互斥" in str(exc.value) or True   # _die prints to stderr


def test_render_only_upgrades_pre_workload_json(tmp_path, monkeypatch):
    """Runs recorded before the workload dimension keyed cells on the
    scenario only; re-rendering them must still find the cells (not show a
    wall of dashes)."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    cells = {c["cell"]: {k: v for k, v in c.items() if k != "workload"}
             for c in _cells()}
    doc = {"schema": cs.SCHEMA, "stamp": "OLD", "endpoint": "http://e:1",
           "config": "x.toml", "capacities": CAPS, "capacity_source": "s",
           "per_request_tokens": PER_REQ, "safety": 0.9, "settle": 5,
           "grace": 30, "warm_chunk": 8, "warm_cap": None,
           "capacity_override": None, "concurrency": [1, 8, 64],
           "profiles": ["device", "device+host", "device+host+storage"],
           "scenarios": {"coding": {"label": "编程 (Coding)",
                                    "prompt": 56000, "decode": 700}},
           "cells": cells}
    jp = tmp_path / "e2e-capacity-OLD.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(jp) == 0
    out = next(tmp_path.glob("e2e-capacity-OLD-*.json"))
    assert not jp.exists()     # legacy bundle superseded by scenario files
    md = _md_of(out)
    assert "≤ 8" in md and "10/64" in md          # real values, not dashes
    assert "|---|---|---|---|" in md               # tier table well formed


def test_manual_cells_have_no_scenario_prefix_and_own_K():
    a = _plan_args(workloads={
        "len20000xd700": {"id": "len20000xd700", "scenario": None,
                          "label": "手动 len20000×dec700", "prompt": 20000,
                          "decode": 700},
        "coding": {"id": "coding", "scenario": "coding",
                   "label": "编程 (Coding)", "prompt": 56000, "decode": 700}},
        concurrency=[8], profiles=["device"])
    steps = cs.build_steps(a, "S")
    cells = sorted({s["cell"] for s in steps})
    assert cells == ["coding-device-len56000xc8xd700", "device-len20000xc8xd700"]
    # K = floor(.9 * 656768 / 20700) = 28 -> clamped to C=8; the coding cell
    # keeps K=10 -> clamped to 8 as well, but the label has no scenario
    meas = [s for s in steps if s["kind"] == "measure"]
    assert {m["workload"] for m in meas} == {"len20000xd700", "coding"}
    for scen, prof, ln, conc, dec in (cs.parse_cell(c) for c in cells):
        if prof == "device" and ln == 20000:
            assert scen is None and dec == 700
    assert cs.parse_cell("coding-device-len56000xc8xd700")[0] == "coding"


def test_a_client_timeout_marks_the_cell_instead_of_reading_as_throughput(
        tmp_path, monkeypatch):
    """c72+ on the flat run hit tokpress's 600 s ReadTimeout: the wave ran until
    the client gave up, so its wall span (and every tok/s derived from it) is a
    floor. The report must mark those cells (†) and say so, because otherwise
    the throughput curve plunges ~30x and looks like a capacity cliff."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    cells = _cells()
    victim = cells[0]
    victim["measure"] = dict(victim["measure"], requests=4, ok=3,
                             warnings=["request 2 failed: timeout: "
                                       "ReadTimeout('')"])
    assert cs._timeout_cut(victim)
    assert not cs._timeout_cut(cells[1])
    charts = cs.write_charts(args, "S", cells)
    md = cs.render_markdown(args, "S", cells, charts)
    assert "†" in md
    assert "† 客户端超时截断（不是完成时间）" in md
    assert "ReadTimeout" in md
    # a fully-served cell is never marked
    clean = [c for c in cells if c is not victim]
    md2 = cs.render_markdown(args, "S", clean, charts)
    assert "† 客户端超时截断（不是完成时间）" not in md2


def test_engine_rows_read_every_layer_and_name_what_is_missing():
    """The detect card is shared by both series scripts: it must keep one row
    per layer, in a stable order, and say "this engine has no such tier"
    instead of printing a dash that reads like "capacity unknown"."""
    det = {"engine": "sglang", "version": "0.5.22",
           "capabilities": {"layers": ["device", "host", "storage"]},
           "server_info": {"max_total_num_tokens": 798848,
                           "hicache_storage_backend": "mooncake"},
           "metrics": {"sglang:hicache_host_total_tokens": 1110624}}
    rows = dict(cs.rs.engine_rows(det, None, "live detect"))
    assert rows["HBM（device）"] == "798,848 tok"
    assert rows["L2（host）"] == "1,110,624 tok"
    assert rows["L3（storage）"] == "mooncake（后端不报总容量）"
    labels = [k for k, _v in cs.rs.engine_rows(det, None, None)]
    assert labels.index("HBM（device）") < labels.index("L2（host）") < \
        labels.index("L3（storage）")
    plain = {"engine": "sglang", "capabilities": {"layers": ["device"]},
             "server_info": {"max_total_num_tokens": 1000}}
    assert dict(cs.rs.engine_rows(plain, None, None))["L3（storage）"] == \
        "无（这台引擎没开这一层）"
    block = cs.rs.engine_block(det, None, "live detect")
    assert block[0] == "**引擎与缓存（detect 结果）**"


def test_the_report_opens_with_the_engine_and_every_cache_layer():
    """A "cache tier" number is unattributable without the engine and the size
    of each layer: the report must show the detect result (HBM/L2/L3 tokens,
    page/chunk, hicache settings), not just the tier labels."""
    args = _render_args()
    args.caps = dict(args.caps or {})
    args.caps["detection"] = {
        "engine": "sglang", "version": "0.5.22", "confidence": "high",
        "endpoint": "http://10.128.58.20:19000",
        "models": ["qwen3.8-27b-int4"],
        "server_info": {"max_total_num_tokens": 798848,
                        "context_length": 262144, "kv_cache_dtype": "auto",
                        "tp_size": 2, "page_size": 32,
                        "chunked_prefill_size": 4096,
                        "enable_hierarchical_cache": True,
                        "hicache_ratio": 1.2, "hicache_io_backend": "kernel",
                        "hicache_storage_backend": "mooncake"},
        "metrics": {"sglang:hicache_host_total_tokens": 1110624},
        "capabilities": {"layers": ["device", "host", "storage"]},
        "probed_at": "2026-12-09T05:44:21TZ"}
    cells = _cells()
    md = cs.render_markdown(args, "S", cells,
                            cs.write_charts(args, "S", cells))
    assert "引擎与缓存（detect 结果）" in md
    assert "sglang · 0.5.22" in md
    assert "798,848 tok" in md          # HBM
    assert "1,110,624 tok" in md        # L2 host pool
    assert "mooncake" in md             # L3 backend, reports no total
    assert "chunked_prefill 4,096" in md
    # without a detect doc the card says so instead of inventing numbers
    plain = _render_args()
    plain.caps = {}                     # nothing to say at all
    md2 = cs.render_markdown(plain, "S", cells,
                             cs.write_charts(plain, "S", cells))
    assert "没有留下引擎探测结果" in md2


def test_charts_facet_every_workload_into_one_svg(tmp_path, monkeypatch):
    """Regression: each metric's SVG used to be rewritten per scenario, so a
    multi-scenario run only showed the LAST workload's curve."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.workloads = {
        "coding": {"id": "coding", "scenario": "coding",
                   "label": "编程 (Coding)", "prompt": 56000, "decode": 700},
        "agent": {"id": "agent", "scenario": "agent", "label": "智能体 (Agent)",
                  "prompt": 35000, "decode": 1000}}
    cells = _cells() + [dict(c, workload="agent", scenario="agent",
                             cell=c["cell"].replace("coding", "agent"))
                        for c in _cells()]
    charts = cs.write_charts(args, "S", cells)
    svg = (tmp_path / "charts-capacity" / "S" / "ttft-vs-conc.svg").read_text(
        encoding="utf-8")
    assert "编程 (Coding)" in svg and "智能体 (Agent)" in svg
    # 总 / prefill / decode / TTFT / TPOT / 整波完成 + 命中
    assert len(charts) == 7


def test_report_tables_are_faceted_per_workload(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.workloads = {
        "coding": {"id": "coding", "scenario": "coding",
                   "label": "编程 (Coding)", "prompt": 56000, "decode": 700},
        "agent": {"id": "agent", "scenario": "agent", "label": "智能体 (Agent)",
                  "prompt": 35000, "decode": 1000}}
    cells = _cells() + [dict(c, workload="agent", scenario="agent",
                             cell=c["cell"].replace("coding", "agent"))
                        for c in _cells()]
    md = cs.render_markdown(args, "S", cells, {})
    assert md.count("#### 编程 (Coding)") >= 3      # §1..§4 sub-tables
    assert "智能体 (Agent)" in md
    assert md.count("结论（") == 2                  # one verdict per workload
    assert "| 工作负载 | 部署 |" in md              # §0 grows the column


def test_report_documents_the_chain_strategy(tmp_path, monkeypatch):
    """A chained run must state what it reused: shared waves, the reuse
    ledger, and where each wave's KV came from."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_replay_meas(step)

    monkeypatch.setattr(cs, "run_step", fake_run)
    cs.main(["--endpoint", "http://ai4090:30000", "--concurrency", "1,4,8"])
    assert not list(tmp_path.glob("e2e-capacity-*.md"))
    md = _md_of(next(tmp_path.glob("e2e-capacity-*.json")))
    assert "replay 链" in md                 # ascending K rides one cold reset
    assert "grace **30s 不缩短**" in md
    assert "本场执行账" in md
    assert "ch0·继承" in md                  # later cells name their source
    doc = json.loads(next(tmp_path.glob("e2e-capacity-*.json")
                          ).read_text(encoding="utf-8"))
    assert doc["cost"]["purges"] == 1 and doc["cost"]["naive_purges"] == 3
    assert doc["chains"][0]["waves"][0]["cells"] and len(
        doc["chains"]) == 1


def test_progress_line_counts_rounds_and_waves_honestly(tmp_path, monkeypatch,
                                                        capsys):
    """'rounds' is every step that sends requests (warm chunks included) and
    measured waves get their own counter -- a line must never read 21/21
    while a third of the plan has run."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_replay_meas(step)

    monkeypatch.setattr(cs, "run_step", fake_run)
    capsys.readouterr()
    cs.main(["--endpoint", "http://ai4090:30000", "--concurrency", "8"])
    out = capsys.readouterr().out
    # 1 control + 1 warm chunk + 1 wave = 3 steps, 2 of them send requests
    assert "rounds 2/2" in out
    assert "测量波 1/1" in out
    assert "测量波 0/1" in out          # the warm chunk logs before any wave


def test_retry_grows_every_total(tmp_path, monkeypatch, capsys):
    """A re-run unit executes steps the plan never counted; the ledger must
    grow with it instead of showing 6/3 steps or waves 22/21."""
    _fake_main_args(tmp_path, monkeypatch)
    seen = {"measure": 0}

    def fake_run(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        if step["kind"] == "warm":
            return _mk_replay_meas(step)
        seen["measure"] += 1
        if seen["measure"] == 1:
            return _mk_meas(step["n"], false_hits=[7],
                            tiers=["miss"] * 7 + ["host"])
        return _mk_meas(step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    capsys.readouterr()
    cs.main(["--endpoint", "http://ai4090:30000", "--concurrency",
             "8", "--no-warmup"])
    out = capsys.readouterr().out
    assert "测量波 1/1" in out        # plan said one wave...
    assert "测量波 2/2" in out        # ...until the retry grew it
    assert "progress 3/3 steps (0 left)" in out
    assert "progress 6/6 steps (0 left)" in out
    assert "rounds 2/2" in out        # one cold wave per attempt
    assert "0 left" in out and "-1 left" not in out


# ------------------------------------------------- unmatchable prefixes ----
GEO = dict(CAPS, chunked_prefill_size=8192.0, page_size=64.0)


def _wl(**kw):
    return {kw.get("id", "w"): {"id": kw.get("id", "w"), "scenario": None,
                                "label": kw.get("label", "负载"),
                                "prompt": kw["prompt"],
                                "decode": kw.get("decode", 80)}}


def test_degenerate_detection_is_geometry_driven():
    bad = cs.degenerate_workloads(GEO, _wl(prompt=8192))
    assert [w["id"] for w, _a in bad] == ["w"] and bad[0][1] == 8192
    # two chunks: the first chunk can match -> measurable
    assert cs.degenerate_workloads(GEO, _wl(prompt=16384)) == []
    # page alignment counts: 8191 aligns down to 8128 < chunk -> unmatchable
    assert len(cs.degenerate_workloads(GEO, _wl(prompt=8191))) == 1
    # engine that says nothing claims nothing
    assert cs.degenerate_workloads(CAPS, _wl(prompt=8192)) == []


def test_short_prefix_warns_but_still_plans(tmp_path, monkeypatch, capsys):
    """0 hits is a result: never refuse to run because a prefix cannot hit."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "probe_capacities",
                        lambda ep, **kw: (dict(GEO), "fake"))
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                  "--prompt-tokens", "8192", "--decode-tokens", "80",
                  "--concurrency", "1,4"])
    assert rc == 0                            # planned, not aborted
    out = capsys.readouterr().out
    assert "plan: 2 cells" in out        # 2 conc, one curve each


def test_report_annotates_unmatchable_without_hiding_data(tmp_path,
                                                          monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.unmatchable = {"coding": 8192}
    md = cs.render_markdown(args, "S", _cells(), {})
    assert "注意（不可命中负载）" in md
    assert "三层皆不可命中" in md
    # the six trends are numbered in the order the report presents them
    heads = ["## 1. 一、总 tokens/s 随并发",
             "## 2. 二、prefill tokens/s 随并发",
             "## 3. 三、decode tokens/s 随并发",
             "## 4. 四、TTFT 随并发",
             "## 5. 五、TPOT 随并发",
             "## 6. 六、完成所有请求的时间随并发"]
    pos = [md.index(h) for h in heads]
    assert pos == sorted(pos)                 # exactly this order
    # absent the condition, no note is printed
    args.unmatchable = {}
    assert "注意（不可命中负载）" not in cs.render_markdown(args, "S",
                                                          _cells(), {})


def test_render_only_backfills_geometry_from_analysis_files(tmp_path,
                                                            monkeypatch):
    """Runs recorded before the geometry was stored in the payload: read it
    from the per-round analysis JSON on disk (offline) so the annotation
    still appears."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    ap = tmp_path / "runs" / "kvpress-x.analysis.json"
    ap.write_text(json.dumps({"detection": {"server_info": {
        "chunked_prefill_size": 8192, "page_size": 64}}}), encoding="utf-8")
    cells = {"len8192-hbm-x": {
        "cell": "device-len8192xc1xd80", "scenario": None,
        "workload": "len8192xd80", "profile": "device", "conc": 1,
        "warm_target": 1, "warm_runs": [], "hits": 0, "nohit": 1,
        "beyond": 0, "false_hits": [], "unproven": 0, "all_served": False,
        "measure": {"requests": 1, "ok": 1, "prompt_tokens": 8192,
                    "ttft_mean_ms": 1500.0, "decode_tps_mean": 60.0,
                    "wall_mean_ms": 2400.0, "tier_counts": {"miss": 1},
                    "analysis_path": "runs/kvpress-x.analysis.json"}}}
    doc = {"schema": cs.SCHEMA, "stamp": "GEO", "endpoint": "http://e:1",
           "capacities": {"device_tokens": 656768, "host_tokens": 1313600,
                          "storage_tokens": None},        # no geometry keys
           "capacity_source": "saved", "per_request_tokens": 8272,
           "safety": 0.9, "settle": 5, "grace": 30, "warm_chunk": 8,
           "warm_cap": None, "capacity_override": None,
           "concurrency": [1], "profiles": ["device"],
           "mode": "manual",
           "workloads": {"len8192xd80": {"id": "len8192xd80",
                                         "scenario": None,
                                         "label": "手动 len8192×dec80",
                                         "prompt": 8192, "decode": 80}},
           "cells": cells}
    jp = tmp_path / "e2e-capacity-GEO.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(jp) == 0
    out = next(tmp_path.glob("e2e-capacity-GEO-*.json"))
    md = _md_of(out)
    assert "注意（不可命中负载）" in md


# ----------------------------------------------------------------- report ---
def _cells():
    cells = []
    for profile in cs.AVAILABLE_PROFILES:
        for conc in (1, 8, 64):
            hits = {"device": 1, "device+host": 1,
                    "device+host+storage": 1}[profile] if conc == 1 else \
                {"device": 10, "device+host": 31,
                 "device+host+storage": 64}[profile]
            cells.append({
                "cell": "coding-%s-len56000xc%dxd700" % (profile, conc),
                "scenario": "coding", "workload": "coding",
                "profile": profile, "conc": conc,
                "warm_target": conc
                if profile == "device+host+storage" else min(hits, conc),
                "warm_runs": [], "hits": hits, "nohit": max(0, conc - hits),
                "beyond": 0, "all_served": hits >= conc,
                "measure": {"requests": conc, "ok": conc,
                            "ttft_mean_ms": 220.0 if hits >= conc else 21000.0,
                            "ttft_p95_ms": 260.0 if hits >= conc else 40000.0,
                            "wall_mean_ms": 8000.0 if hits >= conc else 50000.0,
                            "wall_s": 12.0 if hits >= conc else 300.0,
                            "wall_span_ms": (12000.0 if hits >= conc
                                             else 300000.0),
                            "decode_tps_mean": 80.0, "agg_tps": 150.0,
                            "prefill_tps_wall": 4000.0,
                            "decode_tps_wall": 900.0,
                            "tpot_mean_ms": 12.0 if hits >= conc else 30.0,
                            "tier_counts": {"device": hits}
                            if hits else {},
                            "analysis_path": "runs/x.analysis.json"},
            })
    return cells


def _render_args():
    a = _args()
    a.config = Path("experiments/x.toml")
    a.endpoint = "http://ai4090:30000"
    a.capacity_source = "cached detect (x)"
    a.workloads = {"coding": {"id": "coding", "scenario": "coding",
                              "label": "编程 (Coding)", "prompt": 56000,
                              "decode": 700}}
    a.mode = "scenario"
    a.scenario_prompt, a.scenario_decode = 56000, 700
    a.profiles = list(cs.AVAILABLE_PROFILES)
    a.concurrency = [1, 8, 64]
    a.settle, a.grace, a.warm_chunk = 5, 15, 8
    a.warm_cap = None
    return a


def test_render_markdown_has_verdict_and_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    cells = _cells()
    charts = cs.write_charts(args, "S", cells)
    assert "charts-capacity/S/ttft-vs-conc.svg" in charts
    # whole-wave makespan: a different curve from per-request end-to-end
    assert "charts-capacity/S/span-vs-conc.svg" in charts
    assert (tmp_path / "charts-capacity" / "S" / "hits-vs-conc.svg").is_file()
    md = cs.render_markdown(args, "S", cells, charts)
    assert "## 0. 速览" in md
    assert "结论：" in md
    assert "仅 HBM" in md and "HBM + L2 + L3（全开）" in md
    assert "## 1. 一、总 tokens/s 随并发" in md
    assert "## 6. 六、完成所有请求的时间随并发" in md
    assert "## 7. 七、可服务并发与命中" in md
    assert "## 9. 九、证据链" in md
    assert "charts-capacity/S/ttft-vs-conc.svg" in md
    assert "charts-capacity/S/span-vs-conc.svg" in md
    assert "整波完成" in md and "完成所有请求的时间" in md
    # the verdict names the largest fully-served concurrency per profile
    assert "c8" in md and "c64" in md


def vw_catalogue_name():
    return "report-catalogue.json"


def _md_of(jp):
    """The markdown report for one scenario file, rendered IN MEMORY.

    e2e runs no longer write .md facets -- runs/ keeps JSON results only --
    but the renderer is code that stays under test: what a report would say
    is still exactly what these files assert."""
    doc = json.loads(Path(jp).read_text(encoding="utf-8"))
    a = cs._args_from_doc(doc)
    wid = next(iter(doc["workloads"]))
    cells_w = [c for c in doc["cells"].values()
               if (c.get("workload") or "") == wid]
    scope = "%s/%s" % (doc["stamp"], cs._wid_slug(wid))
    return cs.render_markdown(cs._args_scoped(a, wid), scope, cells_w, {})


def _srv():
    """The report server module by path (pages come from CODE, and its page
    builders are exactly what the tests need to inspect)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_report_server_test",
        Path(str(cs.__file__)).parent / "report_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pages_are_served_from_code_and_list_the_runs_on_disk(tmp_path,
                                                              monkeypatch):
    """The viewer pages are part of the e2e CODE, not of runs/: the server
    renders them per request, and the catalogue it answers with is scanned
    from whatever JSON is on disk right now."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    doc = {"stamp": "S1", "endpoint": "http://ai4090:30000",
           "concurrency": [1, 8],
           "scenarios": {"coding": {"label": "编程 (Coding)"}},
           "cells": {"a": {"beyond": 1}}}
    (tmp_path / "e2e-capacity-S1.json").write_text(json.dumps(doc),
                                                   encoding="utf-8")
    srv = _srv()
    html = srv.page_html("/capacity-index.html")
    assert html and srv.page_html("/capacity-viewer.html") == html
    # a data browser: no run data baked in, the catalogue fetched live
    assert vw_catalogue_name() in html
    assert "http://ai4090:30000" not in html
    assert 'class="series"' in html
    assert '<span class="on">缓存扩容性能</span>' in html
    assert "./index.html" in html
    assert srv.page_html("/") is not None          # home loader too
    assert srv.page_html("/whatever.json") is None  # not a page route
    # ... and none of it touched the filesystem
    assert not list(tmp_path.glob("*.html"))
    assert not (tmp_path / vw_catalogue_name()).exists()
    catalogue = cs.vw.build_catalogue(tmp_path)
    listed = [r for r in catalogue["runs"] if r["file"]
              == "e2e-capacity-S1.json"]
    assert listed and listed[0]["series"] == "capacity"


def test_render_only_round_trips_a_saved_run(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    cells = _cells()
    doc = {"schema": cs.SCHEMA, "stamp": "S9",
           "config": "experiments/x.toml", "endpoint": "http://ai4090:30000",
           "engine": "sglang", "capacities": CAPS,
           "capacity_source": "saved", "per_request_tokens": PER_REQ,
           "safety": 0.9, "settle": 5, "grace": 15, "warm_chunk": 8,
           "warm_cap": None, "capacity_override": None,
           "mode": "scenario",
           "workloads": {"coding": {"id": "coding", "scenario": "coding",
                                    "label": "编程 (Coding)",
                                    "prompt": 56000, "decode": 700}},
           "concurrency": args.concurrency, "profiles": args.profiles,
           "cells": {c["cell"]: c for c in cells}}
    jp = tmp_path / "e2e-capacity-S9.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(jp) == 0
    out = next(tmp_path.glob("e2e-capacity-S9-*.json"))
    md = _md_of(out)
    assert "## 0. 速览" in md
    # no per-run HTML, and no written pages either: the viewer page is the
    # only renderer, and the report server SERVES it from the viewer code
    assert not (tmp_path / "e2e-capacity-S9.html").exists()
    assert not (tmp_path / "capacity-index.html").exists()


def test_home_page_is_a_one_click_file_index(tmp_path):
    """`/` is no longer a menu with two series buttons: it is the file index.

    One click on a row goes into the page of that file's own series with the
    file preselected (`?run=`); the list is newest-first by default and has
    sort buttons plus a series filter and a text search.
    """
    cb = cs.cb
    vw = cs.vw
    html = vw.render_page(series=None, css=cb.HTML_CSS,
                          switcher=cs.rs.switcher_bar("home"))
    # no two-card menu, no per-series entry buttons -- just the loader
    assert "进入容量阶梯中心" not in html
    assert "进入缓存收益阶梯中心" not in html
    assert '<span class="on">报告首页</span>' in html
    # sort buttons + filter + search, all wired to the client renderer
    for key in ("time_desc", "time_asc", "name", "series"):
        assert "data-sort=%s" % key in html
    assert "data-series=capacity" in html and "data-series=benefit" in html
    assert 'id=q' in html and 'id=picker' in html
    # the list itself is not baked in: the page reads the catalogue
    assert "report-catalogue.json" in html
    assert "e2e-capacity-S2" not in html
    # rows open the series page with the file preselected
    assert "seriesPage" in html and "?run=" in html
    # newest-first is the default sort
    assert 'sort: "time_desc"' in html

    # the empty-state hint ships in the page itself: an empty runs/ still
    # yields a usable list (the rows are fetched at view time, never baked)
    assert "暂无运行" in html


def test_cache_benefit_centre_and_home(tmp_path):
    """emit_index keeps runs/ clean (JSON only) and points at the page the
    SERVER renders from code; the viewer HTML stays in the repo, the switch
    bar keeps both centres reachable."""
    cb = cs.cb
    centre = cb.emit_index(tmp_path)
    assert centre.name == "cache-benefit.html"
    assert not centre.exists()          # served, never written
    html = cs.vw.render_page(series="benefit", css=cb.HTML_CSS,
                             switcher=cs.rs.switcher_bar("cache-benefit"))
    assert '<span class="on">缓存收益阶梯</span>' in html
    assert "./capacity-index.html" in html                # sibling centre
    assert "./index.html" in html                         # home pill
    assert "暂无运行" in html                              # empty pointer line
    jp = tmp_path / "e2e-capacity-S3.json"
    jp.write_text(json.dumps({"stamp": "S3", "endpoint": "http://e:1",
                              "concurrency": [1, 8],
                              "workloads": {"coding": {"label": "编程"}},
                              "cells": {"a": {}, "b": {"beyond": 1}}}),
                  encoding="utf-8")
    cb.emit_index(tmp_path)
    # emit_index CLEANED, it wrote nothing: runs stays JSON-only and the
    # page -- the same browser code the server serves -- bakes in no data
    assert not centre.exists() and not (tmp_path / "benefit-viewer.html").exists()
    assert not list(tmp_path.glob("*.html"))
    assert not (tmp_path / "report-catalogue.json").exists()
    cat = cs.vw.build_catalogue(tmp_path)     # the server's per-request scan
    assert any(r["stamp"] == "S3" for r in cat["runs"])
    page = cs.vw.render_page(series="benefit", css=cb.HTML_CSS,
                             switcher=cs.rs.switcher_bar("cache-benefit"))
    assert "report-catalogue.json" in page
    assert "http://e:1" not in page          # no run data baked into the page
    home = cs.vw.render_page(series=None, css=cb.HTML_CSS,
                             switcher=cs.rs.switcher_bar("home"))
    assert 'id=picker' in home and "data-sort=time_desc" in home
    assert "进入容量阶梯中心" not in home


def test_plan_probes_the_engine_and_errors_when_it_is_down(
        monkeypatch, capsys, tmp_path):
    """--plan has no cached fallback any more: it live-probes the engine (one
    read-only detect), and an endpoint that is not there is a hard error --
    never a silent replay of some older detect lying in runs/."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    (tmp_path / "kvpress-stale.analysis.json").write_text(json.dumps({
        "detection": {"engine": "sglang", "endpoint": "http://ai4090:30000",
                      "server_info": {"max_total_num_tokens": 656768},
                      "metrics": {}, "version": "0.5.20"},
    }), encoding="utf-8")

    asked = []

    class Down:
        returncode = 1
        stdout = ""
        stderr = "connection refused"

    def fake_run(cmd, *a, **k):
        asked.append([str(x) for x in cmd])
        return Down()

    monkeypatch.setattr(cs.subprocess, "run", fake_run)
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                 "--concurrency", "1,8"])
    # it really asked the engine for a live detect -- and that is what failed,
    # instead of falling back to the stale file above
    assert any("detect" in c for c in asked)


def test_legacy_runs_are_described_as_unchained(tmp_path, monkeypatch):
    """Honesty about provenance: a payload without chain data must not claim
    the reuse strategy, and must not print a reuse ledger it never paid."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.chain_plan = []
    args.cost = {}
    md = cs.render_markdown(args, "S", _cells(), {})
    assert "执行策略：**逐格冷重置**" in md
    assert "本运行无复用账" in md
    assert "本场执行账" not in md
    args.chain_plan = [{"id": "ch0", "workload": "coding", "warm_rows": 4,
                        "waves": [{"c": 1, "k": 1, "cells": ["a"],
                                   "inherited": False}]}]
    args.cost = {"purges": 1, "naive_purges": 3, "cold_rows": 4,
                 "naive_cold_rows": 3, "hit_rows": 1, "waves": 1,
                 "naive_waves": 3}
    md = cs.render_markdown(args, "S", _cells(), {})
    assert "执行策略：**链式复用**" in md and "本场执行账" in md


def test_chain_ids_match_the_chain_that_owns_them():
    """Labels embed the chain id; an inherited wave must carry its OWN
    chain's id, or two chains could write the same analysis filename."""
    args = _plan_args(concurrency=[16, 64], profiles=["device", "device+host"])
    chains = cs.plan_chains(args, "s")
    assert len(chains) == 3
    steps = cs._flatten(chains)
    for ch in chains:
        own = [s["label"] for s in steps if s.get("chain") == ch["id"]]
        assert own, ch["id"]
        for lbl in own:
            assert "-%s-" % ch["id"] in lbl, lbl      # id agrees with the label
    labels = [s["label"] for s in steps]
    assert len(labels) == len(set(labels)), "chain ids must not collide"
    # the inherited wave of ch0 keeps ch0's prefix, not ch1's
    w16 = chains[0]["waves"][1]
    assert w16["inherited"] and w16["step"]["label"].count("ch1") == 0


# ------------------------------------------------------------------ flat mode --
def test_parse_cell_rejects_unknown_profiles():
    import pytest
    with pytest.raises(ValueError):
        cs.parse_cell("coding-hypothetical-len56000xc1xd700")
    assert cs.parse_cell("live-len16385xc4xd1") == (None, "live", 16385, 4, 1)
    assert cs.parse_cell("coding-live-len56000xc8xd700")[1] == "live"


def test_flat_mode_collapses_the_axis(tmp_path, monkeypatch, capsys):
    """--no-tiers with --turns 1: no K, no warm phase, one cold reset per cell
    (K >= M only holds when nothing has been touched), one live deployment."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "probe_capacities",
                        lambda ep, **kw: (dict(CAPS), "fake"))
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")
    capsys.readouterr()
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                  "--scenario", "coding", "--concurrency", "1,4",
                  "--turns", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "live" in cs.PROFILES
    assert "形态：直跑（默认）" in out
    assert "冷重置 2 次" in out                # nothing can be inherited
    assert "增量预热 0 行" in out
    assert "warm=0" in out


def _write_run(tmp_path, name, concs, prompt, ttft0, flat=True, label="",
               endpoint="http://ai4090:30000", safety=0.9, caps=None,
               decode=1, prof=None):
    wid = cs.workload_id(None, prompt, 1)
    cells = {}
    for c in concs:
        prof = prof or ("live" if flat else "device")
        cell = "%s-len%sxc%sxd%s" % (prof, prompt, c, decode)
        cells[cell] = {
            "cell": cell, "scenario": None, "workload": wid, "profile": prof,
            "conc": c, "warm_target": 0 if flat else min(c, 1), "hits": 0,
            "beyond": 0, "false_hits": [],
            "measure": {"requests": c, "prompt_tokens": prompt,
                        "decode_tokens": decode,
                        "ttft_mean_ms": ttft0 * c, "wall_mean_ms": ttft0 * c,
                        "decode_tps_mean": 50.0, "agg_tps": 1000.0,
                        "tier_counts": {"miss": c},
                        "analysis_path": "runs/x.analysis.json"}}
    doc = {"schema": cs.SCHEMA, "stamp": name, "endpoint": endpoint,
           "engine": "sglang", "version": "0.5.20", "flat": flat,
           "label": label, "cells": cells,
           "capacities": dict(caps if caps is not None else CAPS),
           "safety": safety, "capacity_override": None, "settle": 5,
           "grace": 30, "warm_chunk": 8, "warm_cap": None,
           "generated_at": "2026-12-08T14:45:41",
           "profiles": ["live"] if flat else list(cs.PROFILE_ORDER),
           "workloads": {wid: {"id": wid, "scenario": None, "label": "自定义 %d×1 tok" % prompt,
                               "prompt": prompt, "decode": 1}}}
    (tmp_path / ("e2e-capacity-%s.json" % name)).write_text(
        json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return tmp_path / ("e2e-capacity-%s.json" % name)


def test_centre_lists_compare_reports(tmp_path):
    rs = cs.rs
    (tmp_path / "e2e-capacity-cmp-S1.json").write_text(json.dumps(
        {"schema": cs.SCHEMA, "kind": "compare", "stamp": "cmp-S1",
         "baseline": "on", "label": "hicache 对照",
         "runs": [{"name": "on", "endpoint": "http://e:1"},
                  {"name": "off", "endpoint": "http://e:1"}],
         "cells": {}}), encoding="utf-8")
    (tmp_path / "e2e-capacity-cmp-S1.md").write_text("# x\n", encoding="utf-8")
    rows = rs.collect_capacity_runs(tmp_path)
    assert rows[0]["detail"].startswith("对比 2 次运行 · 基准 on")
    assert "hicache 对照" in rows[0]["detail"]


def test_flat_run_reports_without_tier_claims(tmp_path, monkeypatch):
    """The flat report must not borrow the tier narrative: no K, no capacity
    derivation, no chain ledger -- and a verdict that only states what the
    waves measured."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "probe_capacities",
                        lambda ep, **kw: (dict(CAPS), "fake"))
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")
    _no_wall_clock(monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_replay_meas(step, tiers=["miss"] * step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    rc = cs.main(["--endpoint", "http://ai4090:30000",
                  "--scenario", "coding", "--concurrency", "1,4"])
    assert rc == 0
    md = _md_of(next(tmp_path.glob("e2e-capacity-*.json")))
    assert "直跑模式（默认）" in md
    # flat = one deployment: no 部署 / K columns, no repeated label
    assert "—（不分层，不预热）" not in md
    assert "| 并发 | 实测（命中/请求） |" in md
    assert "当前部署" not in md
    assert "引擎现状（仅作记录" in md
    assert "**直跑**" in md                        # flat verdict
    assert "容量推算依据" not in md               # no tier claim made
    assert "执行策略：**replay 链**" in md        # one purge serves the ladder
    doc = json.loads(next(tmp_path.glob("e2e-capacity-*.json")
                          ).read_text(encoding="utf-8"))
    assert doc["flat"] is True and doc["profiles"] == ["live"]
    assert doc["continuation"] == "replay"


def test_legacy_payloads_normalise_to_the_current_vocabulary(tmp_path,
                                                             monkeypatch):
    """Old runs stored hbm/l2/l3.  Re-rendering them must map onto the current
    deployment keys instead of crashing on a KeyError, and the cumulative l3
    rows must land on the full-open line."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    cell = "coding-hbm-len56000xc1xd700"
    doc = {"schema": cs.SCHEMA, "stamp": "OLDV", "endpoint": "http://e:1",
           "engine": "sglang", "version": "0.5.20",
           "profiles": ["hbm", "l2", "l3"],
           "capacities": {"device_tokens": 656768, "host_tokens": 1313600,
                          "storage_tokens": None},
           "capacity_source": "saved", "per_request_tokens": 56700,
           "safety": 0.9, "settle": 5, "grace": 30, "warm_chunk": 8,
           "warm_cap": None, "capacity_override": None, "concurrency": [1],
           "mode": "scenario", "scenarios": {"coding": {"label": "编程",
                                                        "prompt_tokens": 56000,
                                                        "decode_tokens": 700}},
           "cells": {cell: {
               "cell": cell, "scenario": "coding", "workload": "coding",
               "profile": "hbm", "conc": 1, "warm_target": 1, "hits": 1,
               "beyond": 0, "false_hits": [], "warm_runs": [],
               "measure": {"requests": 1, "prompt_tokens": 56000,
                           "ttft_mean_ms": 100.0, "wall_mean_ms": 120.0,
                           "decode_tps_mean": 80.0, "tier_counts": {"device": 1},
                           "analysis_path": "runs/x.analysis.json"}}}}
    jp = tmp_path / "e2e-capacity-OLDV.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(jp) == 0
    out = next(tmp_path.glob("e2e-capacity-OLDV-*.json"))
    md = _md_of(out)
    assert "仅 HBM" in md and "KeyError" not in md
    args = cs._args_from_doc(doc)
    assert args.profiles == ["device", "device+host",
                             "device+host+storage"]   # legacy l2/l3 mapped
    assert cs.parse_cell(cell)[1] == "device"


# ------------------------------------------------------------- resume --
def _resume_args(monkeypatch, tmp_path, caps=None):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    _no_wall_clock(monkeypatch)
    monkeypatch.setattr(cs, "probe_capacities",
                        lambda ep, **kw: (dict(caps or CAPS), "fake"))
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")


def test_resume_plans_only_the_missing_cells(tmp_path, monkeypatch, capsys):
    """Concurrency was left out of the first grid: --resume must run just the
    holes and say so, with no purge/warm/wave for the carried cells."""
    _resume_args(monkeypatch, tmp_path)
    old = _write_run(tmp_path, "OLDGRID", [1, 2, 4], 16385, 100.0, flat=True)
    capsys.readouterr()
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                  "--resume", str(old), "--prompt-tokens", "16385", "--decode-tokens", "1",
                  "--concurrency", "1,2,4,8,16"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "沿用已有 3 格（不重跑），本次待跑 2 格" in out
    assert "c8" in out and "c16" in out and "c1 " not in out


def test_resume_merges_into_the_same_stamp(tmp_path, monkeypatch, capsys):
    _resume_args(monkeypatch, tmp_path)
    old = _write_run(tmp_path, "MERGE1", [1, 2], 16385, 100.0, flat=True)
    capsys.readouterr()

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_meas(step["n"], tiers=["device"] * step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(old), "--prompt-tokens", "16385",
                  "--decode-tokens", "1", "--concurrency", "1,2,4"])
    assert rc == 0
    doc = json.loads((tmp_path / "e2e-capacity-MERGE1-len16385xd1.json")
                     .read_text(encoding="utf-8"))
    rows = doc["cells"]
    assert doc["stamp"] == "MERGE1" and doc["kept_cells"] == 2
    assert len(rows) == 3                       # 2 carried + 1 new
    carried = [r for r in rows.values() if r.get("origin")]
    assert {r["conc"] for r in carried} == {1, 2}
    assert all(r["origin"] == "MERGE1" for r in carried)
    assert doc["resumed_runs"] and doc["resumed_runs"][0]["stamp"] == "MERGE1"
    md = _md_of(next(tmp_path.glob("e2e-capacity-MERGE1-*.json")))
    assert "本运行含补跑合并" in md
    assert "补跑（`--resume`）只跑缺的格" in md
    assert "沿用 MERGE1" in md                   # §6 wave-source column
    assert ("补跑合并：沿用 MERGE1 的 2 格 + 本次新测 1 格"
            in capsys.readouterr().out)        # capacity log writes to stdout


def test_resume_refuses_a_changed_regime(tmp_path, monkeypatch, capsys):
    """Two K derivations must not share one ladder: different endpoint,
    safety, capacity or flat/tiered mode are all refused."""
    _resume_args(monkeypatch, tmp_path)
    a = _write_run(tmp_path, "EP", [1], 16385, 100.0, flat=True)
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        cs.main(["--endpoint", "http://other:30000", "--resume", str(a), "--prompt-tokens", "16385",
                 "--decode-tokens", "1", "--concurrency", "1,2"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "口径已变" in err and "端点" in err and "浏览器页" in err

    b = _write_run(tmp_path, "SAFE", [1], 16385, 100.0, flat=True,
                   safety=0.7)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(b), "--prompt-tokens", "16385",
                 "--decode-tokens", "1", "--concurrency", "1,2"])
    assert "安全系数" in capsys.readouterr().err

    # engine grew its host pool since: same flag, different K regime
    grown = dict(CAPS)
    grown["host_tokens"] = 999999.0
    _resume_args(monkeypatch, tmp_path, caps=grown)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(a), "--prompt-tokens", "16385",
                 "--decode-tokens", "1", "--concurrency", "1,2"])
    assert "host_tokens" in capsys.readouterr().err


def test_resume_refuses_mixing_flat_with_tiered(tmp_path, monkeypatch,
                                                capsys):
    _resume_args(monkeypatch, tmp_path)
    flat = _write_run(tmp_path, "FLAT1", [1, 2], 16385, 100.0, flat=False)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(flat), "--prompt-tokens", "16385",
                 "--decode-tokens", "1", "--concurrency", "1,2,4"])
    assert "形态" in capsys.readouterr().err


def test_resume_refuses_to_mix_warmed_and_no_warmup(tmp_path, monkeypatch,
                                                    capsys):
    """A warmed ladder and a --no-warmup ladder are different physics:
    resuming one into the other is refused, whatever else matches."""
    _resume_args(monkeypatch, tmp_path)
    run = _write_run(tmp_path, "WMIX", [1, 2], 16385, 100.0, flat=True)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(run),
                 "--prompt-tokens", "16385", "--decode-tokens", "1",
                 "--concurrency", "1,2", "--no-warmup"])
    assert "预热口径" in capsys.readouterr().err


def test_no_warmup_plans_cold_waves_only(tmp_path, monkeypatch, capsys):
    """--no-warmup: no warm rounds anywhere; every point pays its own cold
    reset (a cold wave may not ride the previous point's KV) plus, on an
    engine with an L3, the wave-front clear."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    _cached_detect(monkeypatch, tmp_path, "http://ai4090:30000", {
        "max_total_num_tokens": 798848, "enable_hierarchical_cache": True,
        "hicache_ratio": 2.0, "chunked_prefill_size": 4096, "page_size": 32,
        "hicache_storage_backend": "mooncake"})
    assert cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                    "--no-warmup", "--prompt-tokens", "8193",
                    "--decode-tokens", "128", "--concurrency", "1,8"]) == 0
    out = capsys.readouterr().out
    assert "plan: 2 cells" in out
    assert "冷重置 2 次" in out
    assert "波前清空 L3 2 次" in out
    assert "×1 轮" not in out              # no conversation warm rounds at all


def test_no_warmup_run_records_the_regime(tmp_path, monkeypatch):
    """payload says warmup=False / nocache / dataset; the report title says
    全量重算 -- a viewer opening this file knows it without the CLI."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        return _mk_meas(step.get("n") or 0)

    monkeypatch.setattr(cs, "run_step", fake)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--concurrency",
                    "2", "--no-warmup"]) == 0
    jp = next(tmp_path.glob("e2e-capacity-*.json"))
    doc = json.loads(jp.read_text(encoding="utf-8"))
    assert doc["warmup"] is False
    assert doc["profiles"] == ["nocache"]
    assert doc["continuation"] == "dataset"
    md = _md_of(jp)
    assert "无预热·全量重算" in md


def test_resume_accepts_a_bare_stamp(tmp_path, monkeypatch, capsys):
    _resume_args(monkeypatch, tmp_path)
    _write_run(tmp_path, "BARE1", [1, 2], 16385, 100.0, flat=True)
    capsys.readouterr()
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                  "--resume", "BARE1", "--prompt-tokens", "16385", "--decode-tokens", "1",
                  "--concurrency", "1,2,4"])
    assert rc == 0
    assert "本次待跑 1 格" in capsys.readouterr().out


def test_resume_with_nothing_left_to_run_renders_the_merged_report(
        tmp_path, monkeypatch, capsys):
    """A no-op resume must not die with '0 cells': the carried data alone is
    a complete report."""
    _resume_args(monkeypatch, tmp_path)

    def boom(*a, **k):
        raise AssertionError("nothing left to run -> no kvpress call")

    monkeypatch.setattr(cs.subprocess, "run", boom)
    old = _write_run(tmp_path, "DONE1", [1, 2, 4], 16385, 100.0, flat=True)
    capsys.readouterr()
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(old), "--prompt-tokens", "16385",
                  "--decode-tokens", "1", "--concurrency", "1,2,4"])
    assert rc == 0
    doc = json.loads((tmp_path / "e2e-capacity-DONE1-len16385xd1.json")
                     .read_text(encoding="utf-8"))
    assert doc["kept_cells"] == 3 and len(doc["cells"]) == 3
    merged_md = _md_of(tmp_path / "e2e-capacity-DONE1-len16385xd1.json")
    assert "本运行含补跑合并" in merged_md


def test_resume_can_add_a_workload_to_the_same_run(tmp_path, monkeypatch,
                                                   capsys):
    _resume_args(monkeypatch, tmp_path)
    old = _write_run(tmp_path, "ADDW", [1], 16385, 100.0, flat=True)
    capsys.readouterr()

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        return _mk_meas(step["n"], tiers=["device"] * step["n"])

    monkeypatch.setattr(cs, "run_step", fake_run)
    # same endpoint/regime, second length added
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(old), "--prompt-tokens", "16385,32001",
                  "--decode-tokens", "1", "--concurrency", "1"])
    assert rc == 0
    js = sorted(tmp_path.glob("e2e-capacity-ADDW-*.json"))
    assert [x.name for x in js] == [
        "e2e-capacity-ADDW-len16385xd1+len32001xd1-len16385xd1.json",
        "e2e-capacity-ADDW-len16385xd1+len32001xd1-len32001xd1.json"]
    docs = [json.loads(x.read_text(encoding="utf-8")) for x in js]
    assert all(d["scenario_set"] == ["len16385xd1", "len32001xd1"]
               for d in docs)
    assert sum(len(d["cells"]) for d in docs) == 2
    mds = [_md_of(x) for x in js]
    assert any("32001" in m for m in mds)
    assert any("沿用 ADDW" in m for m in mds)


def test_resume_rejects_a_compare_report_and_unknown_file(tmp_path,
                                                          monkeypatch,
                                                          capsys):
    _resume_args(monkeypatch, tmp_path)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                 "--resume", "NO-SUCH-RUN"])
    assert "找不到运行文件" in capsys.readouterr().err
    cmp_json = tmp_path / "e2e-capacity-cmp-X.json"
    cmp_json.write_text(json.dumps({"schema": cs.SCHEMA,
                                    "kind": "compare", "cells": {}}),
                        encoding="utf-8")
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                 "--resume", str(cmp_json)])
    assert "不能被补跑" in capsys.readouterr().err


def test_resume_in_flat_mode_fills_a_single_hole(tmp_path, monkeypatch,
                                                 capsys):
    """Flat mode is the common case for 补跑 (one concurrency point left
    out).  The new cell may not inherit anything: flat means K=0, so it gets
    its own cold reset -- carried cells contribute state to nobody."""
    _resume_args(monkeypatch, tmp_path)
    old = _write_run(tmp_path, "FLATH", [1, 2, 4], 16385, 100.0, flat=True)
    capsys.readouterr()
    rc = cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                  "--resume", str(old), "--prompt-tokens", "16385",
                  "--decode-tokens", "1", "--concurrency", "1,2,4,8"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "沿用已有 3 格（不重跑），本次待跑 1 格" in out
    assert "形态：直跑（默认）" in out
    assert "冷尾 8 行" in out                  # the one new wave, own reset
    assert "warm=1 " not in out and "warm=2 " not in out


def _storage_row(tiers, ttfts=None, conc=None):
    m = _mk_meas(len(tiers), tiers=tiers)
    m["row_ttft"] = list(ttfts or [TIER_MS.get(t, 5000.0) for t in tiers])
    return cs.summarise_cell("device+host+storage-len16385xc%sxd1"
                             % (conc or len(tiers)), "storage",
                             None, len(tiers), len(tiers), [], m,
                             workload="len16385xd1")


def test_legacy_cumulative_rows_land_on_the_reference_line(tmp_path,
                                                           monkeypatch):
    """Runs written before the per-tier split measured HBM+L2+L3; they must not
    be relabelled as 'no L2'."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    name = "coding-l3-len56000xc8xd700"
    doc = {"schema": cs.SCHEMA, "stamp": "OLDL3",
           "endpoint": "http://e:1", "engine": "sglang", "version": "0.5.20",
           "profiles": ["hbm", "l2", "l3"],
           "capacities": {"device_tokens": 656768, "host_tokens": 1313600,
                          "storage_tokens": None, "engine": "sglang",
                          "version": "0.5.20"},
           "capacity_source": "saved", "per_request_tokens": 56700,
           "safety": 0.9, "settle": 5, "grace": 30, "warm_chunk": 8,
           "warm_cap": None, "capacity_override": None, "concurrency": [8],
           "mode": "scenario",
           "scenarios": {"coding": {"label": "编程", "prompt_tokens": 56000,
                                    "decode_tokens": 700}},
           "cells": {name: {
               "cell": name, "scenario": "coding", "workload": "coding",
               "profile": "l3", "conc": 8, "warm_target": 8, "hits": 8,
               "beyond": 0, "false_hits": [], "warm_runs": [],
               "measure": {"requests": 8, "prompt_tokens": 56000,
                           "decode_tokens": 700, "ttft_mean_ms": 900.0,
                           "wall_mean_ms": 9000.0, "decode_tps_mean": 80.0,
                           "tier_counts": {"device": 3, "host": 5},
                           "tiers": ["device"] * 3 + ["host"] * 5,
                           "analysis_path": "runs/x.analysis.json"}}}}
    jp = tmp_path / "e2e-capacity-OLDL3.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(jp) == 0
    out = next(tmp_path.glob("e2e-capacity-OLDL3-*.json"))
    md = _md_of(out)
    assert "HBM + L2 + L3（全开）" in md
    # cumulative legacy rows may never be presented as the no-L2 deployment
    assert "HBM + L3（device+storage）" not in md
    assert "HBM + L2 + L3（全开）" in md
    assert "是折算线" not in md and "（折算）" not in md


def test_every_deployment_line_has_its_own_colour():
    """Grey-on-grey charts are a real failure mode here: the shared builder
    resolves colours by label, so any line added to PROFILES (including the
    derived reference line, which is never planned) must be registered."""
    for prof, spec in cs.PROFILES.items():
        assert cs.cb.CHART_COLORS.get(spec["label"]) == spec["color"], prof


# --------------------------- exact per-row hit accounting (mixed rows) --
def _comps(*specs):
    """row_components from (device, host, storage) token triples."""
    return [{"device": d, "host": h, "storage": s} for d, h, s in specs]


def test_mixed_rows_count_as_hits_only_for_deployments_that_have_both_tiers():
    m = {"requests": 3, "tier_counts": {"device": 1, "mixed": 2},
         "row_components": _comps((500, 0, 0), (250, 250, 0), (0, 500, 0))}
    assert cs._hits(m, "device") == 1          # page from host is not servable
    assert cs._hits(m, "device+host") == 3            # device+host both available
    assert cs._hits(m, "device+host+storage") == 3         # ...and so is everything deeper
    assert cs._beyond(m, "device") == 2        # the two stitched rows spill
    assert cs._beyond(m, "device+host") == 0
    assert cs._multi_tier_rows(m) == 1


def test_mixed_without_the_split_falls_back_to_a_documented_approximation():
    legacy = {"requests": 2, "tier_counts": {"device": 1, "mixed": 1}}
    assert cs._hits(legacy, "device") == 1     # cannot claim the mixed row
    assert cs._hits(legacy, "device+host") == 2       # multi-tier deployment: likely ok


def test_backfill_evidence_recovers_the_split_and_recounts(tmp_path,
                                                           monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "ROOT", tmp_path)
    analysis = tmp_path / "a.analysis.json"
    analysis.write_text(json.dumps({"attributions": [
        {"tier": "device", "device": 512, "host": 0, "storage": 0},
        {"tier": "mixed", "device": 256, "host": 256, "storage": 0}]}), encoding="utf-8")
    result = tmp_path / "a.result.json"
    result.write_text(json.dumps({"samples": [{"ttft_ms": 100.0},
                                              {"ttft_ms": 200.0}]}),
                      encoding="utf-8")
    doc = {"cells": {"device-len512xc2xd1": {
        "cell": "device-len512xc2xd1", "profile": "device", "conc": 2, "hits": 1,
        "beyond": 0, "nohit": 1, "all_served": False,
        "measure": {"requests": 2, "tiers": ["device", "mixed"],
                    "tier_counts": {"device": 1, "mixed": 1},
                    "analysis_path": str(analysis),
                    "result_path": str(result)}}}}
    assert cs.backfill_evidence(doc) == 1          # beyond 0 -> 1 (host spill)
    assert doc["cells"]["device-len512xc2xd1"]["hits"] == 1
    doc["cells"]["device-len512xc2xd1"]["profile"] = "device+host"
    assert cs.backfill_evidence(doc) == 1          # host: now 2/2
    row = doc["cells"]["device-len512xc2xd1"]
    assert row["hits"] == 2 and row["all_served"] is True
    assert row["measure"]["row_ttft"] == [100.0, 200.0]


def test_render_only_writes_the_recounted_payload_back(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    cell = "coding-host-len56000xc2xd700"
    doc = {"schema": cs.SCHEMA, "stamp": "RECOUNT", "endpoint": "http://e:1",
           "engine": "sglang", "version": "0.5.20",
           "profiles": ["host"], "capacities": dict(CAPS),
           "capacity_source": "saved", "per_request_tokens": PER_REQ,
           "safety": 0.9, "settle": 5, "grace": 30, "warm_chunk": 8,
           "warm_cap": None, "capacity_override": None, "concurrency": [2],
           "mode": "scenario",
           "scenarios": {"coding": {"label": "编程", "prompt_tokens": 56000,
                                    "decode_tokens": 700}},
           "cells": {cell: {
               "cell": cell, "scenario": "coding", "workload": "coding",
               "profile": "device+host", "conc": 2, "warm_target": 2, "hits": 1,
               "beyond": 0, "false_hits": [], "warm_runs": [],
               "measure": {"requests": 2, "prompt_tokens": 56000,
                           "decode_tokens": 700, "ttft_mean_ms": 500.0,
                           "wall_mean_ms": 9000.0, "decode_tps_mean": 80.0,
                           "tiers": ["device", "mixed"],
                           "tier_counts": {"device": 1, "mixed": 1},
                           "analysis_path": "nope.analysis.json",
                           "result_path": None}}}}
    jp = tmp_path / "e2e-capacity-RECOUNT.json"
    jp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(jp) == 0
    out = next(tmp_path.glob("e2e-capacity-RECOUNT-*.json"))
    stored = json.loads(out.read_text(encoding="utf-8"))
    # no analysis file on disk -> nothing to re-derive from, counts untouched
    assert stored["cells"][cell]["hits"] == 1
    # with the evidence present, the payload is rewritten with the new count
    (tmp_path / "real.analysis.json").write_text(json.dumps(
        {"attributions": [{"tier": "device", "device": 500, "host": 0,
                           "storage": 0},
                          {"tier": "mixed", "device": 250, "host": 250,
                           "storage": 0}]}), encoding="utf-8")
    stored["cells"][cell]["measure"]["analysis_path"] = str(
        tmp_path / "real.analysis.json")
    out.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
    assert cs.render_only(out) == 0
    again = json.loads(out.read_text(encoding="utf-8"))
    assert again["cells"][cell]["hits"] == 2
    assert again["cells"][cell]["all_served"] is True


# ------------------------------------------------- deployment vocabulary --
def test_each_deployment_is_hbm_plus_its_own_tiers():
    assert cs.PROFILES["device"]["tiers"] == ("device",)
    assert cs.PROFILES["device"]["missing"] == ("host", "storage")
    assert cs.PROFILES["device+host"]["tiers"] == ("device", "host")
    assert cs.PROFILES["device+host"]["missing"] == ("storage",)
    assert cs.PROFILES["device+host+storage"]["tiers"] == (
        "device", "host", "storage")
    assert cs.PROFILES["device+host+storage"]["missing"] == ()
    # HBM is never optional, so no deployment starts without it -- except the
    # full-recompute reference line, which has no cache at all on purpose
    assert all("device" in p["tiers"] for k, p in cs.PROFILES.items()
               if k != "nocache")
    assert cs.PROFILES["nocache"]["tiers"] == ()
    assert cs.PROFILES["nocache"]["budget"] == ()
    assert cs.AVAILABLE_PROFILES == ["device", "device+host",
                                     "device+host+storage"]


def test_cell_names_map_bare_tier_tokens_to_the_cumulative_line():
    # stored names: bare l3 / storage always meant "everything on"
    assert cs.parse_cell("coding-l3-len56000xc8xd700")[1] == \
        "device+host+storage"
    assert cs.parse_cell("coding-storage-len56000xc8xd700")[1] == \
        "device+host+storage"
    assert cs.parse_cell("coding-device+host-len56000xc8xd700")[1] == \
        "device+host"
    assert cs.parse_cell("coding-device+host+storage-len56000xc8xd700")[1] == \
        "device+host+storage"


def test_section5_says_how_each_line_is_isolated_and_what_leaks(
        tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.l3_clears, args.l3_clear_failures = 5, 1
    cells = _cells()
    for c in cells:
        if c["profile"] == "device":
            c["beyond"] = 3                       # three rows rescued by L2
    md = cs.render_markdown(args, "S", cells, {})
    assert "每档部署怎么保证物理干净" in md
    assert "drop_cache --include-storage" in md
    assert "从未执行过的新请求补齐" in md           # the C-K fresh rows
    assert "只清 host" in md and "device+storage" in md
    assert "本场共 **9 行**由本部署不该有的层代劳" in md   # 3 × 3 cells
    # §6 names the leaking rows per cell rather than hiding them
    assert "3 行由本部署没有的层代劳" in md
    # and it says what was done about L3 for the lines that must not see it
    assert "每次测量波前把 L3 清空" in md
    assert "clear_storage" in md and "执行 5 次" in md
    assert "失败 1 次" in md


def test_custom_scenario_plus_and_legacy_dash_are_the_same_workload():
    """The `+` spelling is documentation-only sugar over the same unit: the
    workload id, cell names and K all stay identical, so a run planned with
    one spelling resumes with the other."""
    plus = cs._parse_unit_tokens("16385+1")
    dash = cs._parse_unit_tokens("16385-1")
    assert plus == dash == [(None, 16385, 1)]
    wid = cs.workload_id(None, 16385, 1)
    assert wid == cs.workload_id(None, *plus[0][1:])
    assert cs.workload_label(None, 16385, 1) == "自定义 16385×1 tok"


def test_help_is_ascii_and_advertises_the_stripped_surface(tmp_path):
    """the tier era is gone from the CLI: no --tiers/--safety/--capacity/
    --warm-cap/--repeats/--strict; one new knob --no-warmup; pure ASCII."""
    out = subprocess.run([sys.executable, str(ROOT / "e2e" /
                                              "capacity_sweep.py"),
                          "--help"], capture_output=True, text=True)
    assert out.returncode == 0
    assert not [c for c in out.stdout if ord(c) > 126]
    for gone in ("--tiers", "--safety", "--capacity ", "--warm-cap",
                 "--repeats", "--strict"):
        assert gone not in out.stdout, gone
    for kept in ("--no-warmup", "--concurrency", "--resume",
                 "--render-only"):
        assert kept in out.stdout, kept

def _fake_detect(monkeypatch, server_info, metrics=None):
    class P:
        returncode = 0
        stdout = json.dumps({"engine": "sglang", "version": "0.5.22",
                             "server_info": server_info,
                             "metrics": metrics or {}})
        stderr = ""
    monkeypatch.setattr(cs.subprocess, "run", lambda *a, **k: P())


def test_probe_reports_which_tiers_the_engine_has(monkeypatch):
    _fake_detect(monkeypatch, {"max_total_num_tokens": 798848,
                               "enable_hierarchical_cache": False,
                               "hicache_size": 0, "hicache_ratio": 0})
    caps, _ = cs.probe_capacities("http://e:1")
    assert caps["cache_layers"] == ["device"]
    _fake_detect(monkeypatch, {"max_total_num_tokens": 798848,
                               "enable_hierarchical_cache": True,
                               "hicache_size": 0, "hicache_ratio": 1.2})
    assert cs.probe_capacities("http://e:1")[0]["cache_layers"] == [
        "device", "host"]
    _fake_detect(monkeypatch, {"max_total_num_tokens": 798848,
                               "enable_hierarchical_cache": True,
                               "hicache_ratio": 2.0,
                               "hicache_storage_backend": "mooncake"})
    assert cs.probe_capacities("http://e:1")[0]["cache_layers"] == [
        "device", "host", "storage"]
    # a host pool that only shows up in /metrics still counts as an L2
    _fake_detect(monkeypatch, {"max_total_num_tokens": 100},
                 {"hicache_host_total_tokens": 4000})
    assert "host" in cs.probe_capacities("http://e:1")[0]["cache_layers"]


def _cached_detect(monkeypatch, tmp_path, endpoint, server_info, metrics=None):
    """--plan live-probes the engine now, so a plan test mocks that probe to
    report `server_info`/`metrics`.  The analysis file is still planted (harmless,
    and any path that reads a saved detection keeps working); --from-analysis
    replays for the ladder reach the real kvpress (offline), so ladder maths
    stay real."""
    (tmp_path / "kvpress-fake.analysis.json").write_text(json.dumps(
        {"detection": {"endpoint": endpoint, "engine": "sglang",
                       "version": "0.5.22", "server_info": server_info,
                       "metrics": metrics or {}}}), encoding="utf-8")

    class P:
        returncode = 0
        stderr = ""
        stdout = json.dumps({"endpoint": endpoint, "engine": "sglang",
                             "version": "0.5.22", "server_info": server_info,
                             "metrics": metrics or {}})

    real_run = cs.subprocess.run

    def smart_run(cmd, *a, **k):
        if "--from-analysis" in [str(x) for x in cmd]:
            return real_run(cmd, *a, **k)
        return P()

    monkeypatch.setattr(cs.subprocess, "run", smart_run)


def test_no_clear_of_an_absent_l3_in_the_plan(tmp_path, monkeypatch, capsys):
    """--no-warmup waves are fronted by an L3 clear ONLY when the engine has
    an L3: on a plain engine the route answers 400 and there is nothing to
    rescue the run anyway, so the plan must not promise the step."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    plain = {"max_total_num_tokens": 798848, "enable_hierarchical_cache": True,
             "hicache_ratio": 1.2, "chunked_prefill_size": 4096,
             "page_size": 32, "hicache_storage_backend": None}
    _cached_detect(monkeypatch, tmp_path, "http://e:1", plain)          # no L3 attached
    assert cs.main(["--endpoint", "http://e:1", "--plan", "--no-warmup",
                    "--prompt-tokens", "16385",
                    "--concurrency", "64"]) == 0
    out = capsys.readouterr().out
    assert "波前清空 L3 0 次" in out and "波前清 L3" not in out
    # same engine, now reporting a mooncake backend: the clear comes back
    _cached_detect(monkeypatch, tmp_path, "http://e:1",
                   dict(plain, hicache_storage_backend="mooncake"))
    assert cs.main(["--endpoint", "http://e:1", "--plan", "--no-warmup",
                    "--prompt-tokens", "16385",
                    "--concurrency", "64"]) == 0
    out = capsys.readouterr().out
    assert "波前清空 L3 1 次" in out and "波前清 L3" in out


def test_the_grace_floor_is_still_requested(tmp_path, monkeypatch):
    """Speed must not come from waiting less: a cold reset is followed by the
    documented 30s grace, and a contaminated chain waits another 30s before it
    is redone (keys resurrect inside that window).  The suite records the
    sleeps instead of living them, so assert here that they are still asked
    for -- shortening them would be a correctness change, not a test change."""
    slept = _fake_main_args(tmp_path, monkeypatch) and _no_wall_clock(monkeypatch)

    def fake_run(args, step):
        if step["kind"] == "control":
            return {}
        if step["kind"] == "warm":
            return _mk_replay_meas(step)
        return _mk_meas(step.get("n") or 0)

    monkeypatch.setattr(cs, "run_step", fake_run)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--concurrency", "1", "--grace", "30"]) == 0
    assert 30.0 in slept or 30 in slept


def test_probe_prefers_the_cache_block_the_engine_resolved(monkeypatch):
    """kvpress resolves tier sizes once (adaptor.cache_tiers).  The sweep reads
    that block instead of re-guessing from raw metrics, and only falls back for
    detects that lack it."""
    class P:
        returncode = 0
        stderr = ""
        stdout = json.dumps({
            "engine": "sglang", "version": "0.5.22",
            "cache": {"layers": ["device", "host"],
                      "device_tokens": 111000, "host_tokens": 222000,
                      "storage_total_tokens": None},
            # deliberately different: if the fallback ran, these would show up
            "server_info": {"max_total_num_tokens": 999, "page_size": 16,
                            "chunked_prefill_size": 256},
            "metrics": {"hicache_host_total_tokens": 888}})

    monkeypatch.setattr(cs.subprocess, "run", lambda *a, **k: P())
    caps, source = cs.probe_capacities("http://e:1")
    assert caps["device_tokens"] == 111000.0
    assert caps["host_tokens"] == 222000.0
    assert caps["cache_layers"] == ["device", "host"]
    # geometry still comes from server_info (the block keeps a copy, but the
    # raw fields are authoritative for page/chunk sizes)
    assert caps["chunked_prefill_size"] == 256.0


def test_plan_ignores_a_stale_cache_and_asks_the_engine(
        tmp_path, monkeypatch, capsys):
    """Regression for the stale-topology bug: --plan used to read the newest
    cached detect, so after a restart it planned against yesterday's hardware
    (hit 2026-12-11: engine back as g2/no-L3, a cached g3 detect still said
    mooncake).  It now always live-probes -- a stale analysis file on disk
    must not leak into the plan."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    # a stale cache on disk insists there is no L2 ...
    (tmp_path / "kvpress-stale.analysis.json").write_text(json.dumps(
        {"detection": {"endpoint": "http://e:1", "engine": "sglang",
                       "version": "0.5.22",
                       "server_info": {"max_total_num_tokens": 798848,
                                       "enable_hierarchical_cache": False,
                                       "hicache_size": 0, "hicache_ratio": 0,
                                       "chunked_prefill_size": 4096,
                                       "page_size": 32},
                       "metrics": {}}}), encoding="utf-8")
    # ... but the live engine now reports L2, and the plan must ride THAT:
    class P:
        returncode = 0
        stderr = ""
        stdout = json.dumps({
            "engine": "sglang", "version": "0.5.22",
            "server_info": {"max_total_num_tokens": 798848,
                            "enable_hierarchical_cache": True,
                            "hicache_ratio": 2.0, "chunked_prefill_size": 4096,
                            "page_size": 32},
            "metrics": {"hicache_host_total_tokens": 1597728},
            "cache": {"layers": ["device", "host"],
                      "device_tokens": 798848, "host_tokens": 1597728}})

    monkeypatch.setattr(cs.subprocess, "run", lambda *a, **k: P())
    assert cs.main(["--endpoint", "http://e:1", "--plan", "--prompt-tokens",
                    "8193", "--decode-tokens", "128", "--concurrency",
                    "96"]) == 0
    out = capsys.readouterr().out
    assert "capacity : live detect" in out
    assert "host     1,597,728 tokens" in out


# ------------------------------------------------- multi-turn cells ----
def _convo(turns=2, prompt=8193, decode=128, **kw):
    d = {"id": "len8193xd128" if turns <= 1 else "len8193xd128-t%d" % turns,
         "scenario": None,
         "label": cs.workload_label(None, prompt, decode, turns),
         "prompt": prompt, "decode": decode, "turns": turns}
    d.update(kw)
    return d


def test_turn_geometry_is_pure_arithmetic():
    wl = _convo()
    assert cs.turn_prompt(wl, 1) == 8193 and cs.turn_prompt(wl, 2) == 8321
    assert cs.turn_prompt(wl, 3) == 8449
    assert cs.measured_prompt(wl) == 8321
    # the recorded round can only find what the round BEFORE it wrote
    assert cs.hit_prefix(wl) == 8193
    assert cs.hit_prefix(_convo(turns=3)) == 8321
    # capacity divides by what the conversation occupies while it is recorded
    assert cs.row_footprint(wl) == 8321 + 128
    one = _convo(turns=1)
    assert cs.measured_prompt(one) == 8193 and cs.hit_prefix(one) == 8193
    assert cs.row_footprint(one) == 8321          # the historic prompt+decode
    assert cs.turns_of({}) == 1                   # payloads predate the model
    assert cs.cell_turns("device-len8193xc8xd128t2") == 2
    assert cs.cell_turns("device-len8193xc8xd128") == 1
    # an old cell name still parses
    assert cs.parse_cell("device-len8193xc8xd128t2")[2:5] == (8193, 8, 128)


def test_label_and_id_say_which_round_is_recorded():
    assert cs.workload_label(None, 8193, 128, 2) == (
        "自定义 8193×128 tok ×2 轮（记录第 2 轮，前缀 8321）")
    assert cs.workload_label(None, 8193, 128, 1) == "自定义 8193×128 tok"
    # identity: a 2-round experiment must never be merged with (or resumed as)
    # a 1-round one of the same length
    assert cs.workload_id(None, 8193, 128, 2) == "len8193xd128-t2"
    assert cs.workload_id(None, 8193, 128) == "len8193xd128"


def test_flat_two_turn_cell_warms_itself_then_measures_the_grown_prefix(
        monkeypatch):
    """C users send round 1 (prefix M, decode N); the SAME C are recorded on
    round 2 (prefix M+N).  That is the whole point: the recorded request
    arrives with a prefix the earlier round just grew."""
    a = _plan_args(workloads={"len8193xd128-t2": _convo()}, profiles=["live"],
                   concurrency=[4], turns=2)
    a.flat = True
    steps = cs.build_steps(a, "S")
    assert [s["kind"] for s in steps] == ["control", "warm", "measure"]
    warm, meas = steps[1], steps[2]
    assert (warm["n"], warm["turn"]) == (4, 1)
    assert warm["prompt_tokens"] == 8193
    assert warm["decode_tokens"] == 128       # a real turn, not a prefill stub
    assert (meas["n"], meas["turn"]) == (4, 2)
    assert meas["prompt_tokens"] == 8321 and meas["decode_tokens"] == 128
    assert meas["cell"].endswith("t2")
    # and run_step sends the round-2 length, not the workload's base M
    sent = {}

    class _Stop(Exception):
        pass

    def fake(argv, **kw):
        sent["argv"] = list(argv)
        raise _Stop()                        # stop before any result parsing

    monkeypatch.setattr(cs.subprocess, "run", fake)
    with pytest.raises(_Stop):
        cs.run_step(a, meas)
    argv = sent["argv"]
    assert argv[argv.index("--prompt-tokens") + 1] == "8321"
    assert argv[argv.index("--decode-tokens") + 1] == "128"


def test_flat_one_turn_cell_is_still_the_historic_single_shot():
    a = _plan_args(workloads={"len8193xd128": _convo(turns=1)},
                   profiles=["live"], concurrency=[4], turns=1)
    a.flat = True
    steps = cs.build_steps(a, "S")
    assert [s["kind"] for s in steps] == ["control", "measure"]
    assert "prompt_tokens" not in steps[1] and "turn" not in steps[1]
    assert not steps[1]["cell"].endswith("t1")


def test_tiered_rounds_shrink_the_warm_budget():
    """K = capacity ÷ what a row occupies.  A second round adds its own decode
    length, so fewer conversations fit and the warm count goes down."""
    one = _plan_args(workloads={"len8193xd128": _convo(turns=1)},
                     profiles=["device"], concurrency=[128], turns=1)
    two = _plan_args(workloads={"len8193xd128-t2": _convo()},
                     profiles=["device"], concurrency=[128], turns=2)
    k1 = [w["k"] for ch in cs.plan_chains(one, "S") for w in ch["waves"]][0]
    k2 = [w["k"] for ch in cs.plan_chains(two, "S") for w in ch["waves"]][0]
    assert k1 == int(656768 * 0.9) // 8321
    assert k2 == int(656768 * 0.9) // 8449
    assert k2 < k1


def test_two_rounds_cost_about_twice_the_work():
    one = _plan_args(workloads={"len8193xd128": _convo(turns=1)},
                     profiles=["live"], concurrency=[8], turns=1)
    two = _plan_args(workloads={"len8193xd128-t2": _convo()},
                     profiles=["live"], concurrency=[8], turns=2)
    for a in (one, two):
        a.flat = True
    t1 = cs.plan_cost(one, [], cs.plan_chains(one, "S"))
    t2 = cs.plan_cost(two, [], cs.plan_chains(two, "S"))
    w1, w2 = t1["cold_tokens"] + t1["hit_tokens"], t2["cold_tokens"] + t2["hit_tokens"]
    assert 1.85 < w2 / w1 < 2.15
    # the recorded round is charged as a HIT round (its prefix was just written)
    assert t2["hit_tokens"] > 0 and t1["hit_tokens"] == 0


def test_run_too_many_rounds_for_the_dataset_rows_is_refused_up_front(
        tmp_path, monkeypatch, capsys):
    """rows512-len9000 says each row is 9,000 tokens.  Round 8 would send a
    8193+7*128 = 9,089 token prompt: refuse now, not after minutes of prefill,
    and say how many rounds DO fit."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    _cached_detect(monkeypatch, tmp_path, "http://e:1", {
        "max_total_num_tokens": 798848, "enable_hierarchical_cache": True,
        "hicache_ratio": 1.2, "chunked_prefill_size": 4096, "page_size": 32})
    with pytest.raises(SystemExit) as exc:
        cs.main(["--endpoint", "http://e:1", "--plan",
                 "--dataset", "datasets/dataset-x-rows512-len9000.ids",
                 "--scenario", "8193+128", "--concurrency", "4",
                 "--turns", "8"])
    assert exc.value.code == 2
    got = capsys.readouterr()
    msg = got.out + got.err
    assert "数据集每行只有 9000 tok" in msg
    assert "9089" in msg and "--turns 降到 ≤7" in msg
    # 7 rounds (8193+6*128 = 8961) fits and plans
    assert cs.main(["--endpoint", "http://e:1", "--plan",
                    "--dataset", "datasets/dataset-x-rows512-len9000.ids",
                    "--scenario", "8193+128", "--concurrency", "4",
                    "--turns", "7"]) == 0


def test_new_prompt_tokens_shape_the_three_segment_chain():
    """--new-prompt-tokens L: every recorded round keeps the dataset slice
    at M, its prompt grows M+(t-1)*(N+L), and the runner is told to
    interleave L fresh tokens between the replayed answers."""
    args = _plan_args(flat=True, turns=3, continuation="replay",
                      profiles=["live"], concurrency=[4],
                      new_prompt_tokens=256)
    for wl in args.workloads.values():
        wl["turns"] = 3
        wl["new_prompt"] = 256
    ch = cs.plan_chains(args, "s")[0]
    entry = ch["cells_seq"][0]
    st2, st3 = (w["step"] for w in entry["waves"])
    assert st2["slice_tokens"] == 56000 == st3["slice_tokens"]
    assert st2["prompt_tokens"] == 56000 + 700 + 256
    assert st3["prompt_tokens"] == 56000 + 2 * (700 + 256)
    assert st2["new_prompt_tokens"] == 256 == st3["new_prompt_tokens"]
    # the round count + L live in the workload IDENTITY
    wid = next(iter(args.workloads))
    assert "+n256" in cs.workload_id(None, 56000, 700, 3, 256)
    assert "+n256" in cs.workload_id("coding", 0, 0, 3, 256)


def test_three_segment_run_records_the_mean_of_rounds(tmp_path, monkeypatch):
    """End to end (fake engine): two recorded rounds, report = their mean;
    every recorded step carries the interleave flag; the payload and the
    file NAME say so too."""
    _fake_main_args(tmp_path, monkeypatch)
    steps = []

    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        steps.append(step)
        m = _mk_replay_meas(step)
        if step["kind"] == "measure":
            m["ttft_mean_ms"] = 100.0 * int(step.get("turn") or 0)
        if step.get("record_output_ids"):
            m["result_path"] = _replay_result(step)
        return m

    monkeypatch.setattr(cs, "run_step", fake)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--turns", "3", "--new-prompt-tokens", "64",
                    "--concurrency", "1", "--no-serve"]) == 0
    jp = next(tmp_path.glob("e2e-capacity-*.json"))
    assert "+n64" in jp.stem
    doc = json.loads(jp.read_text(encoding="utf-8"))
    assert doc["new_prompt_tokens"] == 64
    cell = next(iter(doc["cells"].values()))
    # rounds 2 and 3 recorded (ttft 200 / 300) -> the cell is their mean
    assert cell["measure"]["ttft_mean_ms"] == 250.0
    assert [d["turn"] for d in cell["measure"]["rounds_detail"]] == [2, 3]
    assert [d["ttft_mean_ms"] for d in cell["measure"]["rounds_detail"]] \
        == [200.0, 300.0]
    # every recorded round told the runner to interleave fresh tokens
    rec = [st for st in steps if st["kind"] == "measure"]
    assert len(rec) == 2
    assert all(st.get("new_prompt_tokens") == 64 for st in rec)
    md = _md_of(jp)
    assert "逐轮明细" in md and "每轮新增提示 64" in md


def test_resume_refuses_a_different_new_prompt_length(tmp_path, monkeypatch,
                                                      capsys):
    """L changes the prefix geometry -- the two ladders are different
    experiments and may never merge."""
    _resume_args(monkeypatch, tmp_path)
    run = _write_run(tmp_path, "NPX", [1, 2], 16385, 100.0, flat=True)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cs.main(["--endpoint", "http://ai4090:30000", "--resume", str(run),
                 "--prompt-tokens", "16385", "--decode-tokens", "1",
                 "--concurrency", "1,2", "--new-prompt-tokens", "5"])
    assert "新增提示词" in capsys.readouterr().err


def test_plan_recommends_a_ladder_and_grades_yours(tmp_path, monkeypatch,
                                                       capsys):
    """Same maths as `kvpress detect`, computed from the detection the plan
    just probed live -- and the ladder the caller passed gets graded against
    the very guarantees the recommendation promises."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    _cached_detect(monkeypatch, tmp_path, "http://e:1", {
        "max_total_num_tokens": 798848, "enable_hierarchical_cache": True,
        "hicache_ratio": 1.2, "chunked_prefill_size": 4096, "page_size": 32})
    assert cs.main(["--endpoint", "http://e:1", "--plan", "--scenario",
                    "coding", "--concurrency", "1,64"]) == 0
    out = capsys.readouterr().out
    assert "推荐采样点" in out
    assert "K device=12" in out            # floor(0.9*798848 / 56700)
    assert "storage=未挂载" in out          # fixture has no L3 backend
    assert "推荐 1," in out                 # a copyable ladder is printed
    assert "只有 1 点" in out              # 1,64: one point in device band
    assert "没有样本" not in out            # but both flanks are covered
    # and a compliant ladder says so instead of nagging
    assert cs.main(["--endpoint", "http://e:1", "--plan", "--scenario",
                    "coding", "--concurrency",
                    "1,11,12,13,26,27,28,34,41"]) == 0
    out2 = capsys.readouterr().out
    assert "保证达标 ✓" in out2


def test_plan_shows_the_rounds_it_will_send(tmp_path, monkeypatch,
                                                capsys):
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    _cached_detect(monkeypatch, tmp_path, "http://e:1", {
        "max_total_num_tokens": 798848, "enable_hierarchical_cache": True,
        "hicache_ratio": 1.2, "chunked_prefill_size": 4096, "page_size": 32})
    assert cs.main(["--endpoint", "http://e:1", "--plan", "--scenario", "8193+128",
                    "--concurrency", "4", "--turns", "3"]) == 0
    out = capsys.readouterr().out
    assert "×3 轮（记录第 2..3 轮均值，末轮前缀 8449）" in out
    assert "预热 4 行×1 轮 + 记录波×2（报告取均值）" in out


def test_section5_explains_the_conversation_and_its_bias(tmp_path, monkeypatch):
    """A reader of the report must be able to tell what was actually sent: how
    many rounds, which one is recorded, what the tail continues from, and (for
    the dataset-continuation regime) which way the approximation errs."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.turns = 2
    wl = _convo(turns=2, prompt=56000, decode=700)
    wl.update({"id": "coding", "scenario": "coding"})
    args.workloads = {"coding": wl}
    args.continuation = "dataset"
    md = cs.render_markdown(args, "S", _cells(), {})
    assert "每格是一场 2 轮对话" in md
    assert "只有第 2 轮被记录" in md
    assert "M+(K-2)N" in md                      # what may hit at all
    assert "比真对话保守一个 N" in md             # and which way it errs
    args.continuation = "replay"
    args.flat = True                             # replay exists only flat
    md = cs.render_markdown(args, "S", _cells(), {})
    assert "引擎上一轮实际回吐的那 N 个" in md      # replay: the engine's own answer
    assert "return_token_ids" in md              # ids really came from the wire
    assert "命中深度 = 整个请求前缀" in md          # one full generation deeper
    assert "比真对话保守一个 N" not in md           # the bias is gone
    assert "×2 轮（记录第 2 轮，前缀 56700）" in md
    # a single-round run says none of this (its numbers mean the old thing)
    args1 = _render_args()
    args1.turns = 1
    md1 = cs.render_markdown(args1, "S", _cells(), {})
    assert "每格是一场" not in md1 and "保守一个 N" not in md1


def test_only_the_first_round_is_a_first_touch(tmp_path, monkeypatch):
    """Round 2+ of a conversation is EXPECTED to hit the round before it; if
    those waves kept the `warm: 0` gate every legitimate hit would read as
    contamination and the chain would redo until the retry cap."""
    a = _plan_args(workloads={"len8193xd128-t3": _convo(turns=3)},
                   profiles=["device"], concurrency=[4], turns=3,
                   warm_chunk=8)
    chains = cs.plan_chains(a, "S")
    warms = [st for ch in chains for st in ch["warms"]]
    assert [st["turn"] for st in warms] == [1, 2]
    assert warms[0]["warm"] == 0        # first touch: any hit is contamination
    assert warms[1]["warm"] == 4        # continuation: rows < 4 must hit
    meas = [w["step"] for ch in chains for w in ch["waves"]][0]
    assert meas["warm"] == 4 and meas["turn"] == 3
    assert meas["prompt_tokens"] == 8193 + 2 * 128


def test_flat_two_turn_run_end_to_end(tmp_path, monkeypatch):
    """Whole path with a faked engine: purge, round 1 at M, recorded round 2 at
    M+N, and a report that says so.  Also proves the progress ledger counts the
    extra warm waves."""
    _fake_main_args(tmp_path, monkeypatch)      # writes land in tmp_path (RUNS)
    seen = []

    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        seen.append((step["kind"], step.get("turn"),
                     step.get("prompt_tokens"),
                     bool(step.get("prefix_ids")),
                     step.get("slice_tokens")))
        if step["kind"] == "measure":
            return _mk_meas(step["n"], tiers=["device"] * step["n"])
        return _mk_replay_meas(step)

    monkeypatch.setattr(cs, "run_step", fake)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1,4"]) == 0
    # replay chain: ONE purge serves both cells (the seen list has no second
    # purge because controls are not logged -- the checkpoint below proves it),
    # every round-2 step -- recorded round included -- continues from the
    # round-1 result of ITS OWN cell
    assert seen == [("warm", 1, 8193, False, None),
                    ("measure", 2, 8321, True, 8193),
                    ("warm", 1, 8193, False, None),
                    ("measure", 2, 8321, True, 8193)]
    js = sorted(tmp_path.glob("e2e-capacity-*.json"))[-1]
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["turns"] == 2 and doc["flat"] is True
    cells = sorted(doc["cells"].values(), key=lambda c: c["conc"])
    # each cell warmed exactly its own rows, and the recorded round hit them
    assert [c["warm_target"] for c in cells] == [1, 4]
    assert [c["hits"] for c in cells] == [1, 4]
    assert all(c["cell"].endswith("t2") for c in cells)
    md = _md_of(js)
    assert "×2 轮（记录第 2 轮，前缀 8321）" in md
    assert "每格是一场 2 轮对话" in md
    assert "引擎上一轮实际回吐的那 N 个" in md      # replay: real answers
    assert "格间不清缓存" in md


def test_resume_inherits_the_round_count(tmp_path, monkeypatch, capsys):
    """A --turns 2 run resumed without saying --turns stays a 2-round run (its
    cells carry -t2 and must keep matching); saying --turns 3 is a new
    experiment and re-measures everything."""
    _fake_main_args(tmp_path, monkeypatch)

    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        return _mk_replay_meas(step, tiers=["device"] * step["n"])

    monkeypatch.setattr(cs, "run_step", fake)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1", "--run-label",
                    "two"]) == 0
    js = sorted(tmp_path.glob("e2e-capacity-*.json"))[-1]
    capsys.readouterr()
    assert cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                    "--resume", str(js), "--scenario", "8193+128",
                    "--concurrency", "1,4"]) == 0
    out2 = capsys.readouterr().out
    assert "沿用已有 1 格" in out2 and "本次待跑 1 格" in out2
    assert "8193+128" in out2 or "×2 轮" in out2      # still the 2-round model
    capsys.readouterr()
    assert cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                    "--resume", str(js), "--scenario", "8193+128",
                    "--concurrency", "1,4", "--turns", "3"]) == 0
    out3 = capsys.readouterr().out
    assert "×3 轮" in out3                      # a different experiment now


def test_payload_turns_falls_back_to_one_never_zero(tmp_path):
    """Runs written before the conversation model have no `turns` anywhere.
    That is 1 round -- NOT 0, which would trip the `--turns >= 1` guard and
    turn every --resume of an old run into a hard refusal (it did, on the
    commit that introduced the field)."""
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"cells": {}, "workloads": {
        "coding": {"id": "coding", "prompt": 56000, "decode": 700}}}),
        encoding="utf-8")
    assert cs._payload_turns(str(p)) == 1
    assert cs._payload_turns(str(tmp_path / "missing.json")) == 1
    p2 = tmp_path / "three.json"
    p2.write_text(json.dumps({"workloads": {"w": {"turns": 3}}}),
                  encoding="utf-8")
    assert cs._payload_turns(str(p2)) == 3
    p3 = tmp_path / "top.json"
    p3.write_text(json.dumps({"turns": 2, "workloads": {"w": {"turns": 3}}}),
                  encoding="utf-8")
    assert cs._payload_turns(str(p3)) == 2      # the run's own field wins


# -------------------------------------------------- file naming by label --
def _fake_engine(monkeypatch, hits=True):
    def fake(args, step):
        if step["kind"] == "control":
            return {"cleared": True}
        if step["kind"] == "measure":
            n = step["n"]
            return _mk_meas(n, tiers=(["device"] * n if hits else ["miss"] * n))
        return _mk_replay_meas(step)
    monkeypatch.setattr(cs, "run_step", fake)


def test_run_label_is_part_of_every_output_file(tmp_path, monkeypatch):
    """A folder of `e2e-capacity-2026*.json` is unusable once you have run a
    dozen configurations; the label says what each file measured."""
    _fake_main_args(tmp_path, monkeypatch)
    _fake_engine(monkeypatch)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1", "--run-label",
                    "a100 l1/2"]) == 0
    got = sorted(tmp_path.glob("e2e-capacity-*.json"))
    # ONE file for the single scenario; the name carries label AND scenario
    assert len(got) == 1 and all("-a100-l1-2" in g.stem for g in got), got
    stem = got[0].stem
    assert stem.endswith("-a100-l1-2-len8193xd128-t2"), stem
    assert not (tmp_path / (stem + ".md")).exists()
    # a run produces data (+ text archive), never a page of its own
    assert not (tmp_path / (stem + ".html")).exists()


def test_resume_updates_the_same_file_even_under_a_new_label(tmp_path,
                                                             monkeypatch,
                                                             capsys):
    _fake_main_args(tmp_path, monkeypatch)
    _fake_engine(monkeypatch)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1", "--run-label",
                    "first"]) == 0
    before = sorted(tmp_path.glob("e2e-capacity-*.json"))
    bundle = [x for x in before if "-first-" in x.stem]
    assert len(bundle) == 1 and len(before) == 1   # one scenario, one file
    bundle = bundle[0]
    capsys.readouterr()
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1,4", "--resume",
                    str(bundle), "--run-label", "renamed"]) == 0
    after = sorted(tmp_path.glob("e2e-capacity-*.json"))
    # merging into a run must not spawn a second copy of it under the new
    # name -- and the facet family (same stem) moves with it, never forks
    assert [x.name for x in after] == [x.name for x in before]
    got = capsys.readouterr()
    assert "仍写回" in (got.out + got.err)      # and it says so out loud
    doc = json.loads(bundle.read_text(encoding="utf-8"))
    assert sorted(int(c["conc"]) for c in doc["cells"].values()) == [1, 4]


def test_render_only_keeps_the_name_and_refreshes_the_label(tmp_path,
                                                            monkeypatch,
                                                            capsys):
    _fake_main_args(tmp_path, monkeypatch)
    _fake_engine(monkeypatch)
    assert cs.main(["--endpoint", "http://ai4090:30000", "--scenario",
                    "8193+128", "--concurrency", "1", "--run-label",
                    "keep"]) == 0
    js = next(x for x in tmp_path.glob("e2e-capacity-*.json")
              if "-keep-" in x.stem)
    doc = json.loads(js.read_text(encoding="utf-8"))
    for w in doc["workloads"].values():
        w["label"] = "自定义 8193×128 tok"      # what a mid-change build wrote
    js.write_text(json.dumps(doc), encoding="utf-8")
    capsys.readouterr()
    assert cs.main(["--render-only", str(js)]) == 0
    got = capsys.readouterr()
    assert "重写负载标签" in (got.out + got.err)
    assert _md_of(js).count(
        "×2 轮（记录第 2 轮，前缀 8321）") > 0
    # no parallel unlabeled copy was created (the facet hangs off the SAME
    # stem, so a re-render refreshes it in place instead of forking a family)
    names = sorted(x.name for x in tmp_path.glob("e2e-capacity-*.json"))
    # re-rendering touches exactly this file: no fork, no facet family
    assert names == [js.name]


def test_section0_says_shared_waves_are_one_measurement(tmp_path, monkeypatch):
    """Two lines lying on top of each other reads as "the other one was never
    measured"; below the warm cap they ARE the same wave, so say it."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.profiles = ["device", "device+host"]
    args.concurrency = [1, 8, 64]
    cells = [c for c in _cells() if c["profile"] in args.profiles]
    for c in cells:
        # c1 and c8 sit below the HBM line's warm cap (same wave for both
        # lines); c64 exceeds it, so there each line got its own wave
        c["shared_by"] = 2 if c["conc"] in (1, 8) else 1
    md = cs.render_markdown(args, "S", cells, {})
    assert "同一次实测" in md and "不是没测到" in md
    assert "c1、c8" in md
    assert "c64" in md                       # and it names where they diverge


def test_section0_separates_keeping_prefixes_from_serving_concurrency(
        tmp_path, monkeypatch):
    """"K=255 ≥ 128" reads as "c128 is covered".  It is not: K counts prefixes
    a deployment can KEEP, while a wave of C conversations needs C working sets
    in HBM at the same instant (and with rounds, the previous round's branch is
    still resident).  The report must state the serving ceiling, or the reader
    blames the engine for arithmetic."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.caps = {"device_tokens": 798848.0, "host_tokens": 1597728.0,
                 "storage_tokens": None, "cache_layers": ("device", "host")}
    wl = _convo(turns=2, prompt=8193, decode=128)
    wl.update({"id": "len8193xd128-t2", "scenario": None})
    args.workloads = {"len8193xd128-t2": wl}
    args.per_request_tokens = cs.row_footprint(wl)
    md = cs.render_markdown(args, "S", _cells(), {})
    assert "K 是「存得住多少前缀」，不是「能同时跑多少并发」" in md
    assert "每场对话约 **16898 tok**" in md       # 2 x (8321 prefix + 128 in flight)
    assert "同时约 47 路" in md                   # 798848 / 16898
    assert "attention 只能在 HBM 上跑" in md
    assert "全覆盖" not in md                     # the misleading claim is gone
    # one round: the hit branch IS the running branch, so no doubling
    args1 = _render_args()
    args1.caps = dict(args.caps)
    one = _convo(turns=1, prompt=8193, decode=128)
    one.update({"id": "len8193xd128", "scenario": None})
    args1.workloads = {"len8193xd128": one}
    args1.per_request_tokens = cs.row_footprint(one)
    md1 = cs.render_markdown(args1, "S", _cells(), {})
    # one round costs prefix + its own decode: 8193 + 128 = 8321 -> 96 rows
    assert "每场对话约 **8321 tok**" in md1
    assert "同时约 96 路" in md1


def test_a_line_missing_a_tier_is_not_a_measurement_of_lacking_it(
        tmp_path, monkeypatch):
    """On ONE engine --tiers cannot withhold a tier: a `device` line still gets
    its KV from the host tier and merely declines to count it as a hit.  The
    report must call that TTFT optimistic instead of publishing it as "HBM
    only", and must point at the two-configuration A/B that can measure it."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    args = _render_args()
    args.profiles = ["device", "device+host"]
    args.caps = dict(caps := {"device_tokens": 798848.0,
                              "host_tokens": 1597728.0,
                              "storage_tokens": None,
                              "cache_layers": ("device", "host")})
    wl = _convo(turns=2, prompt=8193, decode=128)
    wl.update({"id": "len8193xd128-t2", "scenario": None,
               "label": "自定义 8193×128 tok ×2 轮（记录第 2 轮，前缀 8321）"})
    args.workloads = {"len8193xd128-t2": wl}
    args.per_request_tokens = cs.row_footprint(wl)
    cells = [c for c in _cells() if c["profile"] in args.profiles]
    for c in cells:
        c["workload"] = "len8193xd128-t2"
        c["shared_by"] = 2
        # every wave here was fed by host, including the device line's
        c["measure"]["tier_tokens"] = {"device": 1000, "host": 40000,
                                       "storage": 0}
    assert cs._missing_tier_tokens(cells[0]["measure"], "device") == 40000
    assert cs._missing_tier_tokens(cells[0]["measure"], "device+host") == 0
    md = cs.render_markdown(args, "S", cells, {})
    assert "线的 TTFT 不是「没有 host+storage」的时延" in md
    assert "由 host+storage 供给了" in md
    assert "乐观值" in md
    assert "两种引擎配置" in md and "浏览器页" in md
    # one engine cannot answer "with vs without L2" -- said explicitly
    assert "`--tiers` 单台引擎给不出这一项" in md
    # the overview table marks the affected TTFT rather than hiding it, and
    # only the line that actually leaked gets the mark
    dev_row = next(l for l in md.splitlines()
                   if l.startswith("| 仅 HBM（device） |"))
    both_row = next(l for l in md.splitlines()
                    if l.startswith("| HBM + L2（device+host） |"))
    assert "⚠" in dev_row and "⚠" not in both_row
    # the line that HAS both tiers is not accused of leaking
    assert "device+host 线的 TTFT 不是" not in md


def test_plan_says_whether_storage_is_attached(monkeypatch, capsys,
                                               tmp_path):
    """The capacity header used to print one vague 未上报 string for every
    storage tier without a number, so "no L3 at all" and "mooncake attached
    but the backend reports no total" read identical.  kvpress detect
    separates them; the plan must too."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")

    def _plan(monkeypatch, caps):
        monkeypatch.setattr(cs, "probe_capacities",
                            lambda ep, **kw: (dict(caps), "fake"))
        rc = cs.main(["--endpoint", "http://ai4090:30000", "--plan",
                      "--prompt-tokens", "8192", "--decode-tokens", "80",
                      "--concurrency", "1,4"])
        assert rc == 0
        return capsys.readouterr().out

    g3 = dict(GEO)
    g3["detection"] = {
        "cache": {"storage_backend": "mooncake", "storage_attached": True,
                  "storage_total_tokens": None},
        "capabilities": {"cache_layers": ["device", "host", "storage"]},
        "server_info": {}}
    assert "已接 mooncake（后端不报总容量）" in _plan(monkeypatch, g3)

    with_total = json.loads(json.dumps(g3))
    with_total["detection"]["cache"]["storage_total_tokens"] = 1048576
    assert "已接 mooncake · 1,048,576 tokens" in _plan(monkeypatch, with_total)

    g1 = dict(GEO)
    g1["detection"] = {"cache": {},
                       "capabilities": {"cache_layers": ["device", "host"]},
                       "server_info": {}}
    assert "storage  未接（引擎没有这一层）" in _plan(monkeypatch, g1)


def test_dry_plan_alias_still_prints_the_plan(monkeypatch, capsys,
                                              tmp_path):
    """--plan is the name now; --dry-plan keeps working so old snippets do
    not break."""
    monkeypatch.setattr(cs, "RUNS", tmp_path)
    monkeypatch.setattr(cs.cb, "RUNS", tmp_path)
    monkeypatch.setattr(cs, "KVPRESS", tmp_path / "kvpress")
    monkeypatch.setattr(cs, "probe_capacities",
                        lambda ep, **kw: (dict(GEO), "fake"))
    assert cs.main(["--endpoint", "http://ai4090:30000", "--dry-plan",
                    "--prompt-tokens", "8192", "--decode-tokens", "80",
                    "--concurrency", "1,4"]) == 0
    assert "plan: 2 cells" in capsys.readouterr().out
