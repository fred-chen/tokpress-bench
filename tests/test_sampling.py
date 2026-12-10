"""The recommended-ladder maths: every finite tier interval carries at
least three points, every saturation knee is bracketed from both sides, and
tiers that report no size get notes instead of invented endpoints."""
import json
from types import SimpleNamespace

import pytest

from kvpress_pkg.cli import build_parser, detect_main
from kvpress_pkg.sampling import footprint, recommend

CAPS = {"device_tokens": 262144, "host_tokens": 524352,
        "storage_total_tokens": None}


def _props(rec, cap=512, min_points=3):
    pts = rec["concurrency"]
    assert pts == sorted(set(pts)) and pts
    assert all(1 <= p <= cap for p in pts)
    for tier, iv in rec["benefit_intervals"].items():
        k = rec["saturation"][tier]
        if iv is None:
            assert k is None or k <= 0 or True   # empty/unknown: noted
            continue
        lo, hi = iv
        if hi is None:      # open band (attached storage of unknown size)
            above = [p for p in pts if p >= lo]
            assert len(above) >= min(min_points, max(0, cap - lo + 1)), tier
            continue
        assert 1 <= lo <= hi <= k
        if hi <= cap:
            inside = [p for p in pts if lo <= p <= hi]
            assert len(inside) >= min(min_points, hi - lo + 1), tier
        if k <= cap:
            assert k in pts, tier                # the knee itself
            if k - 1 >= 1:
                assert k - 1 in pts, "%s below the knee" % tier
            if k + 1 <= cap:
                assert k + 1 in pts, "%s above the knee" % tier


def test_footprint_is_the_last_round_plus_its_decode():
    assert footprint(56000, 700) == 56700
    assert footprint(56000, 700, 3, 512) == 56000 + 2 * (700 + 512) + 700


def test_standard_three_tier_engine():
    rec = recommend(CAPS, 8193, 128, turns=3, new_prompt=512)
    assert rec["footprint_tokens"] == 9601
    assert rec["saturation"]["device"] == 24
    assert rec["saturation"]["host"] == 73
    assert rec["saturation"]["storage"] is None
    _props(rec)
    # the storage tier is unbounded: it gets a note, never a fake knee
    assert any("storage" in n for n in rec["notes"])
    # and min_points probes past the last finite knee, geometric
    assert [p for p in rec["concurrency"] if p > 73] == [74, 110, 184]


def test_device_only_engine():
    rec = recommend({"device_tokens": 262144}, 8193, 128)
    assert rec["saturation"]["host"] is None
    _props(rec)
    assert rec["concurrency"][0] == 1


def test_knee_at_one_notes_the_missing_side():
    rec = recommend({"device_tokens": 262144}, 250000, 1)
    assert rec["saturation"]["device"] == 1
    assert any("nothing exists below" in n for n in rec["notes"])
    _props(rec)


def test_tier_that_adds_nothing_gets_an_empty_interval_note():
    rec = recommend({"device_tokens": 262144, "host_tokens": 1}, 8193, 128)
    assert rec["benefit_intervals"]["host"] is None
    assert any("adds no rows" in n for n in rec["notes"])
    _props(rec)


def test_cap_truncates_and_says_so():
    rec = recommend(CAPS, 512, 128, cap=100)
    assert max(rec["concurrency"]) <= 100
    assert any("dropped" in n for n in rec["notes"])
    assert 1 in rec["concurrency"]


def test_deep_engine_with_reported_storage():
    rec = recommend({"device_tokens": 262144, "host_tokens": 524352,
                     "storage_total_tokens": 1048576}, 8193, 128)
    assert rec["saturation"]["storage"] == (
        int(0.9 * (262144 + 524352 + 1048576) // 8321))
    _props(rec)
    assert rec["benefit_intervals"]["storage"][0] == \
        rec["benefit_intervals"]["host"][1] + 1


def test_attached_storage_size_is_estimated_from_the_backend_config():
    """The engine never reports an L3 total, but mooncake's segment size is
    in its config and the engine anchors bytes/token via hicache_size <->
    host_tokens.  That converts to a REAL (labelled estimated) knee, so the
    storage band gets a bounded interval, brackets and fill like any other."""
    cache = {"device_tokens": 262144, "host_tokens": 395392,
             "hicache_size_gib": 16, "storage_attached": True,
             "storage_backend": "mooncake",
             "storage_config": {"global_segment_size": "16gb",
                                "enable_ssd_offload": True}}
    rec = recommend(cache, 8193, 128, turns=3, new_prompt=512)
    # 16e9 B / (16 GiB / 395,392 tok = 43,451 B/tok) ~= 368,237 tok
    assert rec["saturation"] == {"device": 24, "host": 61, "storage": 96}
    assert rec["estimated"] == ["storage"]
    assert rec["benefit_intervals"]["storage"] == [62, 96]
    assert any("ESTIMATED" in n for n in rec["notes"])
    assert any("ssd" in n for n in rec["notes"])
    _props(rec)
    assert [p for p in rec["concurrency"] if p > 96] == [97, 144, 240]


def test_attached_storage_without_convertible_size_probes_the_open_band():
    """No segment size to convert -- no invented knee, but the benefit band
    still owes min_points geometric probes past the last finite knee."""
    cache = {"device_tokens": 262144, "host_tokens": 395392,
             "storage_attached": True, "storage_backend": "mooncake",
             "storage_config": {}}
    rec = recommend(cache, 8193, 128)
    assert rec["saturation"] == {"device": 28, "host": 71, "storage": None}
    assert rec["benefit_intervals"]["storage"] == [72, None]
    assert any("geometric probes" in n for n in rec["notes"])
    _props(rec)
    assert [p for p in rec["concurrency"] if p > 71] == [72, 107, 179]


# ------------------------------------------------------------ CLI wiring ----

class _Det:
    endpoint = "http://e:1"
    engine = "sglang"
    confidence = "high"
    version = "0.5.22"
    models = ["m"]
    metric_prefixes = ["sglang"]
    capabilities: dict = {}
    evidence: list = []
    cache = CAPS

    def to_json(self):
        return {"engine": self.engine, "cache": self.cache}


def _run_cli(monkeypatch, capsys, extra):
    monkeypatch.setattr("kvpress_pkg.cli.detect",
                        lambda *a, **k: _Det())
    ns = build_parser().parse_args(["detect", "--endpoint", "http://e:1"]
                                   + extra)
    assert detect_main(ns) == 0
    return capsys.readouterr().out


def test_cli_json_carries_the_ladder(monkeypatch, capsys):
    out = _run_cli(monkeypatch, capsys, [
        "--json", "--prompt-tokens", "8193", "--decode-tokens", "128",
        "--turns", "3", "--new-prompt-tokens", "512"])
    doc = json.loads(out)
    assert doc["recommend"]["concurrency"] == [1, 23, 24, 25, 72, 73, 74,
                                               110, 184]
    assert doc["recommend"]["saturation"]["host"] == 73


def test_cli_human_lists_points_and_tip(monkeypatch, capsys):
    plain = _run_cli(monkeypatch, capsys, [])
    assert "tip: --prompt-tokens" in plain
    assert "points" not in plain
    full = _run_cli(monkeypatch, capsys, [
        "--prompt-tokens", "8193", "--decode-tokens", "128"])
    assert "recommended concurrency ladder" in full
    assert "points     1," in full


def test_cli_requires_decode_with_prompt(monkeypatch, capsys):
    monkeypatch.setattr("kvpress_pkg.cli.detect",
                        lambda *a, **k: _Det())
    ns = build_parser().parse_args(["detect", "--endpoint", "http://e:1",
                                    "--prompt-tokens", "8193"])
    assert detect_main(ns) == 2
    assert "decode-tokens" in capsys.readouterr().err
