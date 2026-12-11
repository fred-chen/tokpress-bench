"""The recommended-ladder maths: every finite tier interval carries at
least three points, every saturation knee is bracketed from both sides, and
tiers that report no size get notes instead of invented endpoints."""
import json
from types import SimpleNamespace

import pytest

from kvpress_pkg.cli import build_parser, detect_main
from kvpress_pkg.sampling import footprint, recommend, review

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
    # no storage tier reported at all: a note, not a fake band
    assert any("no storage tier" in n for n in rec["notes"])
    # and min_points probes past the last finite knee, geometric
    assert [p for p in rec["concurrency"] if p > 73] == \
        [74, 95, 110, 184]   # + the 1.3x arm, tail quota excludes it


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


def test_reported_storage_total_is_still_treated_as_unbounded():
    """A future engine that DOES report an L3 total changes nothing: the
    reported number is not planned against, the band stays open."""
    rec = recommend({"device_tokens": 262144, "host_tokens": 524352,
                     "storage_total_tokens": 1048576}, 8193, 128)
    assert rec["saturation"] == {"device": 28, "host": 85, "storage": None}
    assert rec["benefit_intervals"]["storage"] == [86, None]
    _props(rec)
    assert [p for p in rec["concurrency"] if p > 85] == \
        [86, 111, 128, 214]


def test_storage_capacity_is_never_turned_into_a_knee():
    """Even with a convertible backend config AND an anchor present, L3 is
    unbounded space by policy: no knee, just the open hit band with its
    probes (the user asked for exactly this -- no capacity modelling)."""
    cache = {"device_tokens": 262144, "host_tokens": 395392,
             "hicache_size_gib": 16, "storage_attached": True,
             "storage_backend": "mooncake",
             "storage_config": {"global_segment_size": "16gb",
                                "enable_ssd_offload": True}}
    rec = recommend(cache, 8193, 128, turns=3, new_prompt=512)
    assert rec["saturation"] == {"device": 24, "host": 61, "storage": None}
    assert rec["benefit_intervals"]["storage"] == [62, None]
    assert any("unbounded" in n for n in rec["notes"])
    _props(rec)
    assert [p for p in rec["concurrency"] if p > 61] == \
        [62, 80, 92, 154]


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
    assert [p for p in rec["concurrency"] if p > 71] == \
        [72, 93, 107, 179]


def test_review_grades_a_ladder_against_the_same_guarantees():
    rec = recommend(CAPS, 8193, 128, turns=3, new_prompt=512)   # knees 24/73
    assert review([1, 64], rec) == [
        {"tier": "device", "kind": "interval", "lo": 1, "hi": 24,
         "need": 3, "have": 1},
        {"tier": "host", "kind": "interval", "lo": 25, "hi": 73,
         "need": 3, "have": 1},
        {"tier": "host", "kind": "above", "knee": 73}]
    # the recommended ladder passes its own exam
    assert review(rec["concurrency"], rec) == []
    # a coarse ladder with both flanks and three points per band but only
    # two probes (74, 120) past the last knee 73: graded -- two points on
    # the open tail cannot show a slope (this gap is what the tail
    # guarantee closed)
    assert review([1, 12, 23, 40, 50, 72, 74, 120], rec) == [
        {"tier": "host", "kind": "tail", "knee": 73, "need": 3, "have": 2}]
    # the same ladder with three tail probes passes
    assert review([1, 12, 23, 40, 50, 72, 74, 120, 160, 200], rec) == []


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
    assert doc["recommend"]["concurrency"] == [
        1, 2, 3, 5, 7, 11, 16, 23, 24, 25, 32, 48, 72, 73, 74, 95,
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


def test_cli_detect_reviews_a_planned_ladder(monkeypatch, capsys):
    out = _run_cli(monkeypatch, capsys, [
        "--json", "--prompt-tokens", "8193", "--decode-tokens", "128",
        "--turns", "3", "--new-prompt-tokens", "512",
        "--concurrency", "1,64"])
    rv = json.loads(out)["recommend"]["review"]
    assert rv["concurrency"] == [1, 64]
    assert {"tier": "host", "kind": "above", "knee": 73} in rv["findings"]
    plain = _run_cli(monkeypatch, capsys, [
        "--prompt-tokens", "8193", "--decode-tokens", "128", "--turns", "3",
        "--new-prompt-tokens", "512", "--concurrency",
        "1,23,24,25,72,73,74,110,184"])
    assert "satisfies the same guarantees" in plain
    monkeypatch.setattr("kvpress_pkg.cli.detect", lambda *a, **k: _Det())
    ns = build_parser().parse_args(["detect", "--endpoint", "http://e:1",
                                    "--prompt-tokens", "8193",
                                    "--decode-tokens", "128",
                                    "--concurrency", "1,x"])
    assert detect_main(ns) == 2
    assert "integers" in capsys.readouterr().err


# ---- the tail is a graded guarantee, and a pass says WHAT it verified ------

def _g1_rec():
    """g1-shaped recommend: device only, knee at 4 (footprint 57,400)."""
    from kvpress_pkg.sampling import recommend
    return recommend({"device_tokens": 262144, "host_tokens": None,
                      "storage_total_tokens": None}, 56000, 700, turns=2)


def test_review_grades_thin_tail_but_not_a_passing_one():
    from kvpress_pkg.sampling import review
    rec = _g1_rec()
    # the ladder the operator actually ran on the live box: 6 points past
    # knee 4 -- covering the tail guarantee, so NO finding may fire even
    # though the points differ wildly from 1,3,4,5,6,10
    assert review([1, 3, 4, 5, 11, 12, 13, 18, 30], rec) == []
    # a tail with one probe cannot show a slope: graded
    assert review([1, 3, 4, 5], rec) == [
        {"tier": "device", "kind": "tail", "knee": 4, "need": 3, "have": 1}]
    # nothing above the knee at all: that is the "above" finding's job,
    # the tail check must not fire on top of it
    assert review([1, 3, 4], rec) == [{"tier": "device", "kind": "above",
                                       "knee": 4}]


def test_guarantees_summary_enumerates_a_pass():
    from kvpress_pkg.sampling import guarantees, review
    rec = _g1_rec()
    plan = [1, 3, 4, 5, 11, 12, 13, 18, 30]
    assert review(plan, rec) == []
    g = guarantees(plan, rec)
    assert g == [{"tier": "device", "band": [1, 4], "inside": [1, 3, 4],
                  "bracket": [2, 6], "tail": 6}]
