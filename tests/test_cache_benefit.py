"""Unit tests for the e2e/cache_benefit.py progress accounting.

The script is a standalone stdlib program (black box, never imported by
kvpress), so load it by path the same way a shell would run it.
"""

from __future__ import annotations

import importlib.util

from tests.conftest import ROOT

_spec = importlib.util.spec_from_file_location(
    "cache_benefit", ROOT / "e2e" / "cache_benefit.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)


def test_fmt_dur():
    f = cb._fmt_dur
    assert f(-5) == "00:00"
    assert f(0) == "00:00"
    assert f(59.6) == "00:59"
    assert f(60) == "01:00"
    assert f(3599) == "59:59"
    assert f(3661) == "1:01:01"


def test_progress_counts_and_line():
    p = cb.Progress(10, 5)
    assert p.eta_seconds() is None
    line = p.line()
    assert "progress 0/10 steps (10 left)" in line
    assert "rounds 0/5" in line
    assert "eta —" in line

    p.done(True)                      # a measurement round
    p.done(False)                     # a wait / control step
    assert p.steps_done == 2
    assert p.rounds_done == 1
    assert "progress 2/10 steps (8 left)" in p.line()
    assert "rounds 1/5" in p.line()


def test_skip_round_shrinks_total():
    p = cb.Progress(6, 3)
    p.skip_round()
    assert p.total_rounds == 2
    p.skip_round()
    p.skip_round()
    p.skip_round()                    # never below zero
    assert p.total_rounds == 0


def test_eta_blends_overall_and_recent(monkeypatch):
    real = cb.time.monotonic
    fake = [1000.0]
    monkeypatch.setattr(cb.time, "monotonic", lambda: fake[0])
    try:
        p = cb.Progress(10, 5)        # t0 = 1000
        fake[0] = 1010.0
        p.done(True)                  # marks: [10]
        fake[0] = 1020.0
        p.done(True)                  # marks: [10, 20]
        fake[0] = 1022.0
        p.done(True)                  # marks: [10, 20, 22]
        # overall = 22/3 ≈ 7.333; recent = (22-10)/2 = 6; pace ≈ 6.667
        # left = 7  ->  eta ≈ 46.7
        eta = p.eta_seconds()
        assert eta is not None
        assert 45.0 < eta < 48.5
        line = p.line()
        assert "progress 3/10 steps (7 left)" in line
        assert "elapsed 00:22" in line
        assert "eta ~00:4" in line
        assert real() >= 0            # sanity: real clock still exists
    finally:
        monkeypatch.setattr(cb.time, "monotonic", real)
