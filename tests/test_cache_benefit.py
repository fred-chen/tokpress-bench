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


# ------------------------------------------------- custom --scenario specs --
def test_parse_unit_tokens_named_and_custom():
    """Custom workloads are written `<prompt>+<decode>`; the dash form people
    typed before that switch still parses (it must not break saved command
    lines), and both spellings mean the SAME unit so they de-duplicate."""
    assert cb.parse_unit_tokens("coding") == [("coding", 56000, 700)]
    assert cb.parse_unit_tokens("coding,56001+700") == [
        ("coding", 56000, 700), (None, 56001, 700)]
    # order preserved, duplicates collapsed, spaces tolerated
    assert cb.parse_unit_tokens("56001 + 700, coding, 56001+700") == [
        (None, 56001, 700), ("coding", 56000, 700)]
    assert cb.parse_unit_tokens("56001+700, 56001-700") == [(None, 56001, 700)]
    assert len(cb.parse_unit_tokens("all")) == 6
    assert cb.parse_unit_tokens(None) == [("coding", 56000, 700)]
    assert cb.spec_label(56001, 700) == "自定义 56001×700 tok"


def test_parse_unit_tokens_rejects_bad_specs(capsys):
    import pytest
    for bad in ("56001", "128+700", "20000+0", "nope", "56001*700"):
        with pytest.raises(SystemExit):
            cb.parse_unit_tokens(bad)
    # the message teaches the current spelling, not the retired one
    with pytest.raises(SystemExit) as exc:
        cb.parse_unit_tokens("nope")
    assert exc.value.code == 2          # _die prints, it does not carry text
    got = capsys.readouterr()
    msg = got.out + got.err
    assert "56001+700" in msg and "56001-700" not in msg


def test_unit_label_prefers_scenario_then_spec_then_none():
    class A:
        scenario_labels = {"coding": "编程 (Coding)"}
        spec_labels = {(56001, 700): "自定义 56001×700 tok"}
    a = A()
    assert cb._unit_label(a, "coding", 56000, 700) == "编程 (Coding)"
    assert cb._unit_label(a, None, 56001, 700) == "自定义 56001×700 tok"
    # flag-driven manual sweeps keep their historic length-based labels
    assert cb._unit_label(a, None, 51201, 8) is None
    assert cb.spec_label(56001, 700) == "自定义 56001×700 tok"


def test_scenario_spec_drives_the_real_plan_lengths(tmp_path, monkeypatch,
                                                    capsys):
    """--scenario 20000-64 must reach the kvpress command line as
    --prompt-tokens 20000 --decode-tokens 64, cells named without a
    scenario prefix."""
    monkeypatch.setattr(cb, "RUNS", tmp_path)
    monkeypatch.setattr(cb, "engine_tier_threshold", lambda ep: (8192, 64))
    monkeypatch.setattr(cb, "_port_open", lambda *a, **k: True)
    rc = cb.main(["--config", str(ROOT / "experiments" /
                                 "ttft-benefit-ai4090.toml"),
                  "--scenario", "coding,20000-64", "--concurrency", "1",
                  "--layers", "device", "--dry-plan"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "len20000xc1xd64" in out
    assert "--prompt-tokens 20000" in out and "--decode-tokens 64" in out
    assert "coding-len56000xc1xd700" in out


def test_serve_report_prints_urls_when_reusing(tmp_path, monkeypatch, capsys):
    """Reusing a live server used to log only the port number, so a run that
    followed an earlier one ended with no clickable URL."""
    import urllib.request

    class _Resp:
        status = 200
        # the catalogue-aware marker: without it a 200 means "some other
        # thing owns the port", never "our server is up"
        headers = {"X-KVPress-Report": "1"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(cb, "_port_open", lambda port: True)
    monkeypatch.setattr(cb, "lan_ips", lambda: ["10.0.0.9"])
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: _Resp())
    assert cb.serve_report(tmp_path, "e2e-capacity-S.html", 8388, True) == 8388
    out = capsys.readouterr().err        # log() writes to stderr
    assert "reusing report server on port 8388" in out
    assert "view: http://127.0.0.1:8388/e2e-capacity-S.html" in out
    assert "view: http://10.0.0.9:8388/e2e-capacity-S.html" in out
    assert "首页: http://127.0.0.1:8388/" in out


def test_serve_report_refuses_a_bare_http_server(tmp_path, monkeypatch,
                                                 capsys):
    """An old plain `http.server` answers 200 but serves a FROZEN catalogue
    (the exact bug of hand-deleted payloads still being listed).  It must not
    be treated as reusable, and with no recorded pid it must not be killed
    either -- the port walk takes over instead."""
    import urllib.request

    class _Bare:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Bare())
    monkeypatch.setattr(cb, "_port_open", lambda port: True)
    monkeypatch.setattr(cb, "lan_ips", lambda: [])
    assert cb.serve_report(tmp_path, "x.html", 8388, True) is None
    assert "no free port" in capsys.readouterr().err


def test_serve_report_disabled_prints_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cb, "_port_open",
                        lambda port: (_ for _ in ()).throw(
                            AssertionError("must not probe when disabled")))
    assert cb.serve_report(tmp_path, "x.html", 8388, False) is None
    got = capsys.readouterr()
    assert got.out == "" and got.err == ""


def test_series_colours_separate_unknown_names_and_keep_tier_meanings():
    """A compare chart names its series after the run, so every name missed
    CHART_COLORS and all lines came out the same grey.  The palette gives them
    distinct colours while leaving tier names (device/host/...) alone."""
    cmap = cb.series_color_map(["device", "host", "on", "off"])
    assert cmap["device"] == cb.CHART_COLORS["device"]
    assert cmap["host"] == cb.CHART_COLORS["host"]
    assert cmap["on"] != cmap["off"]
    assert len(set(cmap.values())) == 4
    # 12 series (3 runs x 4 deployments) stay distinguishable
    many = cb.series_color_map(["r%d" % i for i in range(12)])
    assert len(set(many.values())) == 12
    # a name that repeats across facets keeps ONE colour
    two = cb.series_color_map(["on", "off", "on"])
    assert two["on"] == two["on"] and len(set(two.values())) == 2
