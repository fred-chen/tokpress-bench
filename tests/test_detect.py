import json

import pytest

from kvpress_pkg.detect import DetectionError, detect, probe_endpoint


def test_load_detection_replays_a_saved_probe(tmp_path):
    from kvpress_pkg.detect import load_detection
    f = tmp_path / "x.analysis.json"
    f.write_text(json.dumps({"detection": {
        "endpoint": "http://e:1", "engine": "sglang", "confidence": "high",
        "version": "0.5.22", "cache": {"device_tokens": 1000},
        "evidence": ["GET /server_info -> 200"]}}), encoding="utf-8")
    d = load_detection(f, "http://e:1")
    assert d.engine == "sglang" and d.cache["device_tokens"] == 1000
    assert d.confidence == "high"      # the saved document keeps its voice
    assert any("offline" in e for e in d.evidence)
    with pytest.raises(DetectionError):
        load_detection(tmp_path / "missing.json")


def test_detect_cli_from_analysis_reaches_the_ladder_offline(tmp_path,
                                                             capsys):
    """The exact call capacity_sweep makes: argv in, JSON out, zero network
    -- this is the seam the e2e planner crosses instead of importing."""
    from kvpress_pkg.cli import build_parser, detect_main
    f = tmp_path / "cap.analysis.json"
    f.write_text(json.dumps({"detection": {
        "endpoint": "http://e:1", "engine": "sglang", "confidence": "high",
        "cache": {"device_tokens": 262144, "host_tokens": 395392}}}),
        encoding="utf-8")
    ns = build_parser().parse_args([
        "detect", "--endpoint", "http://e:1", "--from-analysis", str(f),
        "--json", "--prompt-tokens", "8193", "--decode-tokens", "128",
        "--concurrency", "1,64"])
    assert detect_main(ns) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["engine"] == "sglang"
    rec = doc["recommend"]
    assert rec["saturation"]["device"] == 28
    assert rec["review"]["findings"]      # 1,64 graded while we were there


def test_detect_sglang(sglang_server):
    detection = probe_endpoint(sglang_server.endpoint)
    assert detection.engine == "sglang"
    assert detection.confidence == "high"
    assert detection.capabilities["tier_breakdown"] == "full"
    assert "drop_cache" in detection.capabilities["control"]
    assert any("server_info" in line for line in detection.evidence)


def test_detect_sglang_without_cache_report_switches_to_generate():
    from tests.conftest import MockEngine

    server = MockEngine("sglang", ["--no-cache-report"])
    try:
        detection = probe_endpoint(server.endpoint)
        assert detection.engine == "sglang"
        assert detection.request_api == "generate"
        assert detection.capabilities["tier_breakdown"] == "full"
        assert any("enable_cache_report=false" in line
                   for line in detection.evidence)
    finally:
        server.stop()


def test_detect_vllm(vllm_server):
    detection = probe_endpoint(vllm_server.endpoint)
    assert detection.engine == "vllm"
    assert detection.capabilities["tier_breakdown"] == "none"
    assert detection.version == "mock-vllm-0.1"
    assert detection.metrics["vllm:cache_config_info"]["enable_prefix_caching"] \
        == "True"


def test_detect_unknown_engine_refuses():
    # The mock speaks neither dialect when served as a bare HTTP server.
    port = __import__("tests.conftest", fromlist=["free_port"]).free_port()
    with pytest.raises(DetectionError):
        probe_endpoint("http://127.0.0.1:%d" % port, timeout=0.5)


def test_detection_never_caches(sglang_server, tmp_path, monkeypatch):
    """Detection results are not cached any more (2026-12-04): every call
    re-probes, and no runs/detect-*.json is written."""
    monkeypatch.chdir(tmp_path)          # the old capture dir was ./runs
    first = detect(sglang_server.endpoint)
    second = detect(sglang_server.endpoint)
    assert second.engine == first.engine
    assert not any("detection cache" in line for line in second.evidence)
    assert not (tmp_path / "runs").exists() or         list((tmp_path / "runs").glob("detect-*.json")) == []


class TestLoadProbe:
    """sglang deprecated /get_load in favour of /v1/loads (0.5.20 warns)."""

    def test_sglang_prefers_v1_loads(self):
        from kvpress_pkg.adaptors.sglang import SGLangAdaptor
        a = SGLangAdaptor()
        assert a.telemetry_load_url() == "/v1/loads"
        assert a.telemetry_load_fallback_url() == "/get_load"

    def test_parse_new_shape(self):
        from kvpress_pkg.adaptors.sglang import SGLangAdaptor
        a = SGLangAdaptor()
        doc = {"timestamp": "x", "loads": [
            {"dp_rank": 0, "num_running_reqs": 2, "num_waiting_reqs": 5},
            {"dp_rank": 1, "num_running_reqs": 1, "num_waiting_reqs": 0}]}
        assert a.telemetry_load(doc) == {"running": 3, "waiting": 5}

    def test_parse_legacy_shape(self):
        from kvpress_pkg.adaptors.sglang import SGLangAdaptor
        a = SGLangAdaptor()
        doc = [{"dp_rank": 0, "num_reqs": 3, "num_waiting_reqs": 1}]
        assert a.telemetry_load(doc) == {"running": 3, "waiting": 1}

    def test_capture_uses_v1_loads_and_falls_back(self):
        from kvpress_pkg.adaptors import adaptor_for
        from kvpress_pkg.telemetry import capture
        from tests.conftest import MockEngine
        adaptor = adaptor_for("sglang")
        busy = MockEngine("sglang", ["--loads-running", "4"])
        old = MockEngine("sglang", ["--no-loads", "--loads-running", "4"])
        try:
            # /v1/loads answers (running=4 only it knows; /get_load says 0)
            tele = capture(busy.endpoint, "", False, adaptor,
                           include_metrics=False, include_server_info=False)
            assert tele.load == {"running": 4, "waiting": 0}
            # engine without /v1/loads: legacy /get_load still answers
            tele = capture(old.endpoint, "", False, adaptor,
                           include_metrics=False, include_server_info=False)
            assert tele.load == {"running": 0, "waiting": 0}
        finally:
            busy.stop()
            old.stop()


def test_detect_reports_tier_sizes_and_the_l3_backend(sglang_server, capsys):
    """`detect` must answer "how much fits in each tier, and what IS the L3"
    -- the numbers a capacity sweep divides by, and the backend identity
    (mooncake vs nixl vs file) with the settings that bound it."""
    cache = probe_endpoint(sglang_server.endpoint).cache
    assert cache["device_tokens"] and cache["host_tokens"]
    assert cache["storage_backend"] == "MockMooncake"
    assert cache["storage_attached"] is True
    # a backend that publishes no size stays None -- a made-up number would
    # become a made-up warm count downstream
    assert cache["storage_total_tokens"] is None
    assert cache["storage_config"]["global_segment_size"] == "16gb"
    assert cache["storage_config"]["enable_ssd_offload"] is True
    assert cache["layers"] == ["device", "host", "storage"]
    # credentials in the backend config never leave the process
    assert cache["storage_config"]["access_key"] == "<redacted>"
    assert "AKIA-MUST-NOT-LEAK" not in json.dumps(cache)

    from kvpress_pkg.cli import main
    assert main(["detect", "--endpoint", sglang_server.endpoint]) == 0
    out = capsys.readouterr().out
    assert "cache tiers:" in out
    assert "storage MockMooncake  attached" in out
    assert "global_segment_size" in out and "16gb" in out
    assert "no total reported" in out
    assert "AKIA-MUST-NOT-LEAK" not in out
    assert "chunked_prefill_size" in out          # hit granularity is printed


def test_detect_on_a_plain_engine_says_so(sglang_plain, capsys):
    cache = probe_endpoint(sglang_plain.endpoint).cache
    assert cache["storage_backend"] is None
    assert cache["storage_attached"] is False
    assert cache["storage_config"] == {}
    assert "storage" not in cache["layers"]
    from kvpress_pkg.cli import main
    main(["detect", "--endpoint", sglang_plain.endpoint])
    out = capsys.readouterr().out
    assert "storage --  no storage backend attached" in out
    assert "host" in out                          # L2 line still printed
