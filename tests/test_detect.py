import pytest

from kvpress_pkg.detect import DetectionError, detect, probe_endpoint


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
