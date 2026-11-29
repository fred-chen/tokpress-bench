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


def test_detection_cache_reuses_result(sglang_server):
    first = detect(sglang_server.endpoint, refresh=True)
    second = detect(sglang_server.endpoint)
    assert second.engine == first.engine
    assert any("detection cache" in line for line in second.evidence)
