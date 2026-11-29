from kvpress_pkg.adaptors.sglang import SGLangAdaptor
from kvpress_pkg.adaptors.vllm import VLLMAdaptor
from kvpress_pkg.analysis import summarize


def sample(details=None, cached=None, usage=True):
    blocks = {}
    if details is not None:
        blocks["sglext"] = {"cached_tokens_details": details}
    if usage and cached is not None:
        blocks["usage"] = {"prompt_tokens_details": {"cached_tokens": cached}}
    extras = {"blocks": blocks}
    return {"index": 0, "extras": extras, "cached_tokens": cached}


def test_sglang_device_tier():
    adaptor = SGLangAdaptor()
    attribution = adaptor.classify(
        sample({"device": 4032, "host": 0, "storage": 0}, cached=4032), 4096)
    assert attribution.tier == "device"
    assert attribution.cached_tokens == 4032
    assert attribution.confidence == "high"


def test_sglang_mixed_tiers():
    adaptor = SGLangAdaptor()
    attribution = adaptor.classify(
        sample({"device": 1024, "host": 2048, "storage": 0,
                "storage_backend": "Mooncake"}, cached=3072), 4096)
    assert attribution.tier == "mixed"
    assert attribution.host == 2048


def test_sglang_small_hit_is_ignored():
    adaptor = SGLangAdaptor()
    attribution = adaptor.classify(
        sample({"device": 64, "host": 0, "storage": 0}, cached=64), 4096)
    assert attribution.tier == "miss"
    assert attribution.ignored_tokens == 64


def test_sglang_missing_details_with_zero_total_is_miss():
    adaptor = SGLangAdaptor()
    attribution = adaptor.classify(sample(None, cached=0), 4096)
    assert attribution.tier == "miss"


def test_vllm_reports_unavailable_not_a_fake_tier():
    adaptor = VLLMAdaptor()
    attribution = adaptor.classify(sample(None, cached=None, usage=False), 4096)
    assert attribution.tier == "unavailable"
    assert attribution.confidence == "none"


def test_vllm_total_without_tier():
    adaptor = VLLMAdaptor()
    attribution = adaptor.classify(sample(None, cached=3200), 4096)
    assert attribution.tier == "unavailable"
    assert attribution.cached_tokens == 3200
    assert attribution.confidence == "low"


def test_summarize_counts():
    adaptor = SGLangAdaptor()
    cases = [
        sample({"device": 4032, "host": 0, "storage": 0}, cached=4032),
        sample({"device": 0, "host": 0, "storage": 0}, cached=0),
    ]
    attributions = [adaptor.classify(item, 4096) for item in cases]
    summary = summarize(attributions)
    assert summary["tier_counts"] == {"device": 1, "miss": 1}
    assert summary["tier_tokens"]["device"] == 4032
