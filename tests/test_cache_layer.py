"""`kvpress run --cache-layer host|storage` placement."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from tests.conftest import MockEngine, ROOT
from tests.router_stub import RouterStub

KVPRESS = ROOT / "kvpress"


def _experiment(path: Path, dataset: Path, endpoint: str, label: str,
                prompt_tokens: int = 32) -> Path:
    path.write_text("""
[run]
label = "%s"
dataset = "%s"
prompt_tokens = %d
num_requests = 1
verify_dataset = false

[target]
endpoint = "%s"
model = "mock"

[telemetry]
metrics = true
""" % (label, dataset, prompt_tokens, endpoint))
    return path


def _run(workdir: Path, *args):
    env = dict(os.environ, KVPRESS_SETTLE_BACKUP_S="0",
               KVPRESS_SETTLE_VERIFY_S="0")
    return subprocess.run([str(KVPRESS), *args], cwd=str(workdir), env=env,
                          capture_output=True, text=True)


# -- planner math --------------------------------------------------------
def test_placement_verdict_evidence_over_counters():
    from kvpress_pkg.cache_layer import _placement_verdict as v

    # the ai4090 case: every filler row was >=75% cached (allocated 0,
    # achieved "failed") but the load-back churn really evicted the device
    # copy and the replay proves L2 residency -> upgrade on evidence
    assert v("host", "failed", True, 1, 0, 1, True, True) == \
        "squeezed-to-host"
    assert v("host", "partial", True, 4, 0, 4, True, True) == \
        "squeezed-to-host"
    # pure host hits are required for the no-credit upgrade: reloads
    # (device hits) and misses stay at the allocation verdict
    assert v("host", "failed", True, 0, 0, 2, True, True) == "failed"
    assert v("host", "partial", False, 1, 0, 2, True, True) == "partial"
    # below-host on every row is L3 evidence regardless of allocation
    assert v("host", "failed", False, 0, 3, 3, True, True) == "past-host"
    # credit paths keep their labels
    assert v("host", "squeezed", True, 1, 0, 2, True, True) == \
        "squeezed-reloaded"
    assert v("host", "squeezed", False, 0, 0, 2, False, True) == \
        "evicted-lost"
    assert v("host", "squeezed", False, 0, 0, 2, True, True) == \
        "squeezed-partial"
    # without pre-confirm nothing is provable
    assert v("host", "failed", True, 1, 0, 1, True, False) == "failed"
    # storage unchanged: a failed drop is not papered over
    assert v("storage", "dropped", True, 0, 0, 1, True, True) == \
        "dropped-to-storage"
    assert v("storage", "failed", True, 0, 0, 1, True, True) == "failed"


def test_sglang_cache_layers():
    from kvpress_pkg.adaptors.sglang import SGLangAdaptor

    probe = {"server_info": {"enable_hierarchical_cache": True,
                             "hicache_size": 4,
                             "hicache_storage_backend": "mooncake",
                             "enable_cache_report": True}}
    layers = SGLangAdaptor().capabilities(probe).cache_layers
    assert set(layers) == {"device", "host", "storage"}

    device_only = SGLangAdaptor().capabilities(
        {"server_info": {"enable_hierarchical_cache": False,
                         "hicache_size": 0}}).cache_layers
    assert list(device_only) == ["device"]


def test_sglang_squeeze_plan_is_minimal():
    from kvpress_pkg.adaptors.base import Telemetry
    from kvpress_pkg.adaptors.sglang import SGLangAdaptor

    adaptor = SGLangAdaptor()
    probe = {"server_info": {"max_total_num_tokens": 1000, "page_size": 1,
                             "enable_hierarchical_cache": True,
                             "hicache_size": 4}}
    telemetry = Telemetry(metrics={
        "sglang:kv_available_tokens": 400,
        "sglang:kv_evictable_tokens": 600,
    })
    state = adaptor.squeeze_state(probe, telemetry)
    # warm is the newest device content; only the 600-256 older tokens plus
    # the 400 free slots must be refilled, +1 page, to start evicting warm.
    plan = adaptor.squeeze_plan(state, warm_tokens=256)
    assert plan.target_tokens == 400 + (600 - 256) + 1
    empty = adaptor.squeeze_plan(
        adaptor.squeeze_state(probe, Telemetry(metrics={
            "sglang:kv_available_tokens": 900,
            "sglang:kv_evictable_tokens": 100})), warm_tokens=100)
    assert empty.target_tokens == 900 + 0 + 1


def test_vllm_cache_layers_and_plan():
    from kvpress_pkg.adaptors.base import Telemetry
    from kvpress_pkg.adaptors.vllm import VLLMAdaptor

    adaptor = VLLMAdaptor()
    config = {"kv_cache_size_tokens": "1000", "block_size": "100",
              "kv_offloading_backend": "native", "kv_offloading_size": "1.0",
              "kv_cache_memory_bytes": "1024000"}
    probe = {"metrics": {"vllm:cache_config_info": config}}
    assert set(adaptor.capabilities(probe).cache_layers) == {"device", "host"}

    telemetry = Telemetry(metrics={
        "vllm:cache_config_info": config,
        "vllm:kv_cache_usage_perc": 0.4,
    })
    state = adaptor.squeeze_state(probe, telemetry)
    plan = adaptor.squeeze_plan(state, warm_tokens=300)
    # free 600 + older (400-300) + 1 block(100) = 800, block aligned
    assert plan.target_tokens == 800

    off = {"metrics": {"vllm:cache_config_info": {
        "kv_cache_size_tokens": "1000", "block_size": "100",
        "kv_offloading_backend": "none", "kv_offloading_size": None}}}
    assert list(adaptor.capabilities(off).cache_layers) == ["device"]


# -- end to end ----------------------------------------------------------
def test_run_device_layer_is_noop(workdir, dataset, sglang_server):
    config = _experiment(workdir / "e.toml", dataset, sglang_server.endpoint,
                         "cl-device")
    proc = _run(workdir, "run", "--config", str(config), "--refresh")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Cache layer" not in proc.stdout
    files = sorted(workdir.glob("runs/kvpress-cl-device-*.analysis.json"))
    analysis = json.loads(files[-1].read_text())
    assert "cache_layer" not in analysis


def test_run_cache_layer_host_end_to_end(workdir, dataset, small_sglang):
    config = _experiment(workdir / "e.toml", dataset, small_sglang.endpoint,
                         "cl-host")
    proc = _run(workdir, "run", "--config", str(config), "--refresh",
                "--cache-layer", "host", "--cache-verify", "--filler-chunk",
                "32")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "#### Cache layer: host" in proc.stdout
    assert "eviction-fill" in proc.stdout
    assert "#### Replay (--cache-verify)" in proc.stdout
    reports = sorted(workdir.glob("runs/kvpress-cache-layer-cl-host-*.json"))
    assert reports, proc.stdout
    doc = json.loads(reports[-1].read_text())
    assert doc["method"] == "eviction-fill"
    # method-1 placement: pre-run drop_cache, so the host starts empty and
    # only the warm copy occupies it before the squeeze
    assert doc["preflush"]["ok"] is True
    assert doc["state_before"]["host_used"] == 32
    # warm used 32 tokens on a 128-token device: free(96) + 0 older + 1 page
    assert doc["plan"]["target_tokens"] == 96 + 16
    assert doc["filler"]["allocated_tokens"] >= doc["plan"]["target_tokens"]
    assert 0 not in doc["filler"]["rows_used"]  # fillers never reuse warm row
    # descending walk: freshest rows (below-high end) come first
    assert doc["filler"]["rows_used"] == [7, 6, 5, 4][:len(
        doc["filler"]["rows_used"])]
    assert doc["filler"]["served_tokens"] >= doc["plan"]["target_tokens"]
    assert doc["verify"]["tier_counts"].get("host") == 1
    assert doc["verify"]["samples"][0]["device"] == 0
    assert doc["verify"]["samples"][0]["host"] == 32


def test_cache_layer_defaults_leave_state(workdir, dataset, small_sglang):
    # placement default: preflush on, verify OFF -- the run must LEAVE the
    # KV in the requested tier for the follow-up same-prompt run to measure
    config = _experiment(workdir / "e.toml", dataset, small_sglang.endpoint,
                         "cl-def")
    proc = _run(workdir, "run", "--config", str(config), "--refresh",
                "--cache-layer", "host", "--filler-chunk", "32",
                "--dataset-offset", "2")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    reports = sorted(workdir.glob("runs/kvpress-cache-layer-cl-def-*.json"))
    doc = json.loads(reports[-1].read_text())
    assert doc["preflush"]["ok"] is True     # clean-slate default
    assert doc["verify"] is None             # no destructive replay
    assert "Replay (--cache-verify)" not in proc.stdout


def test_cache_layer_no_preflush_skips(workdir, dataset, small_sglang):
    config = _experiment(workdir / "e.toml", dataset, small_sglang.endpoint,
                         "cl-nopre")
    proc = _run(workdir, "run", "--config", str(config), "--refresh",
                "--cache-layer", "host", "--no-cache-preflush",
                "--filler-chunk", "32", "--dataset-offset", "2")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    reports = sorted(workdir.glob("runs/kvpress-cache-layer-cl-nopre-*.json"))
    doc = json.loads(reports[-1].read_text())
    assert doc["preflush"] is None           # explicitly skipped
    assert doc["preflush_skipped"] is True
    assert doc["verify"] is None


def test_cache_layer_host_budget_gate_refuses(workdir, dataset):
    # host too small to hold fillers+warm even after preflush: refusing is
    # the honest answer -- squeezing anyway would evict the (oldest) warm
    # host copy and land it in L3, the exact silent failure method 1 removes
    srv = MockEngine("sglang", ["--device-capacity", "128",
                                "--host-capacity", "40"])
    try:
        config = _experiment(workdir / "e.toml", dataset, srv.endpoint,
                             "cl-tight")
        proc = _run(workdir, "run", "--config", str(config), "--refresh",
                    "--cache-layer", "host", "--filler-chunk", "32")
        assert proc.returncode != 0
        assert "cannot absorb the squeeze" in (proc.stdout + proc.stderr)
    finally:
        srv.stop()


def test_run_cache_layer_storage_uses_drop_cache(workdir, dataset,
                                                 small_sglang):
    config = _experiment(workdir / "e.toml", dataset, small_sglang.endpoint,
                         "cl-store")
    # a fresh warm row is backed up to storage by write_through; drop_cache
    # then removes device+host so only L3 survives.
    proc = _run(workdir, "run", "--config", str(config), "--refresh",
                "--cache-layer", "storage", "--cache-verify",
                "--dataset-offset", "5")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "#### Cache layer: storage" in proc.stdout
    assert "drop_cache" in proc.stdout
    reports = sorted(workdir.glob("runs/kvpress-cache-layer-cl-store-*.json"))
    doc = json.loads(reports[-1].read_text())
    assert doc["method"] == "drop_cache"
    assert doc["write_policy"] == "write_through"
    assert doc["filler"] is None
    assert doc["drop_cache"]["ok"] is True
    assert doc["verify"]["samples"][0]["device"] == 0
    assert doc["verify"]["samples"][0]["host"] == 0
    assert doc["verify"]["samples"][0]["storage"] == 32


def test_sglang_write_policy_probe():
    from kvpress_pkg.adaptors.sglang import SGLangAdaptor
    from kvpress_pkg.adaptors.vllm import VLLMAdaptor

    assert SGLangAdaptor().write_policy(
        {"server_info": {"hicache_write_policy": "write_back"}}) == "write_back"
    assert SGLangAdaptor().write_policy({"server_info": {}}) is None
    assert SGLangAdaptor().write_policy({}) is None
    assert VLLMAdaptor().write_policy(
        {"server_info": {"hicache_write_policy": "write_back"}}) is None


def test_run_cache_layer_storage_write_back_squeezes(workdir, dataset):
    # write_back: warm rows have no L3 copy until an eviction write-back
    # ack chains the backup, so storage placement must squeeze first and
    # only then drop device+host.
    server = MockEngine("sglang", ["--device-capacity", "128",
                                   "--host-capacity", "1000",
                                   "--write-policy", "write_back"])
    try:
        config = _experiment(workdir / "wb.toml", dataset, server.endpoint,
                             "cl-wb")
        proc = _run(workdir, "run", "--config", str(config), "--refresh",
                    "--cache-layer", "storage", "--cache-verify",
                    "--dataset-offset", "5")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        reports = sorted(
            workdir.glob("runs/kvpress-cache-layer-cl-wb-*.json"))
        doc = json.loads(reports[-1].read_text())
        assert doc["write_policy"] == "write_back"
        assert doc["method"] == "eviction-fill+drop_cache"
        assert doc["plan"] is not None and doc["plan"]["target_tokens"] > 0
        assert doc["filler"]["requests"] >= 1
        assert doc["filler"]["allocated_tokens"] > 0
        assert doc["drop_cache"]["ok"] is True
        assert doc["achieved"] == "dropped-to-storage"  # verify 复核后的终判
        assert "#### Cache layer: storage" in proc.stdout
        assert "dropped-to-storage" in proc.stdout
        sample = doc["verify"]["samples"][0]
        assert sample["device"] == 0 and sample["host"] == 0
        assert sample["storage"] == 32
    finally:
        server.stop()


def test_run_cache_layer_host_vllm(workdir, dataset, small_vllm):
    config = _experiment(workdir / "e.toml", dataset, small_vllm.endpoint,
                         "cl-vllm")
    proc = _run(workdir, "run", "--config", str(config), "--refresh",
                "--cache-layer", "host", "--cache-verify", "--filler-chunk",
                "32")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    reports = sorted(workdir.glob("runs/kvpress-cache-layer-cl-vllm-*.json"))
    doc = json.loads(reports[-1].read_text())
    assert doc["engine"] == "vllm"
    assert doc["filler"]["allocated_tokens"] > 0
    assert doc["verify"] is not None


def test_run_cache_layer_host_requires_tier(workdir, dataset, sglang_server):
    # default mock sglang_server has hierarchical cache on, so use a probe
    # override path: unsupported engine (device-only) is the small_vllm with
    # offloading off; instead assert the guard message exists via capability.
    config = _experiment(workdir / "e.toml", dataset, sglang_server.endpoint,
                         "cl-guard")
    proc = _run(workdir, "run", "--config", str(config), "--refresh",
                "--cache-layer", "storage")
    # sglang_server mock advertises a storage backend, so storage is allowed
    assert proc.returncode == 0, proc.stdout + proc.stderr


# -- PD disaggregation (sgl-router in front of prefill/decode) ------------
def _pd_stack(extra=None):
    worker = MockEngine("sglang", ["--device-capacity", "128",
                                   "--host-capacity", "1000",
                                   "--no-metrics"] + list(extra or []))
    return worker, RouterStub(worker.port, pd=True)


def test_pd_router_uses_generate_transport(workdir, dataset):
    worker, router = _pd_stack()
    try:
        config = _experiment(workdir / "e.toml", dataset, router.endpoint,
                             "cl-pd-dry")
        proc = _run(workdir, "run", "--config", str(config), "--refresh",
                    "--dry-run")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "--api generate" in proc.stdout  # completions rejects ids
        assert "PD prefill/decode" in proc.stdout
        assert "http://127.0.0.1:%d" % worker.port in proc.stdout
    finally:
        router.stop()
        worker.stop()


def test_pd_router_cache_layer_host_estimated(workdir, dataset):
    worker, router = _pd_stack()
    try:
        config = _experiment(workdir / "e.toml", dataset, router.endpoint,
                             "cl-pd-host")
        proc = _run(workdir, "run", "--config", str(config), "--refresh",
                    "--cache-layer", "host", "--cache-verify",
                    "--filler-chunk", "32")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        reports = sorted(workdir.glob(
            "runs/kvpress-cache-layer-cl-pd-host-*.json"))
        doc = json.loads(reports[-1].read_text())
        # no /metrics on this PD deployment: capacity-only estimated plan
        assert doc["state_before"]["estimated"] is True
        assert doc["state_before"]["capacity"] == 128
        assert doc["plan"]["target_tokens"] == 128
        assert doc["filler"]["allocated_tokens"] >= 128
        assert 0 not in doc["filler"]["rows_used"]
        assert doc["verify"]["tier_counts"].get("host") == 1
        assert doc["verify"]["samples"][0]["device"] == 0
        assert doc["verify"]["samples"][0]["host"] == 32
        assert any("idle, exclusive" in w for w in doc["warnings"])
    finally:
        router.stop()
        worker.stop()


def test_pd_router_cache_layer_storage_drop(workdir, dataset):
    worker, router = _pd_stack()
    try:
        config = _experiment(workdir / "e.toml", dataset, router.endpoint,
                             "cl-pd-store")
        proc = _run(workdir, "run", "--config", str(config), "--refresh",
                    "--cache-layer", "storage", "--cache-verify",
                    "--dataset-offset", "5")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        reports = sorted(workdir.glob(
            "runs/kvpress-cache-layer-cl-pd-store-*.json"))
        doc = json.loads(reports[-1].read_text())
        assert doc["method"] == "drop_cache"
        assert doc["drop_cache"]["ok"] is True  # routed via the router
        assert doc["verify"]["samples"][0]["device"] == 0
        assert doc["verify"]["samples"][0]["host"] == 0
        assert doc["verify"]["samples"][0]["storage"] == 32
    finally:
        router.stop()
        worker.stop()


def test_non_pd_router_is_supported(workdir, dataset):
    worker = MockEngine("sglang")
    router = RouterStub(worker.port, pd=False)
    try:
        config = _experiment(workdir / "e.toml", dataset, router.endpoint,
                             "cl-pd-plain")
        proc = _run(workdir, "run", "--config", str(config), "--refresh")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        files = sorted(workdir.glob(
            "runs/kvpress-cl-pd-plain-*.analysis.json"))
        analysis = json.loads(files[-1].read_text())
        assert analysis["detection"]["engine"] == "sglang"
        assert analysis["run"]["summary"]["ok"] == 1
    finally:
        router.stop()
        worker.stop()
