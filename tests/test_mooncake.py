from pathlib import Path
"""Offline tests for kvpress mooncake bench|purge (no wheel, no network)."""

import json
import os
import sys
import time

import pytest

from kvpress_pkg import mooncake as mc
from kvpress_pkg.adaptors import adaptor_for
from kvpress_pkg.adaptors.base import MooncakeTargets

REAL_SUMMARY = (
    "role=leader, state=serving, service_ready=true, "
    "master={Mem Storage: 4.19 GB / 16.00 GB (26.2%) | NVMe-oF SSD: 0 B / 0 B"
    " | SSD Storage: 523.44 GB / 0 B | Keys: 819912 (soft-pinned: 0) "
    "| Clients: 2 | Requests (Success/Total per sec): Ping=2.24/2.24 "
    "| Eviction: Success/Attempts=1200/14962, keys=346868, size=219.18 GB}, "
    "ha={...}")


# ---------------------------------------------------------------- sizes ----
@pytest.mark.parametrize("text,expect", [
    ("4096", 4096), ("64kb", 65536), ("1mb", 1024 ** 2), ("16gb", 16 * 1024**3),
    ("1G", 1024 ** 3), ("512B", 512),
])
def test_parse_size(text, expect):
    assert mc.parse_size(text) == expect


def test_parse_size_bad():
    with pytest.raises(mc.BenchError):
        mc.parse_size("lots")


# -------------------------------------------------------------- summary ----
def test_parse_summary_real_line():
    out = mc.parse_summary(REAL_SUMMARY)
    assert out["role"] == "leader" and out["state"] == "serving"
    assert out["service_ready"] is True
    assert out["keys"] == 819912
    assert out["clients"] == 2
    assert abs(out["mem_used_bytes"] - 4.19 * 1024 ** 3) < 1024 ** 2
    assert out["mem_total_bytes"] == 16 * 1024 ** 3
    assert abs(out["ssd_used_bytes"] - 523.44 * 1024 ** 3) < 1024 ** 2
    assert out["eviction_keys"] == 346868


def test_parse_summary_garbage_never_raises():
    assert mc.parse_summary("role=x, master={}")["role"] == "x"
    assert "raw" in mc.parse_summary("total garbage")


# ------------------------------------------------------------ targets ------
def _sg_probe(extra):
    return {"server_info": {
        "hicache_storage_backend": "mooncake",
        "hicache_storage_backend_extra_config": extra}}


def test_sglang_targets_parses_ports_and_loopback():
    probe = _sg_probe(json.dumps({
        "master_server_address": "127.0.0.1:50051", "protocol": "tcp",
        "global_segment_size": "16gb", "enable_ssd_offload": True,
        "ssd_offload_path": "/mnt/mc"}))
    targets = adaptor_for("sglang").mooncake_targets(probe)
    assert targets is not None
    assert targets.master_rpc == "127.0.0.1:50051"
    assert targets.master_metrics == "127.0.0.1:9003"   # factory fallback
    got = targets.resolved("ai4090")
    assert got.master_rpc == "ai4090:50051"
    assert got.master_metrics == "ai4090:9003"
    assert got.ssd_paths == ("/mnt/mc",)


def test_sglang_targets_honours_nondefault_ports_and_dict():
    probe = _sg_probe({"master_server_address": "10.0.0.1:51111",
                       "master_metrics_port": 9111, "protocol": "rdma"})
    targets = adaptor_for("sglang").mooncake_targets(probe).resolved("e")
    assert targets.master_rpc == "10.0.0.1:51111"      # not loopback: kept
    assert targets.master_metrics == "10.0.0.1:9111"   # parsed, not 9003
    assert targets.protocol == "rdma"


def test_sglang_targets_without_mooncake_returns_none():
    assert adaptor_for("sglang").mooncake_targets(
        {"server_info": {"hicache_storage_backend": "file"}}) is None
    assert adaptor_for("sglang").mooncake_targets(
        _sg_probe({"protocol": "tcp"})) is None         # no address


def test_vllm_targets_only_from_transfer_config():
    v = adaptor_for("vllm")
    assert v.mooncake_targets({"server_info": {}, "metrics": {}}) is None
    probe = {"server_info": {"kv_transfer_config": {
        "kv_connector": "MooncakeConnector",
        "kv_connector_extra_config":
            {"master_service_address": "10.1.2.3:50051"}}}}
    targets = v.mooncake_targets(probe).resolved("e")
    assert targets.master_rpc == "10.1.2.3:50051"
    assert targets.backend_label == "kv-transfer"


# ------------------------------------------------------- resolution chain --
class _FakeDetection:
    engine = "sglang"
    confidence = "high"
    endpoint = "http://engine-host:30000/v1"
    server_info = {}
    metrics = {}
    version = None
    owned_by = []
    metric_prefixes = []

    def adaptor(self):
        return adaptor_for(self.engine)


def test_resolve_targets_adaptor_wins_over_defaults(monkeypatch):
    det = _FakeDetection()
    det.server_info = _sg_probe("")["server_info"]
    det.server_info["hicache_storage_backend_extra_config"] = json.dumps(
        {"master_server_address": "127.0.0.1:7777",
         "master_metrics_port": 8888})
    monkeypatch.setattr(mc, "detect", lambda *a, **k: det)
    _, targets = mc.resolve_targets(det.endpoint)
    assert targets.master_rpc == "engine-host:7777"
    assert targets.master_metrics == "engine-host:8888"


def test_resolve_targets_explicit_overrides_everything(monkeypatch):
    monkeypatch.setattr(mc, "detect", lambda *a, **k: _FakeDetection())
    _, targets = mc.resolve_targets("http://engine-host:30000/v1",
                                    master="mc.example:6000",
                                    metrics_port=7000)
    assert targets.master_rpc == "mc.example:6000"
    assert targets.master_metrics == "mc.example:7000"


def test_resolve_targets_bare_master_gets_defaults(monkeypatch):
    monkeypatch.setattr(mc, "detect", lambda *a, **k: _FakeDetection())
    _, targets = mc.resolve_targets("http://engine-host:30000/v1",
                                    master="mc.example")
    assert targets.master_rpc == "mc.example:50051"      # factory rpc
    assert targets.master_metrics == "mc.example:9003"   # factory admin


def test_resolve_targets_unresolvable_mentions_master_and_mount(monkeypatch):
    det = _FakeDetection()
    det.server_info = {"hicache_storage_backend": "mooncake"}  # no address
    monkeypatch.setattr(mc, "detect", lambda *a, **k: det)
    with pytest.raises(SystemExit) as exc:
        mc.resolve_targets(det.endpoint)
    message = str(exc.value)
    assert "--master" in message and "DOES mount mooncake" in message


# ----------------------------------------------------------- fake plane ----
class FakeStore:
    """Minimal mooncake-store stand-in: put/get/is_exist/remove."""

    def __init__(self, *args, **kwargs):
        self.data = {}
        self.setup_rc = 0

    def setup(self, *args):
        return self.setup_rc

    def put(self, key, value):
        self.data[key] = value
        return 0

    def get(self, key):
        return self.data.get(key)

    def is_exist(self, key):
        return 1 if key in self.data else 0

    def remove(self, key):
        self.data.pop(key, None)
        return 0

    # batch API, kwargs-first like the rs wheel wrapper
    def put_batch(self, keys=None, values=None, **kw):
        for k, v in zip(keys, values):
            self.data[k] = v
        return 0

    def get_batch(self, keys=None, **kw):
        return [self.data.get(k) for k in keys]

    def batch_is_exist(self, keys=None, **kw):
        return [1 if k in self.data else 0 for k in keys]


class FakeAdmin:
    def __init__(self, addr, timeout=5.0):
        self.addr = addr
        self.keys = 100
        self.key_list = []                 # backs all_keys()
        self.removed = None
        self.removed_after = None

    def all_keys(self, timeout=30.0):
        return list(self.key_list)

    def alive(self):
        return True

    def health(self):
        return {"status": "ok", "service_ready": True, "role": "leader"}

    def version(self):
        return "9.9.9-test"

    def summary(self):
        keys = 0 if self.removed_after else self.keys
        return {"raw": "", "role": "leader", "state": "serving",
                "service_ready": True, "keys": keys, "clients": 1,
                "mem_used_bytes": 1024, "mem_total_bytes": 4096,
                "ssd_used_bytes": 0, "ssd_total_bytes": 0}

    def metrics_text(self):
        return "# fake\n"

    def segments_detail(self):
        return []

    def remove_all(self, force=True, tenant_id=None, timeout=60.0):
        self.removed = self.keys
        self.removed_after = True
        return {"success": True, "removed_count": self.removed,
                "http_status": 200, "ok": True}


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    store = FakeStore()
    admin = FakeAdmin("admin:9003")

    def fake_import():
        return lambda *a, **k: store
    monkeypatch.setattr(mc, "import_store_class", fake_import)
    monkeypatch.setattr(mc, "MasterAdmin", lambda addr, timeout=5.0: admin)
    det = _FakeDetection()
    det.server_info = {"hicache_storage_backend": "mooncake"}
    targets = MooncakeTargets(master_rpc="engine-host:50051",
                              master_metrics="engine-host:9003",
                              backend_label="hicache")
    monkeypatch.setattr(mc, "resolve_targets",
                        lambda *a, **k: (det, targets))
    monkeypatch.setattr(mc, "_host_is_local", lambda host: True)
    return store, admin


# --------------------------------------------------------------- bench ----
def test_bench_end_to_end_with_fakes(fake_env, capsys):
    store, _admin = fake_env
    cfg = mc.BenchConfig(objects=20, value_bytes=512, concurrency=4,
                         phases=("put", "get", "exist"), label="tst")
    rc = mc.run_bench("http://engine-host:30000/v1", cfg)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Phase results" in out and "ops/s" in out and "MB/s" in out
    # reports on disk, distinct from run's file names
    files = sorted(os.listdir("runs"))
    assert any(f.startswith("mooncake-bench-tst-") and f.endswith(".md")
               for f in files)
    jsons = [f for f in files if f.endswith(".json")]
    assert jsons and jsons[0].startswith("mooncake-bench-tst-")
    doc = json.load(open(os.path.join("runs", jsons[0])))
    by_phase = {p["phase"]: p for p in doc["phases"]}
    assert by_phase["put"]["ok"] == 20
    assert by_phase["get"]["ok"] == 20 and by_phase["get"]["verified"] == 20
    assert by_phase["exist"]["ok"] == 20
    # keys cleaned up: nothing left behind
    assert store.data == {}


def test_bench_keep_keys_leaves_objects(fake_env):
    store, _ = fake_env
    cfg = mc.BenchConfig(objects=5, value_bytes=128, concurrency=2,
                         phases=("put",), keep_keys=True, label="keep")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    assert len(store.data) == 5


def test_bench_seconds_mode_counts_and_cleans(fake_env):
    store, _ = fake_env
    cfg = mc.BenchConfig(seconds=0.05, value_bytes=256, concurrency=2,
                         phases=("put",), label="timed")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    assert store.data == {}                     # timed keys cleaned too


# --------------------------------------------------------------- purge ----
def test_purge_requires_yes(fake_env, capsys):
    _store, admin = fake_env
    assert mc.run_purge("http://engine-host:30000/v1", yes=False) == 0
    out = capsys.readouterr().out
    assert "NOT EXECUTED" in out
    assert admin.removed is None
    audit = json.load(open(os.path.join("runs", os.listdir("runs")[0])))
    assert audit["executed"] is False


def test_purge_dry_run(fake_env, capsys):
    _store, admin = fake_env
    assert mc.run_purge("http://engine-host:30000/v1", yes=False,
                        dry_run=True) == 0
    assert admin.removed is None


def test_purge_yes_executes_and_audits(fake_env, capsys):
    _store, admin = fake_env
    assert mc.run_purge("http://engine-host:30000/v1", yes=True,
                        timeout=5) == 0
    assert admin.removed == 100
    audit = json.load(open(os.path.join("runs", os.listdir("runs")[0])))
    assert audit["executed"] is True
    assert audit["keys_zero"] is True
    assert audit["remove_all_response"]["removed_count"] == 100


# -------------------------------------------------------------- helpers ----
def test_percentiles():
    stats = mc.latency_stats([float(i) for i in range(1, 101)])
    assert stats["n"] == 100
    assert stats["p50"] == pytest.approx(50.5, abs=0.6)
    assert stats["max"] == 100.0


def test_import_hint_for_cuda_build_without_driver(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def boom(name, *a, **k):
        if name == "mooncake.store":
            raise ImportError("libcuda.so.1: cannot open shared object "
                              "file: No such file or directory")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", boom)
    with pytest.raises(SystemExit) as exc:
        mc.import_store_class()
    assert "non-cuda" in str(exc.value)


def test_import_hint_plain_missing_wheel(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def boom(name, *a, **k):
        if name == "mooncake.store":
            raise ImportError("No module named 'mooncake'")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", boom)
    with pytest.raises(SystemExit) as exc:
        mc.import_store_class()
    message = str(exc.value)
    assert "non-cuda>=0.3.14" in message and "No module named" in message


def test_make_store_surfaces_setup_failure(monkeypatch):
    store = FakeStore()
    store.setup_rc = 7
    monkeypatch.setattr(mc, "import_store_class", lambda: lambda *a, **k: store)
    targets = MooncakeTargets(master_rpc="h:1", master_metrics="h:2")
    with pytest.raises(SystemExit) as exc:
        mc.make_store(targets, 1024)
    assert "rc=7" in str(exc.value)


# ------------------------------------------------------------ REST path ----
import httpx


def _mock_rest(store=None, fail_put=False):
    data = store if store is not None else {}

    def handler(request):
        if request.url.path == "/api/put":
            if fail_put:
                return httpx.Response(500, json={"error": "PUT failed"})
            body = json.loads(request.content)
            data[body["key"]] = body["value"].encode()
            return httpx.Response(200)
        if request.url.path.startswith("/api/get/"):
            key = request.url.path.split("/api/get/")[1]
            if key in data:
                return httpx.Response(200, content=data[key])
            return httpx.Response(404, json={"error": "Key not found"})
        if request.url.path.startswith("/api/exist/"):
            key = request.url.path.split("/api/exist/")[1]
            return httpx.Response(200, json={"exists": key in data})
        if request.url.path.startswith("/api/remove/"):
            key = request.url.path.split("/api/remove/")[1]
            data.pop(key, None)
            return httpx.Response(200, json={"status": "success"})
        return httpx.Response(404)
    return httpx.MockTransport(handler), data


def test_rest_store_semantics():
    transport, data = _mock_rest()
    store = mc.RestStore("http://svc:8080", transport=transport)
    assert store.put("k1", b"hello") == 0
    assert data["k1"] == b"hello"
    assert store.get("k1") == b"hello"
    assert store.get("absent") is None
    assert store.is_exist("k1") == 1
    assert store.is_exist("absent") == 0
    assert store.remove("k1") == 0
    assert store.get("k1") is None
def test_rest_store_error_paths():
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})
    store = mc.RestStore("http://svc:8080",
                         transport=httpx.MockTransport(handler))
    assert store.put("k", b"v") == 500
    assert store.remove("k") == 500
    with pytest.raises(RuntimeError):
        store.get("k")
    with pytest.raises(RuntimeError):
        store.is_exist("k")


def test_discover_rest_accepts_working_service():
    transport, _ = _mock_rest()
    url, errors = mc.discover_rest(["http://svc:8080"], transport=transport)
    assert url == "http://svc:8080" and errors == []


def test_select_store_falls_back_to_rest(monkeypatch, fake_env):
    def no_native(*a, **k):
        raise mc.BenchError("no wheel here")
    monkeypatch.setattr(mc, "make_store", no_native)
    rest_store = FakeStore()
    monkeypatch.setattr(mc, "RestStore", lambda *a, **k: rest_store)
    monkeypatch.setattr(mc, "discover_rest",
                        lambda cands, **k: ("http://svc:8080", []))
    targets = MooncakeTargets(master_rpc="h:1", master_metrics="h:2")
    cfg = mc.BenchConfig(transport="auto", label="fb")
    store, kind = mc.select_store(targets, cfg, "engine-host")
    assert kind == "rest" and store is rest_store


def test_select_store_value_cap(monkeypatch, fake_env):
    def no_native(*a, **k):
        raise mc.BenchError("no wheel here")
    monkeypatch.setattr(mc, "make_store", no_native)
    cfg = mc.BenchConfig(transport="rest",
                         value_bytes=95 * 1024 * 1024)
    with pytest.raises(SystemExit) as exc:
        mc.select_store(MooncakeTargets(master_rpc="h:1",
                                        master_metrics="h:2"),
                        cfg, "host")
    assert "100MB" in str(exc.value)


def test_bench_forced_rest_end_to_end(fake_env, monkeypatch, capsys):
    rest = FakeStore()
    monkeypatch.setattr(mc, "RestStore", lambda *a, **k: rest)
    monkeypatch.setattr(mc, "discover_rest",
                        lambda cands, **k: ("http://svc:8080", []))
    monkeypatch.setattr(mc, "make_store",
                        lambda *a, **k: (_ for _ in ()).throw(
                            mc.BenchError("no wheel")))
    cfg = mc.BenchConfig(objects=10, value_bytes=256, concurrency=2,
                         phases=("put", "get"), transport="auto",
                         label="rest")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    out = capsys.readouterr().out
    assert "HTTP REST store service" in out
    assert rest.data == {}                 # cleanup happened over REST too


# ---------------------------------------------------------- batch phases --
def test_batch_phases_end_to_end(fake_env, capsys):
    store, _ = fake_env
    cfg = mc.BenchConfig(objects=24, value_bytes=512, concurrency=2,
                         batch_size=8,
                         phases=("put_batch", "get_batch", "batch_is_exist"),
                         label="bat")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    out = capsys.readouterr().out
    assert "Batch detail" in out and "bs=8" in out
    jsons = [f for f in os.listdir("runs") if f.endswith(".json")]
    doc = json.load(open(os.path.join("runs", jsons[0])))
    by = {p["phase"]: p for p in doc["phases"]}
    assert by["put_batch"]["ok"] == 24
    assert by["put_batch"]["batch_size"] == 8
    assert by["put_batch"]["batches"] == 3          # 3 batches of 8 items
    assert by["get_batch"]["verified"] == 24
    assert by["batch_is_exist"]["ok"] == 24
    # per-item derived ≈ batch latency / size (stats round to 4 decimals,
    # so allow the double-rounding band; real wheel latencies are ms-scale)
    bl = by["put_batch"]["batch_latency_ms"]["mean"]
    pi = by["put_batch"]["per_item_ms"]["mean"]
    assert 0 < pi < bl and abs(bl / 8 - pi) < 2e-4
    assert store.data == {}                          # cleanup covered batch keys


def test_batch_reader_without_writer_reports(fake_env, capsys):
    cfg = mc.BenchConfig(objects=4, value_bytes=64, concurrency=1,
                         phases=("get_batch",), label="orphan")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 1
    out = capsys.readouterr().out
    assert "no put/put_batch phase" in out


def test_batch_phases_reject_rest_transport(fake_env, monkeypatch):
    def no_native(*a, **k):
        raise mc.BenchError("no wheel")
    monkeypatch.setattr(mc, "make_store", no_native)
    cfg = mc.BenchConfig(phases=("put", "put_batch"), transport="rest",
                         label="brest")
    with pytest.raises(SystemExit) as exc:
        mc.select_store(MooncakeTargets(master_rpc="h:1",
                                        master_metrics="h:2"),
                        cfg, "host")
    assert "batch" in str(exc.value)


def test_timed_batch_phase(fake_env):
    store, _ = fake_env
    cfg = mc.BenchConfig(seconds=0.05, value_bytes=128, concurrency=2,
                         batch_size=4, phases=("put_batch",), label="tbat")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    assert store.data == {}                          # timed keys cleaned


# ------------------------------------------- shipped-wheel naming reality --
REAL_SEGMENTS = {"total_segments": 2, "segments": [
    {"segment_name": "localhost:14283", "te_endpoint": "localhost:16288",
     "protocol": "tcp", "status": "OK"},
    {"segment_name": "localhost:13937", "te_endpoint": "localhost:16720",
     "protocol": "tcp", "status": "OK"}]}


def test_batch_api_resolves_mixed_wheel_spellings():
    class OnlyPutBatch:
        def put_batch(self, *a, **k):
            return 0
    fn = mc.BenchRunner._batch_api(OnlyPutBatch(), "put")
    assert callable(fn)
    with pytest.raises(mc.BenchError):
        mc.BenchRunner._batch_api(OnlyPutBatch(), "is_exist")


def test_preflight_fails_before_touching_the_store(fake_env, monkeypatch):
    class NoBatch(FakeStore):
        put_batch = None
        put_batch = None
    store = NoBatch()
    monkeypatch.setattr(mc, "import_store_class",
                        lambda: (lambda *a, **k: store))
    cfg = mc.BenchConfig(objects=8, value_bytes=64, concurrency=1,
                         phases=("put", "put_batch"), label="pre")
    with pytest.raises(SystemExit) as exc:
        mc.run_bench("http://engine-host:30000/v1", cfg)
    assert "batch" in str(exc.value)
    assert store.data == {}                   # nothing was ever written
    reports = [f for f in os.listdir("runs")
               if f.startswith("mooncake-bench")
               and (f.endswith(".md") or f.endswith(".json"))] \
        if os.path.isdir("runs") else []
    assert not reports                        # and no report was faked


def test_loopback_segment_warning():
    warn = mc._loopback_segment_warning(REAL_SEGMENTS, endpoint_hint="pro")
    assert warn and "localhost" in warn and "LOCAL_HOSTNAME" in warn
    assert mc._loopback_segment_warning(REAL_SEGMENTS,
                                        endpoint_hint="localhost") is None
    assert mc._loopback_segment_warning(
        {"segments": [{"te_endpoint": "10.0.0.9:1234"}]},
        endpoint_hint="pro") is None


def test_bench_surfaces_loopback_warning_only_when_remote(
        fake_env, monkeypatch, capsys):
    admin = fake_env[1]
    monkeypatch.setattr(
        mc, "snapshot",
        lambda a: {"taken_at": "", "summary": a.summary(),
                   "health": a.health(), "segments_detail": REAL_SEGMENTS,
                   "metrics_text": "# fake"})
    cfg = mc.BenchConfig(objects=4, value_bytes=64, concurrency=1,
                         phases=("put",), label="lb")
    # same node (fixture pins _host_is_local True): warning suppressed
    mc.run_bench("http://engine-host:30000/v1", cfg)
    assert "loopback names" not in capsys.readouterr().out
    # remote + override: warning back
    monkeypatch.setattr(mc, "_host_is_local", lambda host: False)
    mc.run_bench("http://engine-host:30000/v1", cfg, allow_remote=True)
    assert "loopback names" in capsys.readouterr().out


def test_local_buffer_sizes_to_batch_workload():
    one = mc.BenchConfig(value_bytes=1024 * 1024, batch_size=4,
                         concurrency=1)
    assert mc.local_buffer_bytes(one) == 16 * 1024 * 1024   # floor
    big = mc.BenchConfig(value_bytes=1024 * 1024, batch_size=32,
                         concurrency=4)
    assert mc.local_buffer_bytes(big) == int(128 * 1024 ** 2 * 1.25)


def test_cleanup_confirms_removal_despite_oddball_rc(fake_env):
    store, _ = fake_env
    class RmReturnsOne(FakeStore):
        def remove(self, key):
            self.data.pop(key, None)
            return 1                     # some builds: 1 = items removed
    alt = RmReturnsOne()
    import kvpress_pkg.mooncake as _m
    _m.import_store_class_backup = _m.import_store_class
    _m.import_store_class = lambda: (lambda *a, **k: alt)
    try:
        cfg = mc.BenchConfig(objects=8, value_bytes=64, concurrency=1,
                             phases=("put",), label="rc1")
        assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
        assert alt.data == {}            # existence check confirmed them
    finally:
        _m.import_store_class = _m.import_store_class_backup


def test_phase_aliases_accepted(fake_env, capsys):
    store, _ = fake_env
    cfg = mc.BenchConfig(objects=16, value_bytes=256, concurrency=2,
                         batch_size=4,
                         phases=("put", "get", "batch_put", "batch_get"),
                         label="alias")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    jsons = [f for f in os.listdir("runs") if f.endswith(".json")]
    doc = json.load(open(os.path.join("runs", jsons[0])))
    names = [p2["phase"] for p2 in doc["phases"]]
    assert names == ["put", "get", "put_batch", "get_batch"]  # canonical
    assert all(p2["ok"] == 16 for p2 in doc["phases"])
    assert store.data == {}


def test_cli_rejects_unknown_alias():
    import kvpress_pkg.cli as cli
    parser = cli.build_parser()
    args = parser.parse_args(["mooncake", "bench", "--endpoint", "http://e",
                              "--phases", "put,batch_fall"])
    with pytest.raises(SystemExit) as exc:
        cli.mooncake_bench_main(args)
    assert "batch_fall" in str(exc.value)


# ------------------------------------------------------ same-node prereq --
def test_node_check_blocks_remote_bench(fake_env, monkeypatch):
    monkeypatch.setattr(mc, "_host_is_local", lambda host: False)
    cfg = mc.BenchConfig(objects=4, label="node")
    with pytest.raises(SystemExit) as exc:
        mc.run_bench("http://engine-host:30000/v1", cfg)
    assert "--allow-remote" in str(exc.value)
    assert "precondition not met" in str(exc.value)


def test_node_check_blocks_remote_purge(fake_env, monkeypatch):
    monkeypatch.setattr(mc, "_host_is_local", lambda host: False)
    with pytest.raises(SystemExit) as exc:
        mc.run_purge("http://engine-host:30000/v1", yes=False)
    assert "--allow-remote" in str(exc.value)
    assert "precondition not met" in str(exc.value)


def test_allow_remote_override_runs_anyway(fake_env):
    mc._host_is_local_backup = mc._host_is_local
    # fixture pins True; simulate remote then override via flag
    orig = mc._host_is_local
    mc._host_is_local = lambda host: False
    try:
        cfg = mc.BenchConfig(objects=4, value_bytes=64, concurrency=1,
                             phases=("put",), label="remote")
        assert mc.run_bench("http://engine-host:30000/v1", cfg,
                            allow_remote=True) == 0
    finally:
        mc._host_is_local = orig


def test_host_is_local_detects_self_and_loopback():
    import socket
    assert mc._host_is_local("localhost") is True
    assert mc._host_is_local("127.0.0.5") is True
    assert mc._host_is_local(socket.gethostname()) is True
    assert mc._host_is_local("no-such-host.invalid") is None


def test_cli_has_allow_remote_flags():
    import kvpress_pkg.cli as cli
    parser = cli.build_parser()
    for cmd in ("bench", "purge"):
        args = parser.parse_args(["mooncake", cmd, "--endpoint", "http://e",
                                  "--allow-remote"])
        assert args.allow_remote is True


# ------------------------------------------------- timed-mode recycling --
class CountingStore(FakeStore):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.peak = 0

    def put(self, key, value):
        rc = super().put(key, value)
        self.peak = max(self.peak, len(self.data))
        return rc

    def batch_put(self, keys=None, values=None, **kw):
        rc = super().batch_put(keys=keys, values=values)
        self.peak = max(self.peak, len(self.data))
        return rc


def test_timed_put_footprint_stays_bounded(fake_env):
    fake_env[0].close = None
    counting = CountingStore()
    import kvpress_pkg.mooncake as _m
    orig = _m.import_store_class
    _m.import_store_class = lambda: (lambda *a, **k: counting)
    try:
        cfg = mc.BenchConfig(seconds=0.3, value_bytes=4096, concurrency=2,
                             batch_size=8, phases=("put",), label="cyc")
        assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
        assert counting.ok if hasattr(counting, "ok") else True
        # recycle keeps only the in-flight key per worker alive
        assert counting.peak <= 2 * 2 + 2         # workers x (prev+cur)
        assert counting.data == {}
    finally:
        _m.import_store_class = orig


def test_timed_get_seeds_pool_and_cleans(fake_env):
    cfg = mc.BenchConfig(seconds=0.2, objects=16, value_bytes=512,
                         concurrency=2, phases=("get",), label="tseed")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    jsons = [f for f in os.listdir("runs") if f.endswith(".json")]
    doc = json.load(open(os.path.join("runs", jsons[0])))
    getp = doc["phases"][0]
    assert getp["ok"] > 0 and getp["seed_ops"] == 16
    assert getp["verified"] == getp["ok"]
    assert fake_env[0].data == {}                 # seed keys cleaned up


def test_circuit_breaker_stops_early(fake_env, monkeypatch, capsys):
    class DeadStore(FakeStore):
        def put(self, key, value):
            return -7                               # insufficient space
        def batch_put(self, keys=None, values=None, **kw):
            return -7
    dead = DeadStore()
    import kvpress_pkg.mooncake as _m
    orig = _m.import_store_class
    _m.import_store_class = lambda: (lambda *a, **k: dead)
    try:
        cfg = mc.BenchConfig(seconds=30.0, value_bytes=4096, concurrency=1,
                             batch_size=4, phases=("put",), label="brk")
        t0 = time.time()
        rc = mc.run_bench("http://engine-host:30000/v1", cfg)
        elapsed = time.time() - t0
        assert rc == 1 and elapsed < 10            # 30s phase, ended fast
        out = capsys.readouterr().out
        assert "circuit" in out and "capacity" in out
    finally:
        _m.import_store_class = orig


# -------------------------------------------------- reader-only (external) --
def _seed_foreign(store, n, size=777):
    data = {}
    for i in range(n):
        k = "sglang-kv/foreign/%d" % i
        v = bytes([65 + (i % 26)]) * size
        store.data[k] = v
        data[k] = v
    return data


def test_reader_only_reads_existing_keyspaces(fake_env, capsys):
    store, admin = fake_env
    _seed_foreign(store, 20)
    admin.key_list = list(store.data)
    cfg = mc.BenchConfig(objects=12, value_bytes=4096, concurrency=2,
                         phases=("get", "exist"), label="ext")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    out = capsys.readouterr().out
    assert "reader-only run" in out and "read source" in out
    doc = json.load(open(os.path.join("runs", [
        f for f in os.listdir("runs") if f.endswith(".json")][0])))
    getp, existp = doc["phases"][0], doc["phases"][1]
    assert getp["external"] and getp["ok"] == 12 and getp["found"] == 12
    assert getp["fail"] == 0 and existp["found"] == 12
    # foreign bytes are not the bench value: sha must have been skipped
    assert len(store.data) == 20 and admin.key_list            # untouched


def test_reader_only_batch_skips_sha_for_foreign(fake_env):
    store, admin = fake_env
    _seed_foreign(store, 16, size=64)
    admin.key_list = list(store.data)
    cfg = mc.BenchConfig(objects=16, batch_size=4, concurrency=2,
                         value_bytes=4096,
                         phases=("batch_get", "batch_is_exist"),
                         label="extb")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    doc = json.load(open(os.path.join("runs", [
        f for f in os.listdir("runs") if f.endswith(".json")][0])))
    assert doc["phases"][0]["found"] == 16          # get_batch external
    assert doc["phases"][1]["found"] == 16          # batch_is_exist
    assert doc["phases"][0]["ok"] == 16             # no sha failures
    assert len(store.data) == 16


def test_reader_only_partial_eviction_counts_misses(fake_env):
    store, admin = fake_env
    _seed_foreign(store, 10)
    admin.key_list = list(store.data) + ["ghost/%d" % i for i in range(6)]
    cfg = mc.BenchConfig(objects=16, concurrency=1, value_bytes=64,
                         phases=("get",), label="extm")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    doc = json.load(open(os.path.join("runs", [
        f for f in os.listdir("runs") if f.endswith(".json")][0])))
    assert doc["phases"][0]["found"] + doc["phases"][0]["misses"] == 16
    assert doc["phases"][0]["misses"] >= 1


def test_reader_only_empty_keyspace_errors(fake_env, capsys):
    cfg = mc.BenchConfig(objects=4, concurrency=1, value_bytes=64,
                         phases=("get",), label="ext0")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 1
    assert "nothing to read" in capsys.readouterr().out


def test_reader_only_runs_use_no_external_when_writer_present(fake_env):
    # put,get together must stay on the internal sha-verified path
    cfg = mc.BenchConfig(objects=6, concurrency=1, value_bytes=64,
                         phases=("put", "get"), label="exti")
    assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    doc = json.load(open(os.path.join("runs", [
        f for f in os.listdir("runs") if f.endswith(".json")][0])))
    assert doc["phases"][1]["verified"] == 6
    assert not doc["phases"][1].get("external")


def test_all_keys_parses_text_and_json(monkeypatch):
    m = mc.MasterAdmin("x:1")
    monkeypatch.setattr(m, "_get", lambda path, timeout=5.0: "a\nb\n")
    assert m.all_keys() == ["a", "b"]
    monkeypatch.setattr(m, "_get",
                        lambda path, timeout=5.0: '{"keys": ["k1", "k2"]}')
    assert m.all_keys() == ["k1", "k2"]
    monkeypatch.setattr(m, "_get", lambda path, timeout=5.0: None)
    assert m.all_keys() is None


def test_glog_tee_filters_info_keeps_we(tmp_path):
    repo = str(Path(__file__).resolve().parent.parent)
    child_src = (
        "import sys, os, traceback\n"
        "sys.path.insert(0, %r)\n"
        "try:\n"
        "    from kvpress_pkg.mooncake import _GlogTee\n"
        "    t = _GlogTee()\n"
        "    t.activate('tee.log')\n"
        "    sys.stderr.write('I1203 10:00:00.123456 1 real_client.cpp:9003]"
        " offload chatter\\n')\n"
        "    sys.stderr.write('W1203 10:00:01.123456 1 client_service.cpp:"
        "3639] BatchPut failed\\n')\n"
        "    t.stop()\n"
        "except Exception:\n"
        "    traceback.print_exc(file=sys.__stdout__)\n"
        "    sys.exit(3)\n" % repo)
    import subprocess
    r = subprocess.run([sys.executable, "-c", child_src],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    body = (tmp_path / "tee.log").read_text()
    assert "offload chatter" in body and "BatchPut failed" in body


def test_glog_tee_inactive_is_noop():
    t = mc._GlogTee()
    t.stop()                        # never activated: silent no-op
    assert not t.active


# ------------------------------------------------------ read tier split --
def test_offload_tally_parses_fetch_lines():
    t = mc._OffloadTally()
    t.begin("get")
    t.feed("I1203 14:22:44.621469 2511749 real_client.cpp:9649] Time taken "
           "for batch_get_into_offload_object_internal: 2ms, with "
           "target_rpc_service_addr: localhost:37975, key size: 1, "
           "batch_id: 3041, gc ttl: 5000ms.")
    t.feed("I1203 ... Time taken for batch_get_into_offload_object_internal: "
           "1ms, ... key size: 32, ...")
    t.feed("unrelated line")
    assert t.snapshot("get") == (33, 3)
    assert t.total_lines == 2


def test_tier_split_appears_in_report(fake_env):
    store, _ = fake_env

    off = FakeStore()

    def get(k):          # ~30% of hits "restore from the SSD tier"
        d = off.data.get(k)
        if d and (k[-1] in "012"):
            os.write(2, ("I1203 14:22:44.621469 1 real_client.cpp:9003] "
                         "Time taken for batch_get_into_offload_object_"
                         "internal: 1ms, target: localhost:37975, key "
                         "size: 1, batch_id: 1, gc ttl: 5000ms.\n").encode())
        return d
    off.get = get
    import kvpress_pkg.mooncake as _m
    orig = _m.import_store_class
    _m.import_store_class = lambda: (lambda *a, **k: off)
    try:
        cfg = mc.BenchConfig(objects=10, value_bytes=64, concurrency=1,
                             phases=("put", "get"), label="tier")
        assert mc.run_bench("http://engine-host:30000/v1", cfg) == 0
    finally:
        _m.import_store_class = orig
    doc = json.load(open(os.path.join("runs", [
        f for f in os.listdir("runs") if f.endswith(".json")][0])))
    getp = doc["phases"][1]
    assert getp["offload_items"] >= 1
    md = open(os.path.join("runs", [
        f for f in os.listdir("runs") if f.endswith(".md")][0])).read()
    assert "Read tier split" in md and "SSD offload" in md
    assert "| DRAM" in md
    getp["ok_latency_sum_ms"] > 0


# ------------------------------------------------- nof/dfs tier awareness ----
NOF_SUMMARY = (
    "role=leader, state=serving, service_ready=true, "
    "master={Mem Storage: 0 B / 0 B | NVMe-oF SSD: 1.40 TB / 10.91 TB "
    "(12.9%) | SSD Storage: 0 B / 0 B | Keys: 56156460 (soft-pinned: 0) "
    "| Clients: 0 | Requests (Success/Total per sec): Get=0.00/0.00 "
    "| Eviction: Success/Attempts=0/1, keys=0, size=0 B}, ha={...}")

DFS_SUMMARY = (
    "role=leader, state=serving, service_ready=true, "
    "master={Mem Storage: 0 B / 0 B | NVMe-oF SSD: 0 B / 0 B "
    "| SSD Storage: 0 B / 0 B | DFS: 26.05 GB / 12.00 TB (0.2%) "
    "files=192 | Keys: 2040783 (soft-pinned: 0) | Clients: 0}, ha={...}")

NOF_METRICS = """# HELP master_nof_allocated_bytes Total nof ssd bytes currently allocated
master_allocated_bytes 0
master_total_capacity_bytes 0
master_nof_allocated_bytes 1542184042496
master_total_nof_capacity_bytes 12000000000000
master_dfs_allocated_bytes 0
master_dfs_total_capacity_bytes 0
master_dfs_file_count 0
master_key_count 56418668
master_value_size_bytes_bucket{le="4096.000000"} 1
master_value_size_bytes_sum 1546794631168
nof_segment_allocated_bytes{segment="traddr:192.168.10.100 trsvcid:4420 subnqn:nqn.2026-09.ForinnBase7000.bf3.lsjs:nvme.0 trtype:RDMA adrfam:IPv4 ns:1"} 390140682240
nof_segment_total_capacity_bytes{segment="traddr:192.168.10.100 trsvcid:4420 subnqn:nqn.2026-09.ForinnBase7000.bf3.lsjs:nvme.0 trtype:RDMA adrfam:IPv4 ns:1"} 3000000000000
"""


def test_parse_summary_nof_tier():
    out = mc.parse_summary(NOF_SUMMARY)
    assert out["nof_used_bytes"] == 1.40 * 1024 ** 4
    assert out["nof_total_bytes"] == 10.91 * 1024 ** 4
    assert out.get("ssd_used_bytes") == 0


def test_parse_summary_dfs_tier():
    out = mc.parse_summary(DFS_SUMMARY)
    assert out["dfs_files"] == 192
    assert out["dfs_total_bytes"] == int(12 * 1024 ** 4)
    assert out.get("nof_total_bytes") == 0


def test_parse_tier_metrics_gauges_and_segments():
    out = mc._parse_tier_metrics(NOF_METRICS)
    assert out["master_nof_allocated_bytes"] == 1542184042496
    assert out["master_total_nof_capacity_bytes"] == 12000000000000
    assert out["master_dfs_file_count"] == 0
    segs = out["nof_segments"]
    assert len(segs) == 1
    seg = next(iter(segs.values()))
    assert seg["allocated"] == 390140682240
    assert seg["total"] == 3000000000000
    # bucket/le lines must not leak into the gauges
    assert "master_value_size_bytes_bucket" not in out


def test_parse_tier_metrics_empty_never_raises():
    assert mc._parse_tier_metrics("") == {}
    assert mc._parse_tier_metrics(None) == {}


def _targets(extra=None):
    return MooncakeTargets(master_rpc="m:1", master_metrics="m:2",
                           extra=extra or {})


def test_resolve_placement_mirrors_engine_config():
    r = mc.resolve_placement(mc.BenchConfig(),
                             _targets({"replica_num": 0,
                                       "nof_replica_num": 1}))
    assert (r["replica_num"], r["nof_replica_num"]) == (0, 1)
    assert "engine config" in r["source"]


def test_resolve_placement_mirrors_dfs_config():
    # the engine's DFS deployment uses replica_num=0 / dfs_replica_num=1
    r = mc.resolve_placement(mc.BenchConfig(),
                             _targets({"replica_num": 0, "nof_replica_num": 0,
                                       "dfs_replica_num": 1}))
    assert (r["replica_num"], r["nof_replica_num"],
            r["dfs_replica_num"]) == (0, 0, 1)
    assert r["implied_zero_mem"] is False   # explicit replica_num=0 wins


def test_resolve_placement_dfs_only_implies_zero_mem():
    r = mc.resolve_placement(mc.BenchConfig(dfs_replica_num=1), _targets())
    assert (r["replica_num"], r["dfs_replica_num"]) == (0, 1)
    assert r["implied_zero_mem"] is True


def test_resolve_placement_cli_wins():
    r = mc.resolve_placement(mc.BenchConfig(replica_num=2,
                                            nof_replica_num=1),
                             _targets({"replica_num": 0,
                                       "nof_replica_num": 1}))
    assert (r["replica_num"], r["nof_replica_num"]) == (2, 1)
    assert r["source"].startswith("CLI")


def test_resolve_placement_nof_only_implies_zero_mem():
    r = mc.resolve_placement(mc.BenchConfig(nof_replica_num=1), _targets())
    assert (r["replica_num"], r["nof_replica_num"]) == (0, 1)
    assert r["implied_zero_mem"] is True


def test_resolve_placement_wheel_default():
    r = mc.resolve_placement(mc.BenchConfig(), None)
    assert (r["replica_num"], r["nof_replica_num"]) == (None, None)
    assert r["source"] == "wheel default"


def test_make_replicate_config_none_without_placement():
    assert mc.make_replicate_config(None, None) is None


def test_make_replicate_config_needs_wheel():
    # the offline test host has no mooncake wheel: requesting placement
    # must fail loudly, not silently bench the wrong tier
    with pytest.raises(mc.BenchError):
        mc.make_replicate_config(0, 1)


def _runner(replicate=None):
    runner = mc.BenchRunner(object(), _targets(), mc.BenchConfig(
        value_bytes=64), "t")
    runner.replicate = replicate
    return runner


def test_put_call_passes_config_when_accepted():
    sentinel = object()
    runner = _runner(sentinel)
    seen = {}

    class NewApi:
        def __call__(self, keys=None, values=None, config=None):
            seen["config"] = config
            return 0

    assert runner._put_call(NewApi(), ["k"], [b"v"]) == 0
    assert seen["config"] is sentinel
    assert runner.placement_warnings == []


def test_put_call_falls_back_on_old_wheel():
    runner = _runner(object())

    class OldApi:
        def __init__(self):
            self.last = None

        def __call__(self, *a, **kw):
            self.last = (a, kw)
            if "config" in kw or len(a) == 3:
                raise TypeError("no config parameter")
            return 0

    api = OldApi()
    assert runner._put_call(api, ["k"], [b"v"]) == 0
    assert api.last == ((), {"keys": ["k"], "values": [b"v"]})
    assert len(runner.placement_warnings) == 1


def test_single_put_fallback_warns_once():
    runner = _runner(object())

    class OldStore:
        def put(self, key, value):        # no config param at all
            return 0

    runner.store = OldStore()
    assert runner._single_put("k") == 0
    assert runner._single_put("k") == 0
    assert len(runner.placement_warnings) == 1


def test_size_mult_covers_tb_and_pb():
    # the table used to stop at GB: any TB figure raised KeyError, which
    # parse_summary's blanket except swallowed -- truncating every segment
    # after the TB one (measured on a100's NVMe-oF/DFS masters)
    assert mc.parse_size("2tb") == 2 * 1024 ** 4
    assert mc.parse_size("1pb") == 1024 ** 5
    assert mc._bytes_from_text("1.5 TB") == 1.5 * 1024 ** 4
    assert mc._bytes_from_text("2 PB") == 2 * 1024 ** 5


def test_parse_summary_tb_segment_does_not_truncate_rest():
    out = mc.parse_summary(
        "role=leader, master={Mem Storage: 0 B / 0 B "
        "| NVMe-oF SSD: 1.40 TB / 10.91 TB (12.9%) "
        "| SSD Storage: 0 B / 0 B "
        "| DFS: 26.05 GB / 12.00 TB (0.2%) files=192 "
        "| Keys: 56156460 (soft-pinned: 0) | Clients: 0 "
        "| Eviction: Success/Attempts=0/1, keys=7292, size=0 B}, ha={...}")
    # everything AFTER a TB segment must survive
    assert out["nof_used_bytes"] == 1.40 * 1024 ** 4
    assert out["dfs_files"] == 192
    assert out["keys"] == 56156460
    assert out["clients"] == 0
    assert out["eviction_keys"] == 7292


class _FakeStore:
    """Mimics the a100 wheel's absent-key semantics: get() returns b''
    (not None) for keys the master does not have (measured 2026-12-05)."""

    def __init__(self):
        self.present = set()
        self.value = b""
        self.corrupt = set()

    def put(self, key, value, *a, **kw):
        self.present.add(key)
        return 0

    def get(self, key):
        if key not in self.present:
            return b""
        if key in self.corrupt:
            return bytes(64)          # wrong payload, right length
        return self.value

    def is_exist(self, key):
        return 1 if key in self.present else 0

    def batch_is_exist(self, keys):
        return [1 if k in self.present else 0 for k in keys]


def test_single_get_classifies_empty_as_evicted_not_mismatch():
    store = _FakeStore()
    runner = mc.BenchRunner(store, _targets(), mc.BenchConfig(
        value_bytes=64, objects=4, concurrency=2), "t")
    store.value = runner.value        # the two present keys verify clean
    store.present = {"k0", "k2"}      # k1/k3 absent -> get returns b''
    res = runner._run_phase("get", [["k0", "k1"], ["k2", "k3"]])
    assert (res.ok, res.fail) == (2, 2)
    assert (res.absent, res.corrupt) == (2, 0)
    assert any("evicted/missing: k1" in e for e in res.errors)
    assert not any("sha256 mismatch" in e for e in res.errors)


def test_single_get_classifies_present_wrong_hash_as_corrupt():
    store = _FakeStore()
    runner = mc.BenchRunner(store, _targets(), mc.BenchConfig(
        value_bytes=64, objects=2, concurrency=1), "t")
    store.value = runner.value
    store.present = {"k0", "k1"}
    store.corrupt = {"k1"}            # exists, but payload is wrong
    res = runner._run_phase("get", [["k0", "k1"]])
    assert (res.ok, res.fail) == (1, 1)
    assert (res.absent, res.corrupt) == (0, 1)
    assert any("sha256 mismatch: k1" in e for e in res.errors)


# ------------------------------------------------------- NoF data path ----
def test_hugetlb_alloc_fails_loudly_without_support():
    # offline test host: no libc.so.6 / no hugepages -- must raise
    # BenchError with admin guidance, never crash or silently continue
    with pytest.raises(mc.BenchError):
        mc._hugetlb_alloc(1024 * 1024)


def test_rc_norm():
    assert mc._rc_norm(0) == 0
    assert mc._rc_norm([0, 0, 0]) == 0
    assert mc._rc_norm([0, -800, 0]) == -800
    assert mc._rc_norm([]) == -1
    assert mc._rc_norm("x") == -1


def test_remove_key_force_fallback():
    class LeaseGuarded:
        # a100 NoF keys: plain remove -> -706, force=True -> removed
        def __init__(self):
            self.calls = []

        def remove(self, key, force=False):
            self.calls.append((key, force))
            return 1 if force else -706

    store = LeaseGuarded()
    assert mc._remove_key(store, "k") is True
    assert store.calls == [("k", False), ("k", True)]

    class NoForceParam:
        def remove(self, key):          # older wheel: TypeError on force
            return -706

    assert mc._remove_key(NoForceParam(), "k") is False


def test_nof_placement_without_wheel_fails_at_init():
    # no mooncake wheel on the offline host: requesting NoF placement
    # must fail fast with the actionable BenchError, not half-configure
    with pytest.raises(mc.BenchError):
        mc.BenchRunner(object(), _targets(), mc.BenchConfig(
            value_bytes=64, nof_replica_num=1), "t")


def test_nof_path_not_built_without_placement():
    runner = mc.BenchRunner(object(), _targets(), mc.BenchConfig(
        value_bytes=64), "t")
    assert runner.nof is None and runner._nof_missing == []


def test_nof_get_reads_bytes_not_rc():
    """batch_get_into returns BYTES READ per key on success (measured
    [1048576] for 1MB), not a zero rc.  Full length -> data returned;
    negative/short -> None."""
    import ctypes

    class FakeStore:
        def batch_get_into(self, keys, ptrs, sizes):
            return [sizes[0], -800]

    path = mc.NofDataPath.__new__(mc.NofDataPath)  # skip hugepage init
    path.vb = 4
    path.recvs = [(0x1000, 8)]
    path.store = FakeStore()
    # string_at on a raw pointer would segfault; verify only the
    # interpretation branch by monkeypatching string_at
    orig = ctypes.string_at
    ctypes.string_at = lambda ptr, size: b"xxxx"
    try:
        out = path.get(["a", "b"], 0)
    finally:
        ctypes.string_at = orig
    assert out[0] == b"xxxx"     # 4 == vb -> success, data returned
    assert out[1] is None        # -800 -> failure
