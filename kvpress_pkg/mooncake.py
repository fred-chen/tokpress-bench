"""kvpress mooncake bench|purge: direct mooncake access, engine stack bypassed.

``--endpoint`` addresses the inference engine (SGLang / vLLM) whose HiCache or
KV-offload mounts a mooncake cluster.  The engine adaptor resolves the master
addresses from what the engine itself exposes -- ports are parsed from the
deployment, not hardcoded (mooncake's factory 50051/9003 are only the last
fallback of the resolution chain).  Everything after resolution is
mooncake-native:

  data plane     mooncake.store.MooncakeDistributedStore (the wheel that
                 ships as dependency ``mooncake-transfer-engine`` -- the same
                 client SGLang mounts): put / get / is_exist / remove
  control plane  master HTTP admin API: GET /health /version /metrics
                 /metrics/summary /get_segments_detail, and POST
                 /api/v1/remove_all for purge -- the only mutating call, and
                 only after an explicit --yes.

Reports are Markdown on stdout plus runs/mooncake-bench-<label>-<stamp>.{md,
json} / runs/mooncake-purge-<stamp>.json -- files ``run`` never writes.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import httpx

from .adaptors.base import (MOONCAKE_DEFAULT_ADMIN_PORT,
                            MOONCAKE_DEFAULT_RPC_PORT, MooncakeTargets)
from .detect import Detection, DetectionError, detect
from .report import _table

PURGE_SCHEMA = "kvpress.mooncake-purge/1"
BENCH_SCHEMA = "kvpress.mooncake-bench/1"

_SIZE_RE = re.compile(r"^([0-9.]+)\s*([bkmgtp]?b?)$", re.IGNORECASE)
# b/k/m/g/t/p cover every unit _BYTES_RE and _SIZE_RE capture.  TB and
# PB were missing: a TB figure raised KeyError inside parse_summary,
# which the outer except swallowed -- silently truncating everything
# after the TB segment (keys/clients/eviction lost on TB-reporting
# masters such as a100's NVMe-oF and DFS tiers).
_SIZE_MULT = {"b": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3,
              "t": 1024 ** 4, "p": 1024 ** 5}


# batch phases: API name -> underlying single-op name
BATCH_PHASES = {"put_batch": "put", "get_batch": "get",
                "batch_is_exist": "exist"}
ALL_PHASES = ("put", "get", "exist", "put_batch", "get_batch",
              "batch_is_exist")
# shipped wheels spell the batch calls both ways across versions
# (put_batch/get_batch verb-first in the 0.3.14 pybind, batch_* prefix-first
# in other builds); the CLI accepts either spelling and normalizes to the
# canonical name used in key paths, phase tables and JSON.
PHASE_ALIASES = {"batch_put": "put_batch", "batch_get": "get_batch",
                 "is_exist_batch": "batch_is_exist"}


def normalize_phase(name: str) -> str:
    return PHASE_ALIASES.get(name, name)


class BenchError(SystemExit):
    """Fatal, user-facing failure (exit 2 like DetectionError)."""


def parse_size(text: Any, default: Optional[int] = None) -> Optional[int]:
    """'1mb' / '16gb' / '4096' -> bytes.  None when unset and no default."""
    if text is None:
        return default
    if isinstance(text, (int, float)):
        return int(text)
    m = _SIZE_RE.match(str(text).strip())
    if not m:
        raise BenchError("cannot parse size %r (use 4096, 64kb, 1mb, 16gb)"
                         % text)
    unit = m.group(2).lower().rstrip("b") or "b"
    return int(float(m.group(1)) * _SIZE_MULT[unit[0]])


def format_bytes(n: Optional[float]) -> str:
    if n is None:
        return "-"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(value) < 1024.0 or unit == "PB":
            return "%.2f %s" % (value, unit) if unit != "B" else "%d B" % value
        value /= 1024.0
    return "%.0f B" % n


# --------------------------------------------------------------------------
# target resolution
# --------------------------------------------------------------------------
def resolve_targets(endpoint: str, api_key: str = "", insecure: bool = False,
                    master: Optional[str] = None,
                    metrics_port: Optional[int] = None,
                    timeout: float = 5.0) -> Tuple[Detection, MooncakeTargets]:
    """detect -> adaptor parses -> explicit flags win -> defaults last."""
    detection = detect(endpoint, api_key=api_key, insecure=insecure,
                       timeout=timeout)
    probe = {"server_info": detection.server_info,
             "metrics": detection.metrics,
             "version": detection.version,
             "owned_by": detection.owned_by,
             "metric_prefixes": detection.metric_prefixes}
    parsed = detection.adaptor().mooncake_targets(probe)
    host = urlparse(endpoint).hostname or ""
    if parsed is None and not master:
        raise BenchError(
            "engine %s at %s does not expose a resolvable mooncake master "
            "address.\n%s\n  pass --master HOST:PORT (and optionally "
            "--metrics-port PORT) to point at the cluster directly."
            % (detection.engine, endpoint, _mount_hint(detection)))
    if master:
        rpc_host, sep, rpc_port = master.rpartition(":")
        if not sep:                                   # bare host -> default
            rpc_host, rpc_port = master, str(MOONCAKE_DEFAULT_RPC_PORT)
        elif not rpc_host:                            # bare port -> engine host
            rpc_host = host or "127.0.0.1"
        rpc = "%s:%s" % (rpc_host, rpc_port)
        if metrics_port:
            admin_port = metrics_port
        elif parsed:
            admin_port = parsed.master_metrics.rpartition(":")[2]
        else:
            admin_port = MOONCAKE_DEFAULT_ADMIN_PORT
        targets = MooncakeTargets(
            master_rpc=rpc,
            master_metrics="%s:%s" % (rpc_host, admin_port),
            protocol=(parsed.protocol if parsed else "tcp"),
            metadata_server=(parsed.metadata_server if parsed
                             else "P2PHANDSHAKE"),
            segment_size=(parsed.segment_size if parsed else "1gb"),
            tenant_id=(parsed.tenant_id if parsed else "default"),
            ssd_paths=parsed.ssd_paths if parsed else (),
            backend_label=(parsed.backend_label if parsed else "explicit"),
            extra=dict(parsed.extra) if parsed else {})
    else:
        targets = parsed
    return detection, targets.resolved(host)


def _mount_hint(detection: Detection) -> str:
    """True when the engine mounted mooncake but published no address."""
    info = detection.server_info or {}
    metrics = detection.metrics or {}
    if str(info.get("hicache_storage_backend") or "") == "mooncake":
        return ("note: the engine DOES mount mooncake (HiCache storage "
                "backend), but its exposed config lacks master_server_address")
    config = metrics.get("vllm:cache_config_info") or {}
    if isinstance(config, dict) and "mooncake" in str(
            config.get("kv_offloading_backend", "")).lower():
        return ("note: the engine DOES mount mooncake (kv offloading), but "
                "vLLM does not publish the master address over HTTP")
    return "note: no mooncake mount detected on this endpoint"


# --------------------------------------------------------------------------
# master admin HTTP (control plane)
# --------------------------------------------------------------------------
_BYTES_RE = re.compile(r"([0-9.]+)\s*(B|KB|MB|GB|TB|PB)", re.IGNORECASE)


def _bytes_from_text(text: str) -> Optional[float]:
    match = _BYTES_RE.search(text)
    if not match:
        return None
    mult = _SIZE_MULT[match.group(2)[0].lower()]
    return float(match.group(1)) * mult


def parse_summary(text: str) -> Dict[str, Any]:
    """Parse one /metrics/summary line into a flat dict.

    Sample: role=leader, state=serving, service_ready=true, master={Mem
    Storage: 4.19 GB / 16.00 GB (26.2%) | ... | Keys: 819912 ...}, ha={...}
    Unknown shapes degrade to keeping whatever was understood; never raises.
    """
    out: Dict[str, Any] = {"raw": text.strip()}
    try:
        for token in ("role", "state"):
            m = re.search(r"\b%s=([^,]+)" % token, text)
            if m:
                out[token] = m.group(1).strip()
        m = re.search(r"service_ready=(\w+)", text)
        if m:
            out["service_ready"] = m.group(1) == "true"
        master = text[text.find("master={"):] if "master={" in text else ""
        body = master[master.find("{") + 1:master.rfind("}")]
        for segment in body.split(" | "):
            segment = segment.strip()
            name, _, value = segment.partition(":")
            name = name.strip()
            if name == "Keys":
                m = re.match(r"\s*(\d+)", value)
                if m:
                    out["keys"] = int(m.group(1))
            elif name == "Mem Storage":
                parts = _BYTES_RE.findall(value)
                if len(parts) >= 2:
                    out["mem_used_bytes"] = _bytes_from_text(
                        "%s %s" % parts[0])
                    out["mem_total_bytes"] = _bytes_from_text(
                        "%s %s" % parts[1])
            elif name == "SSD Storage":
                parts = _BYTES_RE.findall(value)
                if len(parts) >= 2:
                    out["ssd_used_bytes"] = _bytes_from_text(
                        "%s %s" % parts[0])
                    out["ssd_total_bytes"] = _bytes_from_text(
                        "%s %s" % parts[1])
            elif name == "NVMe-oF SSD":
                # nof-tier masters (e.g. a100's 12TB NVMe-oF cluster)
                # report their real storage here -- the SSD Storage
                # segment stays 0 and used to be the only one parsed
                parts = _BYTES_RE.findall(value)
                if len(parts) >= 2:
                    out["nof_used_bytes"] = _bytes_from_text(
                        "%s %s" % parts[0])
                    out["nof_total_bytes"] = _bytes_from_text(
                        "%s %s" % parts[1])
            elif name == "DFS":
                parts = _BYTES_RE.findall(value)
                if len(parts) >= 2:
                    out["dfs_used_bytes"] = _bytes_from_text(
                        "%s %s" % parts[0])
                    out["dfs_total_bytes"] = _bytes_from_text(
                        "%s %s" % parts[1])
                m = re.search(r"files=(\d+)", value)
                if m:
                    out["dfs_files"] = int(m.group(1))
            elif name == "Clients":
                m = re.match(r"\s*(\d+)", value)
                if m:
                    out["clients"] = int(m.group(1))
            elif name.startswith("Eviction"):
                m = re.search(r"keys=(\d+)", value)
                if m:
                    out["eviction_keys"] = int(m.group(1))
    except Exception:            # summary is best-effort, never fatal
        pass
    return out


_TIER_METRIC_RE = re.compile(
    r"^(master_[a-z_]+|nof_segment_[a-z_]+bytes)"
    r"(?:\{segment=\"([^\"]*)\"\})?\s+([0-9.eE+-]+)$", re.M)


def _parse_tier_metrics(text: str) -> Dict[str, Any]:
    """Authoritative tier gauges from the master's Prometheus /metrics.

    The /metrics/summary line is best-effort prose; this reads the typed
    gauges instead: master_allocated_bytes / master_total_capacity_bytes
    (DRAM), master_nof_allocated_bytes / master_total_nof_capacity_bytes
    (NVMe-oF), master_dfs_* (DFS), plus a per-segment NVMe-oF breakdown
    (nof_segment_*_bytes{segment=...}).  Returns {} on anything absent.
    """
    out: Dict[str, Any] = {}
    segments: Dict[str, Dict[str, int]] = {}
    for m in _TIER_METRIC_RE.finditer(text or ""):
        name, segment, value = m.group(1), m.group(2), m.group(3)
        try:
            num = int(float(value))
        except ValueError:
            continue
        if segment:
            seg = segments.setdefault(segment, {})
            seg["allocated" if "allocated" in name else "total"] = num
        else:
            out[name] = num
    if segments:
        out["nof_segments"] = segments
    return out


class MasterAdmin:
    """GET-only admin access; the single mutating call is remove_all()."""

    def __init__(self, addr: str, timeout: float = 5.0):
        self.addr = addr
        self.base = "http://%s" % addr
        self.timeout = timeout

    def _get(self, path: str, timeout: Optional[float] = None
             ) -> Optional[str]:
        try:
            r = httpx.get(self.base + path, timeout=timeout or self.timeout)
            if r.status_code == 200:
                return r.text
        except httpx.HTTPError:
            pass
        return None

    def alive(self) -> bool:
        try:
            r = httpx.get(self.base + "/health", timeout=self.timeout)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def health(self) -> Optional[Dict[str, Any]]:
        text = self._get("/health")
        try:
            return json.loads(text) if text else None
        except ValueError:
            return None

    def version(self) -> Optional[str]:
        text = self._get("/version")
        if not text:
            return None
        try:
            doc = json.loads(text)
            return str(doc.get("version") or doc)
        except ValueError:
            return text.strip()[:80]

    def summary(self) -> Dict[str, Any]:
        text = self._get("/metrics/summary")
        return parse_summary(text) if text else {"raw": ""}

    def metrics_text(self) -> Optional[str]:
        return self._get("/metrics", timeout=max(10.0, self.timeout))

    def all_keys(self, timeout: float = 30.0) -> Optional[List[str]]:
        """GET /get_all_keys -> list of keys (None = unavailable).  Live
        deployments answer plain text, one key per line; JSON variants are
        tolerated defensively."""
        text = self._get("/get_all_keys", timeout=max(30.0, timeout))
        if text is None:
            return None
        try:
            doc = json.loads(text)
            if isinstance(doc, dict):
                for k in ("keys", "all_keys", "data"):
                    if isinstance(doc.get(k), list):
                        return [str(x) for x in doc[k]]
            if isinstance(doc, list):
                return [str(x) for x in doc]
        except ValueError:
            pass
        return [ln.strip() for ln in text.splitlines() if ln.strip()]

    def segments_detail(self) -> Optional[Any]:
        text = self._get("/get_segments_detail")
        try:
            return json.loads(text) if text else None
        except ValueError:
            return None

    def remove_all(self, force: bool = True,
                   tenant_id: Optional[str] = None,
                   timeout: float = 60.0) -> Dict[str, Any]:
        params = {"force": "true" if force else "false"}
        if tenant_id:
            params["tenant_id"] = tenant_id
        r = httpx.post(self.base + "/api/v1/remove_all", params=params,
                       timeout=timeout)
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        body = body if isinstance(body, dict) else {"raw": body}
        body.setdefault("http_status", r.status_code)
        body["ok"] = r.status_code == 200 and body.get("success") is not False
        return body


class _OffloadTally:
    """Per-phase SSD-offload read attribution.  The wheel client logs one
    real_client.cpp line INSIDE every offload fetch (before the get call
    returns), carrying elapsed ms and key count.  Those lines pass through
    _GlogTee; summing them per phase splits read stats into DRAM-tier vs
    SSD-offload-tier without any extra RPCs."""
    PATTERN = re.compile(
        r"Time taken for batch_get_into_offload_object_internal:\s*(\d+)ms"
        r".*?key size:\s*(\d+)")

    def __init__(self):
        self._lock = threading.Lock()
        self._phase = None
        self._buckets = {}            # phase -> [items, fetch_ms]
        self.total_lines = 0

    def begin(self, phase):
        with self._lock:
            self._phase = phase
            self._buckets.setdefault(phase, [0, 0])

    def feed(self, text):
        m = self.PATTERN.search(text)
        if not m:
            return
        with self._lock:
            self.total_lines += 1
            bucket = self._buckets.setdefault(
                self._phase or "?", [0, 0])
            bucket[0] += int(m.group(2))          # key size (items)
            bucket[1] += int(m.group(1))          # fetch ms

    def snapshot(self, phase):
        with self._lock:
            return tuple(self._buckets.get(phase, (0, 0)))


class _GlogTee:
    """fd-level stderr guardian.  The wheel's C++ logs INFO unconditionally
    on some paths (e.g. every SSD-offload fetch: real_client.cpp:9003), and
    that library copy ignores GLOG_minloglevel.  While phases run, stderr
    is redirected into the report's sidecar client.log; only WARNING/ERROR/
    FATAL glog lines (or everything with --verbose) are echoed to the real
    terminal.  Python-level output (stdout) is untouched."""
    _GLOG = re.compile(r"^([IWEF])\d{4} \d{2}:\d{2}:\d{2}")
    BANNER = "WARNING: Logging before InitGoogleLogging"

    def __init__(self):
        self.active = False
        self._saved = self._reader = self._log = None
        self._thread = None
        self._echo_all = False
        self.on_line = None                       # _OffloadTally.feed

    def activate(self, path: str, echo_all: bool = False) -> None:
        try:
            self._log = open(path, "wb")
        except OSError:
            return
        sys.stderr.flush()
        self._echo_all = echo_all
        self._saved = os.dup(2)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 2)
        os.close(write_fd)
        self._reader = read_fd
        self.active = True
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self):
        buf = b""
        while True:
            try:
                chunk = os.read(self._reader, 65536)
            except OSError:
                break
            if not chunk:
                break
            self._log.write(chunk)
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._route(line)
        if buf:
            self._route(buf)
        self._log.flush()

    def _route(self, line: bytes):
        text = line.decode("utf-8", "replace")
        if self.on_line is not None:
            try:
                self.on_line(text)
            except Exception:                     # noqa: BLE001
                pass
        m = self._GLOG.match(text)
        echo = self._echo_all or m is None or m.group(1) in "WEF"
        if m is None and text.startswith(self.BANNER):
            echo = self._echo_all        # known startup noise
        if echo:
            try:
                os.write(self._saved, line + b"\n")
            except OSError:
                pass

    def stop(self):
        if not self.active:
            return
        self.active = False
        sys.stderr.flush()
        os.dup2(self._saved, 2)          # closes the pipe's last writer
        if self._thread:
            self._thread.join(timeout=2.0)
        try:
            os.close(self._reader)
        except OSError:
            pass
        os.close(self._saved)
        self._log.close()


def _is_loopback_host(name: str) -> bool:
    return name in ("localhost", "::1", "0.0.0.0") or name.startswith("127.")


def _loopback_segment_warning(segments_detail: Any,
                              endpoint_hint: str = "") -> Optional[str]:
    """Segments registered under a loopback name are unreachable from any
    other machine; master will still allocate replicas onto them."""
    if not segments_detail:
        return None
    hosts = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str):
            m = re.match(r"^\[?([A-Za-z_][\w.-]*)\]?:\d+", node)
            if m:
                hosts.add(m.group(1))
    walk(segments_detail)
    loop = sorted(h for h in hosts if _is_loopback_host(h))
    if not loop:
        return None
    # only meaningful when we are (very likely) NOT the master's machine:
    if endpoint_hint and _is_loopback_host(endpoint_hint):
        return None
    return ("cluster segments are registered under loopback names (%s): the "
            "master will allocate replicas onto them, but they are only "
            "reachable from the master's own machine. Bench from the "
            "mooncake host, or restart the engine's mooncake client with a "
            "routable LOCAL_HOSTNAME." % ", ".join(loop))


def _local_host_names() -> List[str]:
    names = ["localhost"]
    for fn in (socket.gethostname, socket.getfqdn):
        try:
            name = fn()
            if name and name not in names:
                names.append(name)
        except OSError:
            pass
    return names


def _host_is_local(host: str) -> Optional[bool]:
    """True/False, or None when it cannot be decided (unresolvable)."""
    if _is_loopback_host(host):
        return True
    names = _local_host_names()
    if host in names or host.split(".")[0] in {n.split(".")[0]
                                               for n in names}:
        return True
    try:
        host_ips = {ai[4][0] for ai in socket.getaddrinfo(host, None)}
    except socket.gaierror:
        return None
    local_ips = set()
    for name in names:
        try:
            local_ips.update(ai[4][0] for ai in socket.getaddrinfo(name,
                                                                   None))
        except socket.gaierror:
            pass
    return bool(host_ips & local_ips)


def node_check(targets: MooncakeTargets, command: str,
               allow_remote: bool) -> None:
    """Usage precondition: bench/purge run on the node hosting the mooncake
    master (and hence the engine).  Remote benches fail outright whenever
    segments registered under loopback names get replicas, and even with
    clean registrations they measure the network path, not mooncake."""
    host = targets.master_rpc.rpartition(":")[0]
    status = _host_is_local(host)
    if status is True or allow_remote:
        return
    detail = ("master host %r is not this machine (local names: %s)"
              % (host, ", ".join(_local_host_names())))
    if status is None:
        detail = ("master host %r does not resolve here, cannot confirm it "
                  "is this machine" % host)
    raise BenchError(
        "precondition not met: `kvpress mooncake %s` must run on the node "
        "hosting the mooncake master/engine.\n  %s\n  override with "
        "--allow-remote (remote runs may fail on loopback-registered "
        "segments and at best measure the network path)." % (command,
                                                             detail))


def snapshot(admin: MasterAdmin) -> Dict[str, Any]:
    return {"taken_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "summary": admin.summary(),
            "health": admin.health(),
            "segments_detail": admin.segments_detail(),
            "metrics_text": admin.metrics_text()}


# --------------------------------------------------------------------------
# data plane via the wheel
# --------------------------------------------------------------------------
def import_store_class():
    try:
        from mooncake.store import MooncakeDistributedStore  # type: ignore
    except ImportError as exc:
        if "libcuda" in str(exc):
            raise BenchError(
                "the installed mooncake wheel is the CUDA build but this "
                "host lacks an NVIDIA driver (%s):\n"
                "  pip uninstall mooncake-transfer-engine\n"
                "  pip install 'mooncake-transfer-engine-non-cuda>=0.3.14'"
                "\n"
                "  (same import name `mooncake.store`; install exactly one "
                "of the two variants)" % exc)
        raise BenchError(
            ("the mooncake python client is not importable here: %s\n"
             "  install the dependency:  pip install "
             "'mooncake-transfer-engine-non-cuda>=0.3.14'\n"
             "  note: PyPI publishes manylinux wheels only (cp310-cp314, "
             "x86_64/aarch64).\n"
             "        macOS: run bench from a Linux host (purge needs no "
             "wheel).\n"
             "        Python 3.9: recreate the venv with python3.10+ "
             "(current: %s).") % (exc, sys.version.split()[0]))
    return MooncakeDistributedStore


def local_buffer_bytes(cfg: BenchConfig) -> int:
    """put_batch/get_batch stage EVERY value of EVERY in-flight batch in
    the client's registered local_buffer pool (real_client.cpp allocates
    per item), so the factory 16MB fits single ops but shatters on
    batch_size x value_bytes x concurrency.  Size it to the workload."""
    need = cfg.value_bytes * max(1, cfg.batch_size) * max(1, cfg.concurrency)
    floor = 16 * 1024 * 1024
    if need <= floor:
        return floor
    return min(4 * 1024 ** 3, int(need * 1.25))


def resolve_placement(cfg: "BenchConfig",
                      targets: Optional[MooncakeTargets]) -> Dict[str, Any]:
    """Decide put placement: CLI flags win, then the engine's hicache
    extra-config (replica_num / nof_replica_num), then the wheel default.

    Mirroring the engine is what makes a bench against a nof-only master
    (global_segment_size=0, replica_num=0, nof_replica_num=1) actually
    land data on the NVMe-oF tier: with the wheel default (DRAM replica)
    the master can only hold the bench client's own mounted segment and
    evicts the rest -- measured 2026-12-04 on a100 (7292/8192 evicted).
    """
    extra = dict(getattr(targets, "extra", None) or {})
    replica, nof = cfg.replica_num, cfg.nof_replica_num
    dfs = cfg.dfs_replica_num
    sources: List[str] = []
    if replica is None and "replica_num" in extra:
        try:
            replica = int(extra["replica_num"])
            sources.append("engine config replica_num")
        except (TypeError, ValueError):
            pass
    if nof is None and "nof_replica_num" in extra:
        try:
            nof = int(extra["nof_replica_num"])
            sources.append("engine config nof_replica_num")
        except (TypeError, ValueError):
            pass
    if dfs is None and "dfs_replica_num" in extra:
        try:
            dfs = int(extra["dfs_replica_num"])
            sources.append("engine config dfs_replica_num")
        except (TypeError, ValueError):
            pass
    if cfg.replica_num is not None:
        sources.insert(0, "CLI replica_num")
    if cfg.nof_replica_num is not None:
        sources.insert(0, "CLI nof_replica_num")
    if cfg.dfs_replica_num is not None:
        sources.insert(0, "CLI dfs_replica_num")
    implied = False
    if ((nof or 0) > 0 or (dfs or 0) > 0) and replica is None:
        # backend-tier-only placement mirrors the engine's shape
        # (replica_num=0); an explicit --replica-num always wins
        replica = 0
        implied = True
        sources.append("implied replica_num=0 (backend-tier only)")
    if replica is None and nof is None and dfs is None:
        sources = ["wheel default"]
    return {"replica_num": replica, "nof_replica_num": nof,
            "dfs_replica_num": dfs,
            "source": "; ".join(sources), "implied_zero_mem": implied}


def make_replicate_config(replica_num: Optional[int],
                          nof_replica_num: Optional[int],
                          dfs_replica_num: Optional[int] = None) -> Any:
    """Placement config for puts; None when unset (wheel default applies).
    Raises BenchError when placement is requested but the wheel cannot
    express it (older wheel without ReplicateConfig fields)."""
    if replica_num is None and nof_replica_num is None \
            and dfs_replica_num is None:
        return None
    try:
        from mooncake.store import ReplicateConfig
    except ImportError as exc:
        raise BenchError(
            "placement requested (replica_num=%s nof_replica_num=%s) but "
            "this wheel exposes no mooncake.store.ReplicateConfig"
            % (replica_num, nof_replica_num)) from exc
    config = ReplicateConfig()
    for name, value in (("replica_num", replica_num),
                        ("nof_replica_num", nof_replica_num),
                        ("dfs_replica_num", dfs_replica_num)):
        if value is None:
            continue
        if not hasattr(config, name):
            raise BenchError(
                "this wheel's ReplicateConfig lacks %s; placement cannot "
                "be expressed (need replica_num/nof_replica_num/"
                "dfs_replica_num support)" % name)
        setattr(config, name, int(value))
    return config


_HUGETLB_MMAP_FLAGS = 0x02 | 0x20 | 0x40000   # PRIVATE|ANONYMOUS|HUGETLB


def _hugetlb_alloc(size: int) -> Tuple[int, int]:
    """Allocate a hugepage-backed, 2MB-aligned buffer for NoF/SPDK
    registration.  SPDK registers the whole containing 2MB pages and they
    must be hugepage-backed -- plain malloc memory fails ibv_reg_mr
    (measured 2026-12-05 on a100).  This only CONSUMES free hugepages;
    reserving them is an admin-level machine action (vm.nr_hugepages)."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        hp = 2 * 1024 * 1024
        size = max(hp, (int(size) + hp - 1) // hp * hp)
        addr = libc.mmap(None, size, 3, _HUGETLB_MMAP_FLAGS, -1, 0)
        if addr is None or addr == ctypes.c_void_p(-1).value:
            errno = ctypes.get_errno()
            raise BenchError(
                "MAP_HUGETLB mmap failed (errno %d): NoF placement needs "
                "hugepage-backed buffers and this host has no free "
                "hugepages. Reserving them is an admin action "
                "(vm.nr_hugepages; check HugePages_Free in /proc/meminfo). "
                "Needed here: %s." % (errno, format_bytes(size)))
        return int(addr), size
    except BenchError:
        raise
    except Exception as exc:                     # noqa: BLE001
        raise BenchError(
            "NoF hugepage allocation failed (%s: %s). NoF placement needs "
            "hugepage-backed buffers; see vm.nr_hugepages."
            % (type(exc).__name__, exc))


def _rc_norm(rc: Any) -> int:
    """Normalize a wheel rc (int or per-key list) to one overall code."""
    if isinstance(rc, (list, tuple)):
        vals = []
        for x in rc:
            try:
                vals.append(int(x))
            except (TypeError, ValueError):
                vals.append(-1)
        if not vals:
            return -1
        for v in vals:
            if v != 0:
                return v          # first failing rc, not vals[0]
        return 0
    try:
        return int(rc)
    except (TypeError, ValueError):
        return -1


def _remove_key(store: Any, key: str) -> bool:
    """Remove one key, tolerating both remove() return spellings and the
    NoF lease guard: NoF-replica keys are rejected by plain remove (-706)
    and need force=True (skips lease/replication checks; measured
    2026-12-05 on a100 -- without it bench cleanup silently leaves keys
    behind).  Wheels without the force parameter fall back."""
    try:
        rc = store.remove(key)
    except TypeError:
        rc = None
    except Exception:                            # noqa: BLE001
        return False
    if rc in (0, 1):
        return True
    try:
        rc = store.remove(key, force=True)
    except TypeError:
        return False
    except Exception:                            # noqa: BLE001
        return False
    return rc in (0, 1)


class NofDataPath:
    """Zero-copy data path for NVMe-oF placement (a100-style nof masters).

    The wheel's staged put_batch memory is NOT registered with SPDK, so
    NoF replicas fail at transfer submit (rc=-800, "No translation for
    ptr"); registering plain malloc pages fails ibv_reg_mr because SPDK
    requires hugepage-backed pages.  This path mirrors the engine's own
    integration exactly: MAP_HUGETLB buffers -> store.register_buffer()
    -> batch_put_from/batch_get_into with ReplicateConfig(nof_replica_num
    =1).  All bench keys share one value, so every put reads from the
    single registered send buffer; each worker thread gets its own
    registered receive buffer.
    """

    def __init__(self, store: Any, value: bytes, recv_slots: int,
                 recv_each: int, config: Any):
        import ctypes
        self.store = store
        self.vb = len(value)
        self.recv_each = max(self.vb, int(recv_each))
        self.config = config
        self.send_ptr, self.send_size = _hugetlb_alloc(self.vb)
        ctypes.memmove(self.send_ptr, value, self.vb)
        rc = _rc_norm(store.register_buffer(self.send_ptr, self.send_size))
        if rc != 0:
            raise BenchError("NoF register_buffer(send) failed rc=%s" % rc)
        self.recvs: List[Tuple[int, int]] = []
        for _ in range(max(1, recv_slots)):
            ptr, size = _hugetlb_alloc(self.recv_each)
            rc = _rc_norm(store.register_buffer(ptr, size))
            if rc != 0:
                raise BenchError(
                    "NoF register_buffer(recv slot) failed rc=%s" % rc)
            self.recvs.append((ptr, size))

    def put(self, keys: Sequence[str]) -> Any:
        return self.store.batch_put_from(
            list(keys), [self.send_ptr] * len(keys),
            [self.vb] * len(keys), self.config)

    def get(self, keys: Sequence[str],
            slot: int = 0) -> List[Optional[bytes]]:
        import ctypes
        base, _size = self.recvs[slot % len(self.recvs)]
        keys = list(keys)
        rcs = self.store.batch_get_into(
            keys, [base + i * self.vb for i in range(len(keys))],
            [self.vb] * len(keys))
        per_key = isinstance(rcs, (list, tuple)) and len(rcs) == len(keys)
        out: List[Optional[bytes]] = []
        for i in range(len(keys)):
            v = rcs[i] if per_key else rcs
            try:
                n = int(v)
            except (TypeError, ValueError):
                n = -1
            # batch_get_into returns BYTES READ per key on success
            # (measured 2026-12-05: [1048576] for a 1MB object), not a
            # zero rc -- reading it as an rc mislabels every successful
            # NoF read as a hash failure.  Full length = success; a
            # scalar 0 is accepted for wheels that spell it that way.
            ok = (n == self.vb) or (not per_key and n == 0)
            out.append(ctypes.string_at(base + i * self.vb, self.vb)
                       if ok else None)
        return out

    def close(self) -> None:
        for ptr, size in [(self.send_ptr, self.send_size)] + self.recvs:
            try:
                self.store.unregister_buffer(ptr, size)
            except Exception:                    # noqa: BLE001
                pass


def make_store(targets: MooncakeTargets, segment_bytes: int,
               verbose: bool = False,
               local_buffer: Optional[int] = None,
               protocol_override: Optional[str] = None,
               rdma_device: Optional[str] = None) -> Any:
    """Connect one native client, mirroring SGLang's setup() call shape.

    Protocol and RDMA device default to the engine's exposed config: a
    nof engine mounts with protocol=rdma + device_name=mlx5_x, and
    setup()'s 6th positional argument is rdma_devices (it used to be
    hardcoded "" -- fine for tcp, fatal for rdma).
    """
    store_cls = import_store_class()
    # 1 Hz client-metric dumps flood stderr on deployments that set
    # MC_STORE_CLIENT_METRIC_INTERVAL=1 (a100's container does): the bench
    # does not need periodic reports -- the wheel still prints its
    # teardown summary.  Keep the env for the parent, quiet the child.
    os.environ.pop("MC_STORE_CLIENT_METRIC_INTERVAL", None)
    store = store_cls()
    hostname = (os.environ.get("LOCAL_HOSTNAME")
                or os.environ.get("MOONCAKE_LOCAL_HOSTNAME")
                or socket.gethostname() or "localhost")
    protocol = protocol_override or targets.protocol
    device = rdma_device or ""
    if not device and str(protocol).lower() == "rdma":
        device = str((targets.extra or {}).get("device_name") or "")
    args = (hostname, targets.metadata_server, segment_bytes,
            local_buffer or 16 * 1024 * 1024, protocol, device,
            targets.master_rpc, None)
    _log("connecting mooncake client %s -> %s (protocol %s%s, segment %s, "
         "local buffer %s)"
         % (hostname, targets.master_rpc, protocol,
            (" device %s" % device) if device else "",
            format_bytes(segment_bytes),
            format_bytes(local_buffer or 16 * 1024 * 1024)), verbose)
    ret = store.setup(*args)
    if ret:
        raise BenchError("mooncake setup failed (rc=%s); check reachability "
                         "of master rpc %s from this machine"
                         % (ret, targets.master_rpc))
    return store


# REST body cap of the store service (aiohttp client_max_size=100MB), with
# headroom for JSON framing and the key.
REST_MAX_VALUE_BYTES = 90 * 1024 * 1024


class RestStore:
    """Wheel-free facade over the mooncake store REST service.

    Same call semantics as the native client used by BenchRunner: put ->
    0/non-zero, get -> bytes|None, is_exist -> 1/0, remove -> 0/non-zero.
    ``httpx.Client`` is thread-safe; one instance is shared by all bench
    threads.  Every op costs an HTTP round-trip and values cross a JSON
    boundary, so REST numbers are NOT comparable with native numbers.
    """

    def __init__(self, base_url: str, timeout: float = 120.0,
                 transport: Any = None, pool: int = 16):
        self.base = base_url.rstrip("/")
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=5.0),
            limits=httpx.Limits(max_connections=max(4, pool),
                                max_keepalive_connections=max(4, pool)),
            transport=transport)          # injectable for tests

    def put(self, key: str, value: bytes) -> int:
        r = self._client.put(self.base + "/api/put",
                             json={"key": key,
                                   "value": value.decode("ascii", "replace")})
        return 0 if r.status_code == 200 else r.status_code

    def get(self, key: str) -> Optional[bytes]:
        r = self._client.get("%s/api/get/%s" % (self.base, key))
        if r.status_code == 200:
            return r.content
        if r.status_code == 404:
            return None
        raise RuntimeError("REST GET %s -> HTTP %d" % (key, r.status_code))

    def is_exist(self, key: str) -> int:
        r = self._client.get("%s/api/exist/%s" % (self.base, key))
        if r.status_code == 200:
            return 1 if r.json().get("exists") else 0
        raise RuntimeError("REST EXIST %s -> HTTP %d" % (key, r.status_code))

    def remove(self, key: str) -> int:
        r = self._client.delete("%s/api/remove/%s" % (self.base, key))
        return 0 if r.status_code == 200 else r.status_code

    def close(self) -> None:
        self._client.close()


def rest_probe(store: RestStore) -> Optional[str]:
    """Micro put->get->remove round-trip; None when the service works."""
    key = "kvpress-probe-%d" % (time.time_ns() % 10 ** 12)
    try:
        if store.put(key, b"ping") != 0:
            return "PUT failed"
        if store.get(key) != b"ping":
            return "GET mismatch"
        store.remove(key)
        return None
    except httpx.HTTPError as exc:
        return "unreachable (%s)" % type(exc).__name__
    except Exception as exc:                       # noqa: BLE001
        return str(exc)[:80]


def discover_rest(candidates: Sequence[str], timeout: float = 5.0,
                  transport: Any = None) -> Tuple[Optional[str], List[str]]:
    errors: List[str] = []
    for url in candidates:
        store = RestStore(url, timeout=timeout, transport=transport)
        problem = rest_probe(store)
        store.close()
        if problem is None:
            return url, errors
        errors.append("%s: %s" % (url, problem))
    return None, errors


def select_store(targets: MooncakeTargets, cfg: BenchConfig,
                 endpoint_host: str, verbose: bool = False
                 ) -> Tuple[Any, str]:
    """auto: native wheel first, REST fallback; or an explicit choice."""
    want = cfg.transport
    native_err = None
    if want in ("auto", "native"):
        try:
            store = make_store(targets, cfg.segment_bytes, verbose,
                               local_buffer=getattr(cfg,
                                                    "local_buffer_bytes",
                                                    None),
                               protocol_override=getattr(cfg, "protocol",
                                                         None),
                               rdma_device=getattr(cfg, "rdma_device",
                                                   None))
            return store, "native"
        except BenchError as exc:
            native_err = str(exc)
            if want == "native":
                raise
    if any(phase in BATCH_PHASES for phase in cfg.phases):
        raise BenchError(
            "--phases %s use the wheel's batch API (put_batch/get_batch/"
            "batch_is_exist); the store REST service has no batch routes."
            "%s  Run bench where the mooncake wheel is importable "
            "(--transport native), or drop the batch phases."
            % (",".join(normalize_phase(ph) for ph in cfg.phases
                        if normalize_phase(ph) in BATCH_PHASES),
               ("\n  native attempt: %s\n" % native_err.splitlines()[0]
                if native_err else "\n")))
    if cfg.value_bytes > REST_MAX_VALUE_BYTES:
        raise BenchError(
            "REST transport: --value-size exceeds the store service's "
            "100MB request-body cap (%s > %s); use the native wheel "
            "transport for large objects"
            % (format_bytes(cfg.value_bytes),
               format_bytes(REST_MAX_VALUE_BYTES)))
    candidates = ([cfg.rest_url] if cfg.rest_url else
                  ["http://%s:%d" % (h, cfg.rest_port)
                   for h in dict.fromkeys(
                       [endpoint_host,
                        targets.master_rpc.rpartition(":")[0]] if endpoint_host
                       else [targets.master_rpc.rpartition(":")[0]])])
    _log("REST candidates: %s" % ", ".join(candidates), verbose)
    url, errors = discover_rest(candidates)
    if url is None:
        raise BenchError(
            "no mooncake data-plane transport available:\n"
            "  native: %s\n  rest: %s\n"
            "  start the store REST service (ships with the wheel):\n"
            "      python -m mooncake.mooncake_store_service "
            "--port %d --config <mooncake_config.json>\n"
            "  then re-run, or point --rest-url at an existing one."
            % (native_err or "skipped", "; ".join(errors) or "none probed",
               cfg.rest_port))
    _log("REST store service at %s" % url, verbose)
    return RestStore(url, timeout=120.0,
                     pool=cfg.concurrency * 2), "rest"


# --------------------------------------------------------------------------
# latency stats
# --------------------------------------------------------------------------
def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    idx = (len(ordered) - 1) * pct / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 4)


def latency_stats(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": round(sum(values) / len(values), 4),
            "p50": percentile(values, 50), "p90": percentile(values, 90),
            "p95": percentile(values, 95), "p99": percentile(values, 99),
            "min": round(min(values), 4), "max": round(max(values), 4)}


# --------------------------------------------------------------------------
# bench
# --------------------------------------------------------------------------
@dataclass
class BenchConfig:
    objects: int = 256
    value_bytes: int = 1024 * 1024
    concurrency: int = 4
    phases: Tuple[str, ...] = ("put", "get")
    seconds: float = 0.0             # 0 = fixed --objects count
    warmup_ratio: float = 0.1
    verify: bool = True
    keep_keys: bool = False
    segment_bytes: int = 1024 ** 3
    label: str = "bench"
    transport: str = "auto"            # auto | native | rest
    rest_url: Optional[str] = None
    rest_port: int = 8080
    batch_size: int = 32
    local_buffer_bytes: int = 16 * 1024 * 1024   # sized by run_bench
    # put placement (None = mirror the engine's hicache extra-config;
    # both None = wheel default, typically DRAM-only replica_num=1)
    replica_num: Optional[int] = None
    nof_replica_num: Optional[int] = None
    dfs_replica_num: Optional[int] = None
    protocol: Optional[str] = None        # None = parsed from engine
    rdma_device: Optional[str] = None     # None = parsed from engine


@dataclass
class PhaseResult:
    phase: str
    latencies_ms: List[float] = field(default_factory=list)
    warm_excluded: int = 0
    ok: int = 0
    fail: int = 0
    errors: List[str] = field(default_factory=list)
    duration_s: float = 0.0
    verified: int = 0
    mismatch: int = 0
    missing: int = 0
    bytes_moved: int = 0
    batch_size: int = 0
    batches: int = 0
    batch_latencies_ms: List[float] = field(default_factory=list)
    stopped_reason: Optional[str] = None
    seed_ops: int = 0
    external: bool = False
    found: int = 0
    misses: int = 0
    offload_items: Optional[int] = None
    offload_fetch_ms: int = 0
    offload_rpc_restores: Optional[int] = None   # get_offload_rpc_read_count delta
    absent: int = 0          # failed-get keys proven absent (evicted)
    corrupt: int = 0         # failed-get keys present but hash-failed
    ok_latency_sum_ms: float = 0.0

    def to_json(self) -> Dict[str, Any]:
        return {"phase": self.phase, "ops": self.ok + self.fail,
                "ok": self.ok, "fail": self.fail,
                "warmup_excluded": self.warm_excluded,
                "duration_s": round(self.duration_s, 4),
                "errors": self.errors[:5], "latency_ms": latency_stats(
                    self.latencies_ms),
                "ok_latency_sum_ms": round(self.ok_latency_sum_ms, 1),
                "offload_items": self.offload_items,
                "offload_fetch_ms": self.offload_fetch_ms or None,
                "offload_rpc_restores": self.offload_rpc_restores,
                "absent": self.absent or None,
                "corrupt": self.corrupt or None,
                "external": self.external or None,
                "found": self.found if self.external else None,
                "misses": self.misses if self.external else None,
                "verified": self.verified, "mismatch": self.mismatch,
                "missing": self.missing,
                "batch_size": self.batch_size or None,
                "batches": self.batches or None,
                "batch_latency_ms": (latency_stats(self.batch_latencies_ms)
                                     if self.batch_latencies_ms else None),
                "stopped_reason": self.stopped_reason,
                "seed_ops": self.seed_ops or None,
                "per_item_ms": (
                    {"mean": round(sum(self.latencies_ms) /
                                   len(self.latencies_ms), 4),
                     "p50": percentile(self.latencies_ms, 50),
                     "p95": percentile(self.latencies_ms, 95),
                     "max": round(max(self.latencies_ms), 4)}
                    if self.latencies_ms else None),
                "ops_per_s": round((self.ok + self.fail) /
                                   self.duration_s, 1) if self.duration_s
                else None,
                "bytes_moved": self.bytes_moved,
                "mb_per_s": round(self.bytes_moved / 1024 / 1024 /
                                  self.duration_s, 2) if self.duration_s
                else None}


class BenchRunner:
    """One client, N threads; keys are unique to this invocation."""

    def __init__(self, store: Any, targets: MooncakeTargets,
                 cfg: BenchConfig, stamp: str):
        self.store = store
        self.targets = targets
        self.cfg = cfg
        self.stamp = stamp
        alphabet = (b"0123456789abcdefghijklmnopqrstuvwxyz"
                    b"ABCDEFGHIJKLMNOPQRSTUVWXYZ+/")
        self.value = bytes(alphabet[(i * 37 + 11) % len(alphabet)]
                           for i in range(min(cfg.value_bytes, 64 * 1024)))
        if cfg.value_bytes > len(self.value):
            reps = cfg.value_bytes // len(self.value) + 1
            self.value = (self.value * reps)[:cfg.value_bytes]
        self.value_sha = hashlib.sha256(self.value).digest()
        self._seq_lock = threading.Lock()
        self._seq = 0
        self.replicate = make_replicate_config(
            getattr(cfg, "replica_num", None),
            getattr(cfg, "nof_replica_num", None),
            getattr(cfg, "dfs_replica_num", None))
        self._placement_warned = False
        self.placement_warnings: List[str] = []
        self.nof = None
        self._nof_missing: List[str] = []
        if (getattr(cfg, "nof_replica_num", None) or 0) > 0:
            self.nof, self._nof_missing = self._build_nof_path(store)

    def key(self, phase: str, worker: int, seq: int) -> str:
        return "kvpress-bench/%s/%s/%s/%d/%d" % (self.cfg.label, self.stamp,
                                                 phase, worker, seq)

    def next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def _placement_fallback_warn(self) -> None:
        if not self._placement_warned:
            self._placement_warned = True
            self.placement_warnings.append(
                "this wheel's put API rejected the ReplicateConfig "
                "argument; placement falls back to the wheel default "
                "(DRAM replica) -- on a backend-tier master the reads "
                "will then measure eviction, not the tier")

    def _put_call(self, api: Any, group: List[str], vals: List[bytes]):
        """batch put with the resolved replica placement when the wheel's
        API accepts a ReplicateConfig; warn once and fall back otherwise.
        Puts are idempotent per key (same value), so a deep TypeError
        retried without config cannot corrupt the dataset."""
        if self.replicate is not None:
            try:
                return api(keys=group, values=vals, config=self.replicate)
            except TypeError:
                pass
            try:
                return api(group, vals, self.replicate)
            except TypeError:
                self._placement_fallback_warn()
        try:
            return api(keys=group, values=vals)
        except TypeError:
            return api(group, vals)

    def _single_put(self, key: str) -> int:
        """single put with placement when expressible (put's binding may
        name the config argument differently across wheel builds)."""
        if self.replicate is None:
            return self.store.put(key, self.value)
        for call in (lambda: self.store.put(key, self.value,
                                            config=self.replicate),
                     lambda: self.store.put(key, self.value,
                                            self.replicate)):
            try:
                return call()
            except TypeError:
                continue
        self._placement_fallback_warn()
        return self.store.put(key, self.value)

    def _build_nof_path(self, store: Any) -> Tuple[Optional[Any], List[str]]:
        """NoF zero-copy data path, or (None, missing-capability list).
        Hugepage/registration failures raise BenchError with admin
        guidance -- before any write, not mid-bench."""
        missing = [m for m in ("register_buffer", "batch_put_from",
                               "batch_get_into")
                   if not hasattr(store, m)]
        try:
            from mooncake.store import ReplicateConfig
            if not hasattr(ReplicateConfig(), "nof_replica_num"):
                missing.append("ReplicateConfig.nof_replica_num")
        except ImportError:
            missing.append("mooncake.store.ReplicateConfig")
        if missing:
            return None, missing
        config = make_replicate_config(
            self.cfg.replica_num, self.cfg.nof_replica_num,
            getattr(self.cfg, "dfs_replica_num", None))
        recv_each = max(1, self.cfg.value_bytes) \
            * max(1, self.cfg.batch_size)
        try:
            return NofDataPath(store, self.value,
                               max(1, self.cfg.concurrency), recv_each,
                               config), []
        except BenchError as exc:
            raise BenchError(
                "NoF data-path setup failed (nof_replica_num=%s): %s"
                % (self.cfg.nof_replica_num, exc))

    # candidate wheel spellings per batch op -- shipped wheels mix styles:
    # 0.3.14 non-cuda has put_batch + batch_is_exist + get_batch_buffer,
    # older source builds exposed get_batch.  Probed, not guessed; see
    # tests.  CLI phase names stay put_batch/get_batch/batch_is_exist.
    BATCH_API_CANDIDATES = {
        "put": ("put_batch", "batch_put"),
        "get": ("get_batch", "batch_get"),
        "is_exist": ("batch_is_exist", "is_exist_batch"),
    }

    @classmethod
    def _batch_api(cls, store: Any, op: str):
        for name in cls.BATCH_API_CANDIDATES[op]:
            fn = getattr(store, name, None)
            if fn is not None:
                return fn
        raise BenchError(
            "this wheel exposes no batch %s API (tried: %s)"
            % (op, ", ".join(cls.BATCH_API_CANDIDATES[op])))

    def _run_batch_phase(self, phase: str, keys_by_worker: List[List[str]],
                         external: bool = False) -> PhaseResult:
        single = BATCH_PHASES[phase]
        bs = max(1, self.cfg.batch_size)
        res = PhaseResult(phase=phase, batch_size=bs, external=external)
        started = time.perf_counter()
        api = self._batch_api(self.store, single if single != "exist"
                              else "is_exist")

        def chunks(seq: List[str]) -> List[List[str]]:
            return [seq[i:i + bs] for i in range(0, len(seq), bs)]

        def worker(worker_id: int):
            lat: List[float] = []
            errs: List[str] = []
            ok = fail = found = nbytes = 0
            written: List[str] = []
            failed_keys: List[str] = []
            for group in chunks(keys_by_worker[worker_id]):
                t0 = time.perf_counter()
                try:
                    if single == "put":
                        if self.nof is not None:
                            rc = self.nof.put(group)
                            good = _rc_norm(rc) == 0
                        else:
                            vals = [self.value] * len(group)
                            rc = self._put_call(api, group, vals)
                            good = rc == 0
                        if good:
                            written.extend(group)
                        elif len(errs) < 5:
                            errs.append("put_batch rc=%s: %d keys"
                                        % (rc, len(group)))
                    elif single == "get":
                        if self.nof is not None:
                            got = self.nof.get(group, worker_id)
                        else:
                            try:
                                got = api(keys=group)
                            except TypeError:
                                got = api(group)
                        good = isinstance(got, (list, tuple)) and \
                            len(got) == len(group)
                        if good and external:
                            vals = [v for v in got if v]
                            found += len(vals)
                            nbytes += sum(len(v if isinstance(v, bytes)
                                              else bytes(v))
                                          for v in vals)
                        elif good:
                            bad = None
                            for k, v in zip(group, got):
                                if v is None or len(v) == 0:
                                    bad = k
                                    break
                                if hashlib.sha256(
                                        v if isinstance(v, bytes)
                                        else bytes(v)).digest() \
                                        != self.value_sha:
                                    bad = k
                                    break
                            if bad is not None:
                                good = False
                                # one bad key fails the batch; the whole
                                # group is suspect and gets classified
                                # against the master after timing
                                failed_keys.extend(group)
                    else:    # exist
                        try:
                            flags = api(keys=group)
                        except TypeError:
                            flags = api(group)
                        shape = (isinstance(flags, (list, tuple))
                                 and len(flags) == len(group))
                        if external:
                            good = shape
                            if shape:
                                found += sum(1 for f in flags
                                             if int(f) == 1)
                        else:
                            good = shape and all(int(f) == 1
                                                 for f in flags)
                            if shape and not good and len(errs) < 5:
                                for k, f in zip(group, flags):
                                    fv = int(f)
                                    if fv == 0 and len(errs) < 5:
                                        errs.append("not exist: %s" % k)
                                    elif fv < 0 and len(errs) < 5:
                                        errs.append("exist error: %s" % k)
                except Exception as exc:            # noqa: BLE001
                    good = False
                    errs.append("%s: %s" % (type(exc).__name__, exc))
                ms = (time.perf_counter() - t0) * 1000.0
                if good:
                    ok += len(group)
                else:
                    fail += len(group)
                lat.append((ms, len(group)))
            return (lat, errs[:5], ok, fail, written, found, nbytes,
                    failed_keys[:1024])

        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            results = [f.result() for f in
                       [pool.submit(worker, w) for w
                        in range(self.cfg.concurrency)]]
        all_batch = [v for r in results for v in r[0]]      # (ms, n_items)
        cut = int(len(all_batch) * max(0.0, min(0.9,
                                                self.cfg.warmup_ratio)))
        res.warm_excluded = sum(n for _ms, n in all_batch[:cut])
        res.batch_latencies_ms = [ms for ms, _n in all_batch[cut:]]
        res.batches = len(res.batch_latencies_ms)
        # per-item derived series: every item in a batch shares its time
        for ms, n in all_batch[cut:]:
            res.latencies_ms.extend([ms / n] * n)
        res.ok = sum(r[2] for r in results)
        res.fail = sum(r[3] for r in results)
        res.errors = [e for r in results for e in r[1]][:10]
        # classify failed-get keys against the master: absent (evicted /
        # never placed) vs corrupt (present but hash-failed).  Exist probes
        # run AFTER latency capture, so diagnostics never pollute timing.
        if single == "get" and not external:
            suspect = [k for r in results for k in r[7]]
            if suspect:
                try:
                    exist_api = self._batch_api(self.store, "is_exist")
                except BenchError:
                    exist_api = None
                if exist_api is None:
                    res.errors = ("unclassified get failures: %d keys (no "
                                  "batch exist API)" % len(suspect),) \
                        + tuple(res.errors)
                else:
                    absent = corrupt = 0
                    cls_errs: List[str] = []
                    for i in range(0, len(suspect), 256):
                        chunk = suspect[i:i + 256]
                        try:
                            try:
                                flags = exist_api(keys=chunk)
                            except TypeError:
                                flags = exist_api(chunk)
                        except Exception:               # noqa: BLE001
                            continue
                        if not (isinstance(flags, (list, tuple))
                                and len(flags) == len(chunk)):
                            continue
                        for k, f in zip(chunk, flags):
                            fv = int(f)
                            if fv == 0:
                                absent += 1
                                if len(cls_errs) < 5:
                                    cls_errs.append(
                                        "evicted/missing: %s" % k)
                            elif fv == 1:
                                corrupt += 1
                                if len(cls_errs) < 5:
                                    cls_errs.append(
                                        "sha256 mismatch: %s" % k)
                    res.absent, res.corrupt = absent, corrupt
                    res.errors = (cls_errs + list(res.errors))[:10]
        res.ok_latency_sum_ms = sum(ms for r in results
                                    for ms, _n in r[0])
        res.found = sum(r[5] for r in results)
        res.misses = (res.ok + res.fail) - res.found if external else 0
        res.duration_s = time.perf_counter() - started
        ext_bytes = sum(r[6] for r in results)
        res.bytes_moved = ext_bytes if external else (
            res.ok * self.cfg.value_bytes)
        return res

    def _run_phase(self, phase: str, keys_by_worker: List[List[str]],
                   external: bool = False) -> PhaseResult:
        res = PhaseResult(phase=phase, external=external)
        started = time.perf_counter()

        def worker(worker_id: int):
            lat: List[float] = []
            errs: List[str] = []
            keys = keys_by_worker[worker_id]
            ok = fail = found = miss = nbytes = 0
            suspect_keys: List[str] = []
            for seq, key in enumerate(keys):
                t0 = time.perf_counter()
                try:
                    if phase == "put":
                        if self.nof is not None:
                            rc = _rc_norm(self.nof.put([key]))
                        else:
                            rc = self._single_put(key)
                        good = rc == 0
                        if not good and len(errs) < 5:
                            errs.append("put rc=%s: %s" % (rc, key))
                    elif phase == "get":
                        if self.nof is not None:
                            data = self.nof.get([key], worker_id)[0]
                        else:
                            data = self.store.get(key)
                        if external:      # foreign values: presence, not sha
                            good = True
                            if data:
                                found += 1
                                nbytes += len(data)
                            else:
                                miss += 1
                        else:
                            # this wheel returns b'' (not None) for absent
                            # keys -- empty counts as missing, otherwise
                            # every evicted key is mislabelled a hash
                            # mismatch (the 2026-12-04 a100 pattern)
                            good = bool(data)
                            if not good:
                                suspect_keys.append(key)
                            elif hashlib.sha256(data).digest() \
                                    != self.value_sha:
                                good = False
                                suspect_keys.append(key)
                    elif phase == "exist":
                        r = self.store.is_exist(key)
                        if external:
                            good = r >= 0
                            found += 1 if r == 1 else 0
                            miss += 1 if r == 0 else 0
                        else:
                            good = r == 1
                            if not good and len(errs) < 5:
                                errs.append("not exist(-1=%s): %s"
                                            % (r, key))
                    else:
                        raise BenchError("unknown phase %r" % phase)
                except Exception as exc:            # noqa: BLE001
                    good = False
                    errs.append("%s: %s" % (type(exc).__name__, exc))
                ms = (time.perf_counter() - t0) * 1000.0
                if good:
                    ok += 1
                    lat.append(ms)
                else:
                    fail += 1
            return (lat, errs[:5], ok, fail, keys, found, miss, nbytes,
                    suspect_keys[:1024])

        total = sum(len(k) for k in keys_by_worker)
        warm_target = int(total * max(0.0, min(0.9,
                                               self.cfg.warmup_ratio)))
        per_worker_warm = [min(len(k), warm_target // max(1, len(keys_by_worker)))
                           for k in keys_by_worker]
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            futures = [pool.submit(worker, w)
                       for w in range(self.cfg.concurrency)]
            results = [f.result() for f in futures]
        for (lat, errs, ok, fail, _, found, miss, nbytes,
             suspect), warm_n in zip(results, per_worker_warm):
            res.warm_excluded += warm_n
            res.latencies_ms.extend(lat[warm_n:])
            res.ok += ok
            res.fail += fail
            res.errors.extend(errs)
            res.found += found
            res.misses += miss
            res.bytes_moved += nbytes
            res.ok_latency_sum_ms += sum(lat)
        # classify suspect single-get keys (empty data or hash mismatch)
        # with an is_exist re-probe AFTER the timed window: absent ->
        # evicted/missing, present -> genuine sha256 mismatch.  Batch the
        # probes when the wheel exposes them.
        if not external and phase == "get":
            suspects = [k for r in results for k in r[8]]
            if suspects:
                absent = corrupt = 0
                cls: List[str] = []
                for i in range(0, len(suspects), 256):
                    chunk = suspects[i:i + 256]
                    flags = None
                    try:
                        flags = self.store.batch_is_exist(chunk)
                    except Exception:               # noqa: BLE001
                        flags = None
                    if not (isinstance(flags, (list, tuple))
                            and len(flags) == len(chunk)):
                        flags = []
                        for k in chunk:
                            try:
                                flags.append(int(self.store.is_exist(k)))
                            except Exception:       # noqa: BLE001
                                flags.append(-99)
                    for k, f in zip(chunk, flags):
                        fv = int(f)
                        if fv == 0:
                            absent += 1
                            if len(cls) < 5:
                                cls.append("evicted/missing: %s" % k)
                        elif fv == 1:
                            corrupt += 1
                            if len(cls) < 5:
                                cls.append("sha256 mismatch: %s" % k)
                res.absent, res.corrupt = absent, corrupt
                res.errors = (cls + list(res.errors))[:10]
        res.duration_s = time.perf_counter() - started
        if not external:
            res.bytes_moved = res.ok * self.cfg.value_bytes
        return res

    def _key_plan(self, phase: str) -> List[List[str]]:
        plan: List[List[str]] = [[] for _ in range(self.cfg.concurrency)]
        if self.cfg.seconds > 0:
            return plan                     # dynamic; handled in timed run
        per = [0] * self.cfg.concurrency
        bs = max(1, self.cfg.batch_size)
        for i in range(self.cfg.objects):
            if phase in BATCH_PHASES:
                # assign whole batches round-robin so every batch except
                # the global remainder is full-size
                w = (i // bs) % self.cfg.concurrency
            else:
                w = i % self.cfg.concurrency
            plan[w].append(self.key(phase, w, per[w]))
            per[w] += 1
        return plan

    # ---- timed-mode helpers ------------------------------------------------
    BREAKER_THRESHOLD = 200          # consecutive failures that end a phase

    def _reader_pool(self, worker_id: int, keys_out: List[str]) \
            -> List[str]:
        """Unmeasured seed so timed get/exist have real objects to read;
        pool cycles within the phase, so footprint stays bounded."""
        per_worker = max(1, min(self.cfg.objects, 4096)
                         // max(1, self.cfg.concurrency))
        pool_keys: List[str] = []
        for _ in range(per_worker):
            key = self.key(self.cfg_label_phase, worker_id, self.next_seq())
            if self.store.put(key, self.value) == 0:
                pool_keys.append(key)
                keys_out.append(key)
        return pool_keys

    def _breaker(self, streak: int) -> bool:
        return streak >= self.BREAKER_THRESHOLD

    def timed_phase(self, phase: str) -> Tuple[PhaseResult, List[str]]:
        """--seconds mode.  Writers RECYCLE keys (the previous write is
        removed outside the timed window) so sustained writes never hit the
        cluster capacity wall; readers cycle a pre-seeded pool.  Repeated
        failures trip a circuit breaker instead of spamming for the full
        duration."""
        if self.nof is not None:
            raise BenchError(
                "--seconds timed mode does not support NoF placement yet "
                "(registered-buffer recycling is unimplemented); use "
                "fixed --objects counts")
        if phase in BATCH_PHASES:
            return self._timed_batch_phase(phase)
        res = PhaseResult(phase=phase)
        self.cfg_label_phase = phase
        deadline = time.perf_counter() + self.cfg.seconds
        started = time.perf_counter()
        seed_keys: List[str] = []

        def worker(worker_id: int):
            lat: List[float] = []
            errs: List[str] = []
            written: List[str] = []
            ok = fail = streak = 0
            prev: Optional[str] = None
            pool_keys: List[str] = []
            idx = 0
            if phase in ("get", "exist"):
                pool_keys = self._reader_pool(worker_id, seed_keys)
                if not pool_keys:
                    return lat, ["seed put failed; nothing to read"] \
                        , 0, 0, written
            while time.perf_counter() < deadline:
                if phase == "put":
                    key = self.key(phase, worker_id, self.next_seq())
                    t0 = time.perf_counter()
                    try:
                        good = self._single_put(key) == 0
                    except Exception as exc:        # noqa: BLE001
                        good = False
                        errs.append("%s: %s" % (type(exc).__name__, exc))
                    ms = (time.perf_counter() - t0) * 1000.0
                    if prev is not None:
                        try:                       # unmeasured recycle
                            self.store.remove(prev)
                        except Exception:           # noqa: BLE001
                            pass
                        if prev in written:
                            written.remove(prev)
                    if good:
                        written.append(key)
                        prev = key
                    else:
                        prev = None
                else:
                    key = pool_keys[idx % len(pool_keys)]
                    idx += 1
                    t0 = time.perf_counter()
                    try:
                        if phase == "get":
                            data = self.store.get(key)
                            good = (data is not None
                                    and hashlib.sha256(data).digest()
                                    == self.value_sha)
                        else:
                            good = self.store.is_exist(key) == 1
                    except Exception as exc:        # noqa: BLE001
                        good = False
                        errs.append("%s: %s" % (type(exc).__name__, exc))
                    ms = (time.perf_counter() - t0) * 1000.0
                if good:
                    ok += 1
                    streak = 0
                    lat.append(ms)
                else:
                    fail += 1
                    streak += 1
                    if self._breaker(streak):
                        errs.append("circuit breaker: %d consecutive "
                                    "failures (capacity? see warnings)"
                                    % streak)
                        break
            return lat, errs[:5], ok, fail, written

        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            results = [f.result()
                       for f in [pool.submit(worker, w) for w
                                 in range(self.cfg.concurrency)]]
        all_lat = [v for r in results for v in r[0]]
        cut = int(len(all_lat) * max(0.0, min(0.9, self.cfg.warmup_ratio)))
        res.warm_excluded = cut
        res.latencies_ms = all_lat[cut:]
        res.ok = sum(r[2] for r in results)
        res.fail = sum(r[3] for r in results)
        res.errors = [e for r in results for e in r[1]][:10]
        if any("circuit breaker" in e for e in res.errors):
            res.stopped_reason = "circuit-breaker"
        res.seed_ops = len(seed_keys) or None
        res.duration_s = time.perf_counter() - started
        res.bytes_moved = res.ok * self.cfg.value_bytes
        written = seed_keys + [k for r in results for k in r[4]]
        return res, written

    def _call_batch(self, api, single, group):
        """kwargs-first, positional-fallback; returns the raw result."""
        if single == "put":
            return self._put_call(api, group,
                                  [self.value] * len(group))
        try:
            return api(keys=group)
        except TypeError:
            return api(group)

    def _verify_batch(self, single, group, out):
        if single == "put":
            return out == 0
        if single == "get":
            if not isinstance(out, (list, tuple)) or len(out) != len(group):
                return False
            for v in out:
                if v is None or len(v) == 0:
                    return False
                if hashlib.sha256(v if isinstance(v, bytes) else bytes(v)
                                  ).digest() != self.value_sha:
                    return False
            return True
        return (isinstance(out, (list, tuple)) and len(out) == len(group)
                and all(int(f) == 1 for f in out))

    def _timed_batch_phase(self, phase: str) -> Tuple[PhaseResult, List[str]]:
        single = BATCH_PHASES[phase]
        bs = max(1, self.cfg.batch_size)
        res = PhaseResult(phase=phase, batch_size=bs)
        self.cfg_label_phase = phase
        deadline = time.perf_counter() + self.cfg.seconds
        started = time.perf_counter()
        api = self._batch_api(self.store, single if single != "exist"
                              else "is_exist")
        seed_keys: List[str] = []

        def worker(worker_id: int):
            lat: List[Tuple[float, int]] = []
            errs: List[str] = []
            ok = fail = streak = 0
            written: List[str] = []
            prev_group: List[str] = []
            pool_groups: List[List[str]] = []
            if single in ("get", "exist"):
                keys = self._reader_pool(worker_id, seed_keys)
                pool_groups = [keys[i:i + bs] for i in range(0, len(keys), bs)]
                if not pool_groups:
                    return lat, ["seed put failed; nothing to read"], 0, 0, \
                        written
            gidx = 0
            while time.perf_counter() < deadline:
                if single == "put":
                    group = [self.key(phase, worker_id, self.next_seq())
                             for _ in range(bs)]
                else:
                    group = pool_groups[gidx % len(pool_groups)]
                    gidx += 1
                t0 = time.perf_counter()
                try:
                    good = self._verify_batch(single, group,
                                              self._call_batch(api, single,
                                                               group))
                except Exception as exc:            # noqa: BLE001
                    good = False
                    errs.append("%s: %s" % (type(exc).__name__, exc))
                ms = (time.perf_counter() - t0) * 1000.0
                if single == "put":
                    if prev_group:
                        try:                       # unmeasured recycle
                            for k in prev_group:
                                self.store.remove(k)
                        except Exception:           # noqa: BLE001
                            pass
                        written = [k for k in written
                                   if k not in set(prev_group)]
                    if good:
                        written.extend(group)
                        prev_group = group
                    else:
                        prev_group = []
                if good:
                    ok += len(group)
                    streak = 0
                else:
                    fail += len(group)
                    streak += 1
                    if self._breaker(streak):
                        errs.append("circuit breaker: %d consecutive "
                                    "failed batches (capacity? see "
                                    "warnings)" % streak)
                        break
                lat.append((ms, len(group)))
            return lat, errs[:5], ok, fail, written

        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            results = [f.result() for f in
                       [pool.submit(worker, w) for w
                        in range(self.cfg.concurrency)]]
        all_batch = [v for r in results for v in r[0]]
        cut = int(len(all_batch) * max(0.0, min(0.9, self.cfg.warmup_ratio)))
        res.warm_excluded = sum(n for _ms, n in all_batch[:cut])
        res.batch_latencies_ms = [ms for ms, _n in all_batch[cut:]]
        res.batches = len(res.batch_latencies_ms)
        for ms, n in all_batch[cut:]:
            res.latencies_ms.extend([ms / n] * n)
        res.ok = sum(r[2] for r in results)
        res.fail = sum(r[3] for r in results)
        res.errors = [e for r in results for e in r[1]][:10]
        if any("circuit breaker" in e for e in res.errors):
            res.stopped_reason = "circuit-breaker"
        res.seed_ops = len(seed_keys) or None
        res.duration_s = time.perf_counter() - started
        res.bytes_moved = res.ok * self.cfg.value_bytes
        written = seed_keys + [k for r in results for k in r[4]]
        return res, written

    def prep_keys(self, phases: Sequence[str]) -> Dict[str, List[List[str]]]:
        """Fixed-count keys; get/exist reuse the put phase's keys."""
        plans: Dict[str, List[List[str]]] = {}
        for phase in phases:
            plans[phase] = self._key_plan(phase)
        for reader in ("get", "exist", "get_batch", "batch_is_exist"):
            if reader not in plans:
                continue
            for src in ("put", "put_batch", "get"):
                if src in plans and src != reader:
                    plans[reader] = [list(w) for w in plans[src]]
                    break
        if "get" in plans and "put" in plans:
            plans["get"] = [list(w) for w in plans["put"]]
        if "get_batch" in plans and "put_batch" in plans:
            plans["get_batch"] = [list(w) for w in plans["put_batch"]]
        return plans

    def all_written_keys(self, plans: Dict[str, List[List[str]]]
                         ) -> List[str]:
        keys: List[str] = []
        for src in ("put", "put_batch"):
            if src in plans:
                keys.extend(k for w in plans[src] for k in w)
        return keys


# --------------------------------------------------------------------------
# report rendering
# --------------------------------------------------------------------------
def render_bench_markdown(doc: Dict[str, Any]) -> str:
    cfg = doc["config"]
    lines: List[str] = []
    lines.append("mooncake bench · %s @ %s · master rpc %s · admin %s"
                 % (doc["engine"], doc["endpoint"], doc["master_rpc"],
                    doc["master_metrics"]))
    lines.append("objects=%s · value=%s · concurrency=%s · phases=%s%s"
                 % (cfg["objects"], format_bytes(cfg["value_bytes"]),
                    cfg["concurrency"], ",".join(cfg["phases"]),
                    "" if not cfg["seconds"]
                    else " · %.0fs each" % cfg["seconds"]))
    lines.append("")

    detected = doc["detected"]
    rows = [[k, v] for k, v in detected.items()]
    lines.append("#### Detected mooncake configuration")
    lines.append(_table(("item", "value"), rows or [["-", "-"]]))
    lines.append("")

    tiers = doc.get("tiers") or {}
    tier_sum_rows = []
    for tname, alloc_key, total_key in (
            ("DRAM (mounted segments)", "master_allocated_bytes",
             "master_total_capacity_bytes"),
            ("NVMe-oF SSD", "master_nof_allocated_bytes",
             "master_total_nof_capacity_bytes"),
            ("DFS", "master_dfs_allocated_bytes",
             "master_dfs_total_capacity_bytes")):
        if tiers.get(total_key):
            used = tiers.get(alloc_key)
            tier_sum_rows.append([
                tname, format_bytes(used), format_bytes(tiers[total_key]),
                ("%.1f%%" % (100.0 * used / tiers[total_key]))
                if used is not None else "-"])
    if tier_sum_rows:
        lines.append("#### Storage tiers (master /metrics)")
        lines.append(_table(("tier", "used", "total", "util"),
                            tier_sum_rows))
        segs = tiers.get("nof_segments") or {}
        if segs:
            lines.append("")
            lines.append(_table(
                ("NVMe-oF segment", "allocated", "total"),
                [[seg, format_bytes(v.get("allocated")),
                  format_bytes(v.get("total"))]
                 for seg, v in sorted(segs.items())]))
        lines.append("")

    lines.append("#### Phase results")
    lines.append("(batch phases report per-item derived latency; batch "
                 "latency below)")
    stats_rows = []
    for phase in doc["phases"]:
        lat = phase["latency_ms"]
        label = phase["phase"]
        if phase.get("batch_size"):
            label += "(bs=%d)" % phase["batch_size"]
        stats_rows.append([
            label, phase["ops"], phase["ok"], phase["fail"],
            phase["warmup_excluded"],
            lat.get("mean"), lat.get("p50"), lat.get("p90"), lat.get("p95"),
            lat.get("p99"), lat.get("min"), lat.get("max"),
            phase["ops_per_s"], phase["mb_per_s"],
        ])
    lines.append(_table(
        ("phase", "ops", "ok", "fail", "warm-", "mean ms", "p50", "p90",
         "p95", "p99", "min", "max", "ops/s", "MB/s"),
        stats_rows or [["-"] * 14]))
    lines.append("")

    batch_rows = []
    for phase in doc["phases"]:
        if not phase.get("batch_size"):
            continue
        bl = phase.get("batch_latency_ms") or {}
        batch_rows.append([
            phase["phase"], phase["batch_size"], phase.get("batches"),
            bl.get("mean"), bl.get("p50"), bl.get("p95"), bl.get("p99"),
            bl.get("max"),
            round(phase["ops"] / phase["duration_s"], 1)
            if phase.get("duration_s") and phase.get("ops") is not None
            else None,
        ])
    if batch_rows:
        lines.append("#### Batch detail")
        lines.append(_table(("phase", "batch size", "batches", "mean ms",
                             "p50", "p95", "p99", "max", "items/s"),
                            batch_rows))
        lines.append("")

    placement = (doc.get("config") or {}).get("placement") or {}
    nof_only = ((placement.get("nof_replica_num") or 0) > 0
                and not (placement.get("replica_num") or 0))
    tier = [ph for ph in doc.get("phases", [])
            if ph.get("ok") and (ph.get("offload_items") is not None
                                 or ph.get("offload_rpc_restores")
                                 is not None or nof_only)]
    if tier:
        lines.append("#### Read tier split")
        tier_rows = []
        cfgd = doc.get("config", {})
        for ph in tier:
            reads = ph["found"] if ph.get("external") else ph["ok"]
            off = ph["offload_items"]
            restores = ph.get("offload_rpc_restores")
            lat_sum = ph.get("ok_latency_sum_ms", 0.0)
            fetch = ph.get("offload_fetch_ms", 0) or 0
            avg_all = lat_sum / reads if reads else 0.0
            item_bytes = (ph.get("bytes_moved") or 0) / reads                 if ph.get("external") and reads                 else cfgd.get("value_bytes", 0)
            label = ph["phase"] + ("(bs=%d)" % ph.get("batch_size")
                                   if ph.get("batch_size") else "")
            splits = []
            if not ph.get("external") and nof_only:
                # placement says every replica lives on NVMe-oF, so every
                # successful read came from the backend tier
                splits.append(("NVMe-oF (placement)", reads, avg_all,
                               None))
            elif (not ph.get("external") and restores is not None
                  and restores > 0):
                disk = min(restores, reads)
                splits.append(("backend restore (rpc)", disk, avg_all,
                               None))
                if reads - disk > 0:
                    splits.append(("DRAM", reads - disk, avg_all, None))
            else:
                dram = max(reads - (off or 0), 0)
                base = max(lat_sum - fetch, 0.0) / reads if reads else 0.0
                splits.append(("DRAM", dram, base, None))
                if off:
                    splits.append(("SSD offload", off,
                                   base + (fetch / off if off else 0.0),
                                   fetch / off if off else None))
            for tier_name, ops, avg, restore in splits:
                if ops <= 0:
                    continue        # tier untouched: no row, no fiction
                ops_s = 1000.0 * (doc.get("config", {}).get(
                    "concurrency", 1)) / avg if avg > 0 else None
                tier_rows.append([
                    label, tier_name, ops,
                    round(avg, 3) if ops else None,
                    round(restore, 3) if restore else None,
                    round(ops_s, 1) if ops_s else None,
                    round(ops_s * item_bytes / 1048576.0, 2)
                    if ops_s else None])
        lines.append(_table(("phase", "tier", "reads", "avg ms",
                             "restore ms", "ops/s", "MB/s"), tier_rows))
        lines.append("")

    integrity = doc.get("integrity") or {}
    if integrity:
        lines.append("#### Integrity")
        lines.append(_table(("metric", "value"),
                            [[k, v] for k, v in integrity.items()]))
        lines.append("")

    delta = doc.get("master_delta") or {}
    if delta:
        lines.append("#### Master counters (before → after)")
        lines.append(_table(("counter", "before", "after", "delta"),
                            delta))
        lines.append("")

    if doc.get("errors"):
        lines.append("#### Errors")
        for err in doc["errors"]:
            lines.append("- %s" % err)
        lines.append("")
    if doc.get("warnings"):
        lines.append("#### Warnings")
        for warning in doc["warnings"]:
            lines.append("- %s" % warning)
        lines.append("")
    lines.append("files:")
    lines.append("  %s" % doc.get("report_md"))
    lines.append("  %s" % doc.get("report_json"))
    if doc.get("client_log"):
        lines.append("  %s   (wheel client log; terminal shows only "
                     "W/E echoes)" % doc["client_log"])
    return "\n".join(lines)


def _delta_rows(before: Dict[str, Any], after: Dict[str, Any]
                ) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for key, label, fmt in (("keys", "keys", "d"),
                            ("mem_used_bytes", "mem used", "b"),
                            ("ssd_used_bytes", "ssd used", "b"),
                            ("nof_used_bytes", "nof used", "b"),
                            ("dfs_used_bytes", "dfs used", "b"),
                            ("clients", "clients", "d"),
                            ("eviction_keys", "eviction keys", "d")):
        b, a = before.get(key), after.get(key)
        if b is None and a is None:
            continue
        if fmt == "d":
            delta = None if (b is None or a is None) else a - b
            rows.append([label, b, a, delta])
        else:
            delta = None if (b is None or a is None) else a - b
            rows.append([label, format_bytes(b), format_bytes(a),
                         format_bytes(delta)])
    return rows


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def _quiet_glog() -> None:
    """glog defaults to INFO chatter from the client threads on stderr."""
    os.environ.setdefault("GLOG_minloglevel", "2")


def _log(msg: str, verbose: bool) -> None:
    if verbose:
        print("[mooncake] %s" % msg, file=sys.stderr)


def run_bench(endpoint: str, cfg: BenchConfig, api_key: str = "",
              insecure: bool = False,
              master: Optional[str] = None,
              metrics_port: Optional[int] = None,
              as_json: bool = False, verbose: bool = False,
              allow_remote: bool = False) -> int:
    tee = _GlogTee()
    try:
        return _run_bench_inner(endpoint, cfg, api_key, insecure,
                                master, metrics_port, as_json, verbose,
                                allow_remote, tee)
    finally:
        tee.stop()


def _run_bench_inner(endpoint: str, cfg: BenchConfig, api_key: str,
                     insecure: bool,
                     master: Optional[str],
                     metrics_port: Optional[int],
                     as_json: bool, verbose: bool, allow_remote: bool,
                     tee: "_GlogTee") -> int:
    _quiet_glog()          # before the wheel's client initializes glog
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    detection, targets = resolve_targets(endpoint, api_key=api_key,
                                         insecure=insecure,
                                         master=master,
                                         metrics_port=metrics_port)
    placement = resolve_placement(cfg, targets)
    cfg.replica_num = placement["replica_num"]
    cfg.nof_replica_num = placement["nof_replica_num"]
    cfg.dfs_replica_num = placement["dfs_replica_num"]
    node_check(targets, "bench", allow_remote)
    admin = MasterAdmin(targets.master_metrics)
    warnings: List[str] = []
    same_node = _host_is_local(targets.master_rpc.rpartition(":")[0])
    if not admin.alive():
        raise BenchError(
            "master admin API not reachable at http://%s "
            "(parsed from the engine deployment; override with "
            "--metrics-port / --master)" % targets.master_metrics)
    health = admin.health() or {}
    if health.get("status") != "ok" or not health.get("service_ready", True):
        warnings.append("master health: %s" % json.dumps(health)[:200])

    before = snapshot(admin)
    b_keys_before = before["summary"].get("keys")
    _log("before snapshot: %s keys" % b_keys_before, verbose)
    tiers = _parse_tier_metrics(before.get("metrics_text") or "")
    b_sum0 = before["summary"]
    if (placement["nof_replica_num"] or 0) > 0:
        cap_tier = "NVMe-oF"
        cap_total = tiers.get("master_total_nof_capacity_bytes")
        cap_used = tiers.get("master_nof_allocated_bytes")
        if cap_total is None:
            cap_total = b_sum0.get("nof_total_bytes")
            cap_used = b_sum0.get("nof_used_bytes")
    else:
        cap_tier = "DRAM"
        cap_total = (b_sum0.get("mem_total_bytes") or 0) \
            + cfg.segment_bytes
        cap_used = b_sum0.get("mem_used_bytes") or 0
    cap_free = cap_total - cap_used if cap_total is not None else None
    need = cfg.objects * cfg.value_bytes
    if cap_tier == "DRAM" and cap_free is not None and cap_free <= 0 \
            and (placement["nof_replica_num"] or 0) == 0:
        warnings.append(
            "the master exposes no DRAM (mem_total=%s) and the bench "
            "client mounts no segment: DRAM-replica puts will fail "
            "outright (rc=-200 family, measured 2026-12-05 on a100). "
            "Mount a segment (--segment-size) or place on a backend "
            "tier (--nof-replica-num/--dfs-replica-num)."
            % format_bytes(b_sum0.get("mem_total_bytes")))
    if cap_free is not None and need > cap_free:
        warnings.append(
            "capacity: workload (%d objects x %s = %s) exceeds the %s "
            "tier's free capacity (%s). Puts beyond it get evicted by the "
            "master's LRU as newer puts arrive -- measured 2026-12-04 on "
            "a100: 7292/8192 evicted and every read then failed. Reduce "
            "--objects/--value-size, or place on a backend tier the "
            "master can keep (--nof-replica-num 1 when the master "
            "exposes NVMe-oF capacity)."
            % (cfg.objects, format_bytes(cfg.value_bytes),
               format_bytes(need), cap_tier, format_bytes(cap_free)))
    if same_node is not True:      # loopback names are fine on the node
        warn = _loopback_segment_warning(
            before.get("segments_detail"),
            endpoint_hint=urlparse(endpoint).hostname or "")
        if warn:
            warnings.append(warn)

    endpoint_host = urlparse(endpoint).hostname or ""
    cfg.local_buffer_bytes = local_buffer_bytes(cfg)
    client_log = os.path.join(
        "runs", "mooncake-bench-%s-%s.client.log" % (cfg.label, stamp))
    try:
        os.makedirs("runs", exist_ok=True)
    except OSError:
        pass
    tee.activate(client_log, echo_all=verbose)
    tally = _OffloadTally()
    tee.on_line = tally.feed
    store, transport = select_store(targets, cfg, endpoint_host, verbose)
    runner = BenchRunner(store, targets, cfg, stamp)
    if transport == "rest" and (cfg.replica_num is not None
                                or cfg.nof_replica_num is not None):
        warnings.append(
            "REST transport cannot express replica placement (its API "
            "carries no ReplicateConfig); puts use the store service "
            "default")
    # backend-tier placement preflight: one probe put before any real
    # workload.  The standard PyPI wheel is compiled WITHOUT USE_NOF and
    # cannot write the NVMe-oF tier ("no initiator in this process",
    # put rc=-800); DFS masters may reject synchronous writes from a
    # plain client (DFS_SERVICE_UNAVAILABLE, rc=-1601).  Both used to
    # surface as thousands of opaque per-key failures -- fail once,
    # loudly, with the fix.
    if transport == "native" and (("nof_replica_num" in placement
                                   and (placement["nof_replica_num"] or 0) > 0)
                                  or (placement.get("dfs_replica_num") or 0) > 0):
        probe_key = "kvpress-bench/%s/%s/placement-preflight" % (
            cfg.label, stamp)
        probe_rc = None
        probe_err = None
        try:
            if runner.nof is not None:
                probe_rc = _rc_norm(runner.nof.put([probe_key]))
            else:
                probe_rc = runner._put_call(
                    runner._batch_api(store, "put"), [probe_key],
                    [b"\x00" * 4096])
        except Exception as exc:                # noqa: BLE001
            probe_err = "%s: %s" % (type(exc).__name__, str(exc)[:160])
        if probe_rc != 0 or probe_err:
            _remove_key(store, probe_key)
            if runner._nof_missing:
                probe_err = ((probe_err or "") + " | wheel lacks: %s"
                             % ", ".join(runner._nof_missing))
            raise BenchError(
                "backend-tier placement preflight FAILED "
                "(replica_num=%s nof_replica_num=%s dfs_replica_num=%s; "
                "probe put rc=%r%s): this wheel cannot place data on the "
                "requested tier.\n"
                "  - NVMe-oF: the standard PyPI mooncake wheel is compiled "
                "without USE_NOF (no NVMe-oF initiator in this process). "
                "Benching that tier needs the engine's custom build "
                "(USE_NOF + MC_STORE_REGISTER_SPDK=1 + hugepages) -- e.g. "
                "run the bench inside the engine's container.\n"
                "  - DFS: the master rejected the synchronous DFS write "
                "(check the DFS service behind the master, and that the "
                "engine-style client setup is what this tier expects).\n"
                "  - Workaround: bench a tier this wheel can reach "
                "(a DRAM master, or --replica-num 1 against a master with "
                "mounted segments) and treat backend-tier numbers as "
                "out of scope."
                % (cfg.replica_num, cfg.nof_replica_num,
                   cfg.dfs_replica_num, probe_rc,
                   (" err=%s" % probe_err) if probe_err else ""))
        if not _remove_key(store, probe_key):
            warnings.append("placement preflight key %s could not be "
                            "removed (single key; harmless)" % probe_key)
    phases = [normalize_phase(x) for x in cfg.phases]

    # preflight every phase's API now, before any write touches the store
    for phase in phases:
        if phase in BATCH_PHASES:
            single = BATCH_PHASES[phase]
            runner._batch_api(store, "is_exist" if single == "exist"
                              else single)

    timed = cfg.seconds > 0
    written_keys: List[str] = []
    plans: Dict[str, List[List[str]]] = (runner.prep_keys(phases)
                                         if not timed else {})
    # reader-only fixed runs read the EXISTING keyspace (nothing is
    # written or removed): sample --objects keys from /get_all_keys
    ext_total = 0
    if not timed:
        writers0 = [x for x in phases if BATCH_PHASES.get(x, x) == "put"]
        readers = [x for x in phases if BATCH_PHASES.get(x, x)
                   in ("get", "exist")]
        if readers and not writers0:
            avail = admin.all_keys()
            if avail is None:
                warnings.append("master /get_all_keys is unavailable; "
                                "reader-only phases cannot enumerate the "
                                "keyspace")
            elif not avail:
                warnings.append("keyspace is empty and no writer phase was "
                                "requested; nothing to read")
            else:
                take = min(cfg.objects, len(avail))
                sample = random.sample(avail, take)
                ext_total = len(avail)
                for ph in readers:
                    if ph in BATCH_PHASES:
                        bs = max(1, cfg.batch_size)
                        bplan = [[] for _ in range(cfg.concurrency)]
                        for gi in range((take + bs - 1) // bs):
                            bplan[gi % cfg.concurrency].extend(
                                sample[gi * bs:(gi + 1) * bs])
                        plans[ph] = bplan
                    else:
                        plans[ph] = [sample[w::cfg.concurrency]
                                     for w in range(cfg.concurrency)]
                warnings.append(
                    "reader-only run: %s read %d existing keys sampled "
                    "from %d in the cluster; values are foreign so sha256 "
                    "is skipped (presence counted as found/misses), and "
                    "nothing is written or removed"
                    % (",".join(readers), take, len(avail)))
    results: List[PhaseResult] = []
    for phase in phases:
        _log("phase %s: %s" % (
            phase, "%s objects x %s threads" % (cfg.objects, cfg.concurrency)
            if not timed else "%.0fs x %s threads" % (cfg.seconds,
                                                      cfg.concurrency)),
             verbose)
        if transport == "native":
            tally.begin(phase)
        pre_offload = None
        if transport == "native" \
                and BATCH_PHASES.get(phase, phase) == "get":
            try:
                pre_offload = int(store.get_offload_rpc_read_count())
            except Exception:
                pre_offload = None
        timed_keys: List[str] = []
        if timed:
            res, timed_keys = runner.timed_phase(phase)
        else:
            single = BATCH_PHASES.get(phase, phase)
            writers = [p for p in phases if
                       BATCH_PHASES.get(p, p) == "put"]
            if single in ("get", "exist") and not writers \
                    and ext_total == 0:
                res = PhaseResult(phase=phase)     # nothing to read
                res.errors.append("no put/put_batch phase in this run and "
                                  "no readable keyspace; nothing to read")
                results.append(res)
                continue
            ext = ext_total > 0
            if phase in BATCH_PHASES:
                res = runner._run_batch_phase(phase, plans[phase],
                                              external=ext)
            else:
                res = runner._run_phase(phase, plans[phase], external=ext)
        if transport == "native" and BATCH_PHASES.get(phase, phase) == "get":
            if pre_offload is not None:
                try:
                    res.offload_rpc_restores = max(
                        0, int(store.get_offload_rpc_read_count())
                        - pre_offload)
                except Exception:
                    pass
            # the wheel logs each offload fetch synchronously inside the
            # get call; a brief settle covers pump-thread delivery lag
            prev = -1
            settle = time.time() + 0.25
            while time.time() < settle:
                cur = tally.total_lines
                if cur == prev:
                    break
                prev = cur
                time.sleep(0.02)
            res.offload_items, res.offload_fetch_ms = tally.snapshot(phase)
        if phase in ("get", "get_batch"):
            if res.external:
                res.verified, res.mismatch = res.found, res.ok - res.found
            else:
                res.verified, res.mismatch = res.ok, res.fail
        if phase in ("exist", "batch_is_exist"):
            pass  # counts already in ok/fail
        results.append(res)
        if timed:
            written_keys.extend(timed_keys)     # incl. recycle leftovers
                                                # and reader seed keys

    if runner.nof is not None:
        runner.nof.close()
    written = (written_keys if timed
               else runner.all_written_keys(plans))
    removed = 0
    cleanup_fail = 0
    if written and not cfg.keep_keys:
        for key in written:
            try:
                # remove()'s return spelling differs across wheel builds
                # (0 = success code vs 1 = removed count); existence after
                # the call is the ground truth either way.  NoF-replica
                # keys are lease-guarded (-706 without force=True --
                # _remove_key handles both spellings and the guard).
                if _remove_key(store, key) or store.is_exist(key) == 0:
                    removed += 1
                else:
                    cleanup_fail += 1
            except Exception:                       # noqa: BLE001
                cleanup_fail += 1
    elif written and cfg.keep_keys:
        warnings.append("--keep-keys: %d bench objects left in the store "
                        "(prefix kvpress-bench/%s/%s)"
                        % (len(written), cfg.label, stamp))

    if written and not cfg.keep_keys:
        # master counters trail removals briefly; let them settle so the
        # delta table reports reality, not a race
        settle = time.time() + 5.0
        while time.time() < settle:
            keys_now = admin.summary().get("keys")
            if keys_now is None or keys_now <= (b_keys_before or 0):
                break
            time.sleep(0.5)
    after = snapshot(admin)
    _log("after snapshot: %s keys" % after["summary"].get("keys"), verbose)
    b_sum = before["summary"]
    a_sum = after["summary"]
    if (b_sum.get("keys") is not None and a_sum.get("keys") is not None
            and not cfg.keep_keys and written):
        restored = abs(a_sum["keys"] - b_sum["keys"])
        if restored > max(8, 0.02 * b_sum["keys"]):
            warnings.append("master key count did not return to the "
                            "pre-bench value (Δ=%d); cleanup may still be "
                            "settling or other clients are active" % restored)
    evict_delta = None
    if (a_sum.get("eviction_keys") is not None
            and b_sum.get("eviction_keys") is not None):
        evict_delta = a_sum["eviction_keys"] - b_sum["eviction_keys"]
    read_fail = sum(r.fail for r in results
                    if BATCH_PHASES.get(r.phase, r.phase)
                    in ("get", "exist") and not r.external)
    if read_fail and evict_delta and evict_delta * 2 >= read_fail:
        warnings.append(
            "%d read-phase failures coincide with %d keys evicted by the "
            "master during the run (placement replica_num=%s "
            "nof_replica_num=%s dfs_replica_num=%s): reads failed on "
            "evicted keys -- a capacity wall, not corruption"
            % (read_fail, evict_delta, cfg.replica_num,
               cfg.nof_replica_num, cfg.dfs_replica_num))
    warnings.extend(runner.placement_warnings)

    detected = {
        "engine": "%s (%s)" % (detection.engine, detection.confidence),
        "mooncake mount": targets.backend_label,
        "data plane": (
            "native wheel client (MooncakeDistributedStore)"
            if transport == "native" else
            "HTTP REST store service (%s) -- numbers include HTTP+JSON "
            "overhead, not comparable with native"
            % (cfg.rest_url or "auto-discovered")),
        "master rpc": targets.master_rpc,
        "admin (metrics)": targets.master_metrics,
        "protocol": targets.protocol,
        "metadata server": targets.metadata_server,
        "role / state": "%s / %s" % (b_sum.get("role", "-"),
                                     b_sum.get("state", "-")),
        "service_ready": b_sum.get("service_ready"),
        "clients before": b_sum.get("clients"),
        "keys before": b_sum.get("keys"),
        "mem before": "%s / %s" % (format_bytes(b_sum.get("mem_used_bytes")),
                                   format_bytes(b_sum.get("mem_total_bytes"))),
        "ssd before": format_bytes(b_sum.get("ssd_used_bytes")),
        "placement": "replica_num=%s nof_replica_num=%s dfs_replica_num=%s (%s)"
                     % (cfg.replica_num, cfg.nof_replica_num,
                        cfg.dfs_replica_num, placement["source"]),
        "ssd paths": ", ".join(targets.ssd_paths) or "-",
        "version": admin.version() or "-",
        "bench client segment": format_bytes(cfg.segment_bytes),
        "bench client buffer": format_bytes(
            getattr(cfg, "local_buffer_bytes", 16 * 1024 * 1024)),
    }
    if tiers.get("master_total_nof_capacity_bytes"):
        detected["nof before"] = "%s / %s" % (
            format_bytes(tiers.get("master_nof_allocated_bytes")),
            format_bytes(tiers["master_total_nof_capacity_bytes"]))
    if tiers.get("master_dfs_total_capacity_bytes"):
        detected["dfs before"] = "%s / %s (files=%s)" % (
            format_bytes(tiers.get("master_dfs_allocated_bytes")),
            format_bytes(tiers["master_dfs_total_capacity_bytes"]),
            tiers.get("master_dfs_file_count"))
    if runner.nof is not None:
        detected["nof data path"] = (
            "zero-copy, registered hugepage buffers (send %s + %d recv "
            "slots x %s)" % (format_bytes(runner.nof.send_size),
                             len(runner.nof.recvs),
                             format_bytes(runner.nof.recv_each)))
    if ext_total:
        detected["read source"] = ("existing cluster keyspace (%d keys, %d "
                                   "sampled; values foreign, sha skipped)"
                                   % (ext_total, sum(r.ok for r in results
                                                     if r.external)))
    integrity: Dict[str, Any] = {}
    for res in results:
        if res.external:
            integrity["%s found" % res.phase] = res.found
            integrity["%s miss" % res.phase] = res.misses
            continue
        if res.phase == "get":
            integrity["get sha256 verified"] = res.verified
            integrity["get mismatch/fail"] = res.fail
            if res.absent or res.corrupt:
                integrity["get evicted/missing (exist probe)"] = res.absent
                integrity["get present-but-hash-failed"] = res.corrupt
        if res.phase == "exist":
            integrity["exist expected"] = res.ok
            integrity["exist unexpected/fail"] = res.fail
    if written:
        integrity["cleanup removed"] = removed
        integrity["cleanup failed"] = cleanup_fail

    errors = [e for res in results for e in res.errors]
    if any(res.stopped_reason == "circuit-breaker" for res in results):
        warnings.append(
            "a phase stopped early on repeated failures. In --seconds mode "
            "writes recycle keys and readers cycle a seeded pool, so the "
            "usual cause is CLUSTER capacity, not the bench: mem quota "
            "here was %s. Lower --value-size/--batch-size, mount more "
            "segments, or tune the master eviction watermarks."
            % format_bytes(b_sum.get("mem_total_bytes")))
    doc = {
        "schema": BENCH_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "endpoint": endpoint,
        "engine": detection.engine,
        "master_rpc": targets.master_rpc,
        "master_metrics": targets.master_metrics,
        "backend_label": targets.backend_label,
        "targets_extra": targets.extra,
        "config": {"label": cfg.label, "objects": cfg.objects,
                   "value_bytes": cfg.value_bytes,
                   "concurrency": cfg.concurrency, "phases": phases,
                   "seconds": cfg.seconds, "warmup_ratio": cfg.warmup_ratio,
                   "verify": cfg.verify, "keep_keys": cfg.keep_keys,
                   "segment_bytes": cfg.segment_bytes,
                   "transport": transport, "requested_transport":
                   cfg.transport,
                   "rest_url": cfg.rest_url,
                   "placement": placement},
        "detected": detected,
        "tiers": tiers,
        "phases": [r.to_json() for r in results],
        "integrity": integrity,
        "master_delta": _delta_rows(b_sum, a_sum),
        "before": {k: v for k, v in before.items() if k != "metrics_text"},
        "after": {k: v for k, v in after.items() if k != "metrics_text"},
        "metrics_before_len": len(before.get("metrics_text") or ""),
        "metrics_after_len": len(after.get("metrics_text") or ""),
        "errors": errors[:20],
        "warnings": warnings,
    }

    runs = "runs"
    os.makedirs(runs, exist_ok=True)
    try:                       # teardown logs land in the sidecar too
        store.close()          # type: ignore[attr-defined]
    except Exception:           # noqa: BLE001
        pass
    json_path = os.path.join(
        runs, "mooncake-bench-%s-%s.json" % (cfg.label, stamp))
    md_path = os.path.join(runs, "mooncake-bench-%s-%s.md"
                           % (cfg.label, stamp))
    doc["report_json"] = json_path
    doc["report_md"] = md_path
    doc["client_log"] = client_log
    with open(json_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    md = render_bench_markdown(doc)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    print(json.dumps(doc, ensure_ascii=False, indent=2) if as_json else md)
    failed = any(r.fail for r in results)
    return 1 if failed or errors else 0


def run_purge(endpoint: str, yes: bool, dry_run: bool = False,
              tenant_id: Optional[str] = None, api_key: str = "",
              insecure: bool = False,
              master: Optional[str] = None,
              metrics_port: Optional[int] = None, timeout: float = 60.0,
              as_json: bool = False, verbose: bool = False,
              allow_remote: bool = False) -> int:
    _quiet_glog()          # purge touches no store, but keep stderr clean
    detection, targets = resolve_targets(endpoint, api_key=api_key,
                                         insecure=insecure,
                                         master=master,
                                         metrics_port=metrics_port)
    node_check(targets, "purge", allow_remote)
    admin = MasterAdmin(targets.master_metrics)
    if not admin.alive():
        raise BenchError("master admin API not reachable at http://%s "
                         "(override with --metrics-port / --master)"
                         % targets.master_metrics)
    before = snapshot(admin)
    b_sum = before["summary"]
    will = {
        "request": "POST http://%s/api/v1/remove_all?force=true%s"
                   % (targets.master_metrics,
                      "&tenant_id=%s" % tenant_id if tenant_id else ""),
        "keys": b_sum.get("keys"),
        "mem_used": format_bytes(b_sum.get("mem_used_bytes")),
        "ssd_used": format_bytes(b_sum.get("ssd_used_bytes")),
        "clients_connected": b_sum.get("clients"),
    }
    audit: Dict[str, Any] = {
        "schema": PURGE_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "endpoint": endpoint,
        "engine": detection.engine,
        "master_metrics": targets.master_metrics,
        "tenant_id": tenant_id or None,
        "plan": will,
        "before": before["summary"],
        "executed": False,
    }
    _log("before: %s keys, %s mem, %s ssd"
         % (b_sum.get("keys"), will["mem_used"], will["ssd_used"]), verbose)

    if dry_run or not yes:
        audit["note"] = ("not executed; re-run with --yes to perform the "
                         "removal" if not dry_run
                         else "dry-run: no request sent")
        _finish_purge(audit, {}, targets, verbose, as_json)
        print("PURGE NOT EXECUTED — pass --yes to perform it (destructive: "
              "removes every key in this mooncake cluster and notifies all "
              "connected clients to delete their local + SSD copies).")
        return 0

    started = time.perf_counter()
    result = admin.remove_all(force=True, tenant_id=tenant_id,
                              timeout=min(600.0, max(60.0, timeout)))
    audit["executed"] = bool(result.get("ok"))
    audit["remove_all_response"] = result
    audit["elapsed_s"] = round(time.perf_counter() - started, 3)

    deadline = time.time() + max(5.0, timeout)
    settled = None
    while time.time() < deadline:
        settled = admin.summary().get("keys")
        if settled == 0:
            break
        time.sleep(1.0)
    audit["keys_after"] = settled
    audit["keys_zero"] = settled == 0
    if settled != 0:
        audit.setdefault("warnings", []).append(
            "key count after purge = %r (expected 0); master may report "
            "asynchronously — re-check /metrics/summary" % settled)
    _finish_purge(audit, result, targets, verbose, as_json)
    print("purged: removed=%s keys_after=%s"
          % (result.get("removed_count"), settled))
    return 0 if audit["executed"] and audit.get("keys_zero", True) else 1


def _finish_purge(audit: Dict[str, Any], result: Dict[str, Any],
                  targets: MooncakeTargets, verbose: bool,
                  as_json: bool) -> None:
    # local visibility into SSD offload files (works only when the path is
    # on this machine; the authoritative cleanup happens inside each client)
    ssd: Dict[str, Any] = {}
    for path in targets.ssd_paths:
        try:
            with os.scandir(path) as it:
                ssd[path] = sum(1 for _ in it)
        except OSError as exc:
            ssd[path] = "not visible here (%s)" % exc.strerror
    audit["ssd_local_entries"] = ssd or None
    runs = "runs"
    os.makedirs(runs, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = os.path.join(runs, "mooncake-purge-%s.json" % stamp)
    audit["audit_path"] = path
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    _log("audit written: %s" % path, verbose)
    if as_json:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    else:
        plan = audit["plan"]
        print("action:        mooncake purge (remove_all force=true)")
        print("engine:        %s  (%s)" % (audit["engine"], audit["endpoint"]))
        print("admin:         %s" % audit["master_metrics"])
        print("plan:          %s" % plan["request"])
        print("before:        %s keys · %s mem · %s ssd · %s client(s)"
              % (plan["keys"], plan["mem_used"], plan["ssd_used"],
                 plan["clients_connected"]))
        if not audit["executed"]:
            print("executed:      %s" % audit.get("note", "no"))
        else:
            print("removed_count: %s" % result.get("removed_count"))
            print("keys_after:    %s" % audit.get("keys_after"))
        if ssd:
            print("ssd paths:     %s" % ", ".join(
                "%s=%s" % item for item in ssd.items()))
        for warning in audit.get("warnings", []):
            print("warning:       %s" % warning)
        print("audit:         %s" % path)
