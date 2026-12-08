"""Shared adaptor contract: capabilities, attribution and telemetry shapes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class Capabilities:
    tier_breakdown: str            # "full" | "none"
    cached_total: str              # "usage-details" | "unknown"
    telemetry: Sequence[str] = ()
    control: Sequence[str] = ()
    cache_layers: Sequence[str] = ("device",)  # device|host|storage placement
    spec_decode_signal: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {
            "tier_breakdown": self.tier_breakdown,
            "cached_total": self.cached_total,
            "telemetry": list(self.telemetry),
            "control": list(self.control),
            "cache_layers": list(self.cache_layers),
            "spec_decode_signal": self.spec_decode_signal,
        }


@dataclass
class Telemetry:
    """One engine telemetry snapshot (metrics and/or server info)."""

    captured_at: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    server_info: Dict[str, Any] = field(default_factory=dict)
    load: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, Any]:
        return {
            "captured_at": self.captured_at,
            "metrics": self.metrics,
            "server_info": self.server_info,
            "load": self.load,
            "errors": self.errors,
        }


@dataclass
class Attribution:
    """Cache attribution for one request."""

    tier: str                      # miss|device|host|storage|mixed|unavailable
    cached_tokens: Optional[int]
    device: int = 0
    host: int = 0
    storage: int = 0
    storage_backend: Optional[str] = None
    confidence: str = "none"       # high|low|none
    ignored_tokens: int = 0        # below-threshold hits treated as miss
    evidence: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "cached_tokens": self.cached_tokens,
            "device": self.device,
            "host": self.host,
            "storage": self.storage,
            "storage_backend": self.storage_backend,
            "confidence": self.confidence,
            "ignored_tokens": self.ignored_tokens,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class SqueezeState:
    """Engine-reported state used to plan an HBM -> host squeeze."""

    engine: str
    capacity: Optional[int] = None       # device KV capacity, tokens
    free: Optional[int] = None           # free device slots
    evictable: Optional[int] = None      # cached device slots available to evict
    used: Optional[int] = None           # active (locked) device slots
    running: Optional[int] = None
    waiting: Optional[int] = None
    host_total: Optional[int] = None     # host tier capacity, tokens
    host_used: Optional[int] = None
    block_size: int = 1
    estimated: bool = False              # planned from capacity only (no gauges)
    offload_store_bytes: Optional[float] = None
    offload_load_bytes: Optional[float] = None

    def to_json(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "capacity": self.capacity,
            "free": self.free,
            "evictable": self.evictable,
            "used": self.used,
            "running": self.running,
            "waiting": self.waiting,
            "host_total": self.host_total,
            "host_used": self.host_used,
            "block_size": self.block_size,
            "estimated": self.estimated,
            "offload_store_bytes": self.offload_store_bytes,
            "offload_load_bytes": self.offload_load_bytes,
        }


# Mooncake's factory defaults.  They are the LAST link of the resolution
# chain (adaptor-parsed address -> explicit CLI flags -> these), never a
# hard requirement: deployments may move either port.
MOONCAKE_DEFAULT_RPC_PORT = 50051
MOONCAKE_DEFAULT_ADMIN_PORT = 9003


@dataclass(frozen=True)
class MooncakeTargets:
    """Where the mooncake cluster behind an engine lives.

    Both addresses always carry a port; which port is decided at run time by
    the engine adaptor (from the deployment's own exposed config), not by a
    fixed constant.  ``resolved()`` rewrites loopback hosts to the host the
    engine endpoint is reachable at, so a container-local
    ``127.0.0.1:50051`` becomes usable from outside.
    """

    master_rpc: str                        # host:port, data plane (wheel setup)
    master_metrics: str                    # host:port, admin/metrics HTTP
    protocol: str = "tcp"
    metadata_server: str = "P2PHANDSHAKE"
    segment_size: str = "1gb"              # bench client's own segment
    tenant_id: str = "default"
    ssd_paths: Sequence[str] = ()          # best-effort disk-offload paths
    backend_label: str = ""                # hicache | kv-offloading | ...
    extra: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def _split(addr: str) -> tuple:
        host, _, port = addr.rpartition(":")
        return (host or "127.0.0.1", port)

    @staticmethod
    def _join(host: str, port: str) -> str:
        return "%s:%s" % ("[%s]" % host if ":" in host else host, port)

    def resolved(self, endpoint_host: str) -> "MooncakeTargets":
        """Rewrite loopback hosts to ``endpoint_host``; keep every port."""
        def one(addr: str) -> str:
            host, port = self._split(addr)
            if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
                host = endpoint_host
            return self._join(host, port)

        return MooncakeTargets(
            master_rpc=one(self.master_rpc),
            master_metrics=one(self.master_metrics),
            protocol=self.protocol,
            metadata_server=self.metadata_server,
            segment_size=self.segment_size,
            tenant_id=self.tenant_id,
            ssd_paths=tuple(self.ssd_paths),
            backend_label=self.backend_label,
            extra=dict(self.extra),
        )

    def to_json(self) -> Dict[str, Any]:
        return {
            "master_rpc": self.master_rpc,
            "master_metrics": self.master_metrics,
            "protocol": self.protocol,
            "metadata_server": self.metadata_server,
            "segment_size": self.segment_size,
            "tenant_id": self.tenant_id,
            "ssd_paths": list(self.ssd_paths),
            "backend_label": self.backend_label,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class SqueezePlan:
    target_tokens: int
    chunk_tokens: int
    block_size: int
    reserve_tokens: int = 0
    reason: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "target_tokens": self.target_tokens,
            "chunk_tokens": self.chunk_tokens,
            "block_size": self.block_size,
            "reserve_tokens": self.reserve_tokens,
            "reason": self.reason,
        }


def negligible_cache_tokens(target: int) -> int:
    """Hits below this count are treated as a miss (shared special tokens)."""
    return max(16, int(0.02 * max(0, target)))


class Adaptor:
    """Engine adaptor interface; subclasses own every engine-specific detail."""

    name = ""

    # -- detection -------------------------------------------------------
    @staticmethod
    def matches(probe: Dict[str, Any]) -> bool:
        raise NotImplementedError

    def capabilities(self, probe: Dict[str, Any]) -> Capabilities:
        raise NotImplementedError

    # -- requests --------------------------------------------------------
    def request_extras(self, probe: Dict[str, Any]) -> Dict[str, Any]:
        """Extra request-body fields this engine needs for measurement."""
        return {}

    # -- telemetry -------------------------------------------------------
    def telemetry_metric_prefix(self) -> str:
        return ""

    def telemetry_metrics(self, text: str) -> Dict[str, Any]:
        """Extract the metric families this adaptor cares about."""
        return {}

    def telemetry_server_info(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract the server-info fields worth recording."""
        return {}

    def telemetry_load_url(self) -> Optional[str]:
        """Relative URL of an instantaneous load/state probe, if any."""
        return None

    def telemetry_load_fallback_url(self) -> Optional[str]:
        """Legacy load-probe url tried only when telemetry_load_url fails
        (engine predates the replacement endpoint)."""
        return None

    def telemetry_load(self, data: Any) -> Dict[str, Any]:
        """Normalize a load probe to {running, waiting}."""
        return {}

    # -- cache-layer placement ------------------------------------------
    def per_request_tiers(self) -> bool:
        """Whether classify() yields a real device/host/storage split."""
        return True

    def cache_layer_requirements(self) -> Dict[str, str]:
        """Why a layer may be unavailable, keyed by layer name."""
        return {}

    def squeeze_state(self, probe: Dict[str, Any],
                      telemetry: Telemetry) -> Optional[SqueezeState]:
        """Engine-reported capacity/usage used to plan a squeeze."""
        return None

    def write_policy(self, probe: Dict[str, Any]) -> Optional[str]:
        """Engine-level cache write policy, for engines that expose one."""
        return None

    def squeeze_plan(self, state: SqueezeState, warm_tokens: int,
                     chunk_tokens: int = 64000) -> Optional[SqueezePlan]:
        """New tokens to allocate so the warm tokens leave the device tier.

        The warm entries are the newest device contents; every device token
        older than them must be evicted first, so the squeeze amount is
        ``free + (evictable - warm) + block``.
        """
        return None

    def filler_hit_delta(self, before: Telemetry,
                         after: Telemetry) -> Optional[float]:
        """Cache-hit tokens between two snapshots, when the engine exposes it."""
        return None

    def offload_load_bytes(self, telemetry: Telemetry) -> Optional[float]:
        """CPU/host offload read counter, when the engine exposes it."""
        return None

    # -- analysis --------------------------------------------------------
    def classify(self, sample: Dict[str, Any], target: int) -> Attribution:
        raise NotImplementedError

    def preflight(self, probe: Dict[str, Any],
                  telemetry: Optional[Telemetry]) -> List[str]:
        """Determinism / readiness warnings; never raises."""
        return []

    # -- control ---------------------------------------------------------
    def control_routes(self) -> Dict[str, str]:
        """action -> path for actions this engine may support."""
        return {}

    def storage_clear_route(self) -> Optional[str]:
        """Route that clears an attached L3 storage backend, if any."""
        return None

    # -- cache tier sizes ---------------------------------------------------
    # What each tier can HOLD (in tokens) and what L3 actually is.  A capacity
    # sweep needs this to say how many prefixes fit; `*_tokens` are sizes, the
    # `*_used_tokens` are the instantaneous readings that show whether the tier
    # is the bottleneck right now.  An engine that publishes nothing gets None,
    # never a guess: "unknown" must stay distinguishable from "zero".
    def cache_tiers(self, probe: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "device_tokens": None, "device_used_tokens": None,
            "device_free_tokens": None,
            "host_tokens": None, "host_used_tokens": None,
            "storage_backend": None, "storage_attached": False,
            "storage_total_tokens": None, "storage_used_tokens": None,
            "storage_config": {},
            "write_policy": None, "page_size": None,
            "chunked_prefill_size": None,
        }

    #: config keys that may carry credentials, by backend
    SECRET_KEY_RE = "key|secret|token|password|passwd|credential|authorization"

    @classmethod
    def public_config(cls, conf: Dict[str, Any]) -> Dict[str, Any]:
        """Storage-backend settings safe to print (and to keep in a report).

        Backend extra config is a free-form document and some backends put
        object-store credentials in it, so echo the plumbing (addresses, ports,
        sizes, paths, policies) and drop anything that smells like a secret.
        """
        import re as _re
        secret = _re.compile(cls.SECRET_KEY_RE, _re.I)
        out: Dict[str, Any] = {}
        for key, value in (conf or {}).items():
            if secret.search(str(key)):
                out[str(key)] = "<redacted>"
            elif isinstance(value, (str, int, float, bool)) or value is None:
                out[str(key)] = value
        return dict(sorted(out.items()))

    # -- mooncake direct access -------------------------------------------
    def mooncake_targets(self, probe: Dict[str, Any]
                         ) -> Optional[MooncakeTargets]:
        """Where the mooncake cluster this engine mounts lives, if the
        engine exposes enough to resolve it.  Return None to say "this
        engine does not publish a resolvable mooncake address"; the caller
        may still accept an explicit --master."""
        return None
