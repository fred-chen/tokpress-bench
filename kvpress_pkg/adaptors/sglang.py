"""SGLang adaptor: per-tier cache details, HiCache/Mooncake telemetry, flush."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .base import (MOONCAKE_DEFAULT_ADMIN_PORT, Adaptor, Attribution,
                   Capabilities, MooncakeTargets, SqueezePlan, SqueezeState,
                   Telemetry, negligible_cache_tokens)

# /server_info keys worth recording; the full document is several hundred
# fields and most of them are irrelevant to a cache benchmark.
SERVER_INFO_KEYS = (
    "version",
    "model_path",
    "served_model_name",
    "context_length",
    "max_total_num_tokens",
    "page_size",
    # e2e scenario simulation reads these for structural host/L3 skip
    # detection (aligned context below chunked_prefill never matches):
    "chunked_prefill_size",
    "max_prefill_tokens",
    "kv_cache_dtype",
    "enable_hierarchical_cache",
    "hicache_size",
    "hicache_ratio",
    "hicache_io_backend",
    "hicache_storage_backend",
    "hicache_storage_backend_extra_config",
    "hicache_write_policy",
    "enable_cache_report",
    "enable_deterministic_inference",
    "speculative_algorithm",
    "reasoning_parser",
    "random_seed",
    "tp_size",
    "pp_size",
    "attention_backend",
    "disable_radix_cache",
    "enable_metrics",
)

# sglang:prefill_effective_tokens_total{mode="device_hit"} etc.
_EFFECTIVE = re.compile(
    r'^sglang:prefill_effective_tokens_total\{([^}]*)\}\s+([0-9.eE+-]+)$')

# Metric families recorded around a run; counters are diffed by the reporter.
METRIC_FAMILIES = (
    "sglang:prefill_effective_tokens_total",
    "sglang:cache_hit",
    "sglang:num_requests_total",
    "sglang:gen_throughput",
    "sglang:prompt_tokens_total",
    "sglang:generation_tokens_total",
    # pool/host gauges used by kvpress cache-layer placement
    "sglang:kv_available_tokens",
    "sglang:kv_evictable_tokens",
    "sglang:kv_used_tokens",
    "sglang:hicache_host_used_tokens",
    "sglang:hicache_host_total_tokens",
    "sglang:num_running_reqs",
    "sglang:num_queue_reqs",
)

_SCALAR = re.compile(
    r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+'
    r'(?P<value>[0-9.eE+-]+)$')


class SGLangAdaptor(Adaptor):
    name = "sglang"

    @staticmethod
    def matches(probe: Dict[str, Any]) -> bool:
        info = probe.get("server_info") or {}
        if isinstance(info, dict):
            if ("max_total_num_tokens" in info
                    and ("model_path" in info or "version" in info)):
                return True
        return bool(probe.get("metric_prefixes", {}).get("sglang"))

    def capabilities(self, probe: Dict[str, Any]) -> Capabilities:
        info = probe.get("server_info") or {}
        report = bool(info.get("enable_cache_report"))
        # enable-cache-report feeds usage.prompt_tokens_details.cached_tokens
        # and sglext.cached_tokens_details.{device,host,storage}.  The
        # /generate transport asks for those details per request
        # (return_cached_tokens_details), so a router/PD prefill worker with
        # enable_cache_report=false still yields a full tier breakdown.
        if probe.get("request_api") == "generate":
            report = True
        # Some builds emit usage without prompt_tokens_details on a cache
        # miss (verified on sglang 0.5.20): a usage chunk with no details is
        # then a miss, not an attribution gap.
        self._reports_usage_details = report
        tier = "full" if report else "none"
        return Capabilities(
            tier_breakdown=tier,
            cached_total="usage-details" if report else "unknown",
            telemetry=("server_info", "metrics"),
            control=("drop_cache", "pause", "resume"),
            # A host pool is sized either absolutely (--hicache-size, reported
            # as hicache_size>0) or relatively (--hicache-ratio, where
            # hicache_size stays 0); accepting only the former hid the host
            # tier from runs that size L2 as a multiple of the device pool.
            cache_layers=tuple(
                ["device"]
                + (["host"] if info.get("enable_hierarchical_cache")
                   and ((info.get("hicache_size") or 0) > 0
                        or (info.get("hicache_ratio") or 0) > 0)
                   else [])
                + (["storage"] if info.get("hicache_storage_backend")
                   else [])),
            spec_decode_signal=True,
        )

    def cache_layer_requirements(self) -> Dict[str, str]:
        return {
            "host": "SGLang needs --enable-hierarchical-cache with a hicache "
                    "pool (--hicache-size or --hicache-ratio) for a host tier",
            "storage": "only SGLang HiCache with an attached storage backend "
                       "(e.g. Mooncake) has a storage tier",
        }

    def request_extras(self, probe: Dict[str, Any]) -> Dict[str, Any]:
        info = probe.get("server_info") or {}
        if info.get("enable_cache_report") or probe.get("request_api") == \
                "generate":
            return {"return_cached_tokens_details": True}
        return {}

    def telemetry_metric_prefix(self) -> str:
        return "sglang:"

    def telemetry_metrics(self, text: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for line in text.splitlines():
            line = line.strip()
            m = _EFFECTIVE.match(line)
            if m:
                labels = {}
                for part in m.group(1).split(","):
                    if "=" not in part:
                        continue
                    key, value = part.split("=", 1)
                    labels[key.strip()] = value.strip().strip('"')
                mode = labels.get("mode")
                if mode is None:
                    continue
                entry = out.setdefault(
                    "sglang:prefill_effective_tokens_total", {})
                entry[mode] = float(m.group(2))
                continue
            m = _SCALAR.match(line)
            if not m:
                continue
            name = m.group("name")
            if name not in METRIC_FAMILIES:
                continue
            value = float(m.group("value"))
            # One line per TP rank; max keeps the gauge stable across ranks.
            previous = out.get(name)
            out[name] = value if previous is None else max(previous, value)
        return out

    def squeeze_state(self, probe: Dict[str, Any],
                      telemetry: Telemetry) -> Optional[SqueezeState]:
        info = probe.get("server_info") or {}
        metrics = telemetry.metrics or {}

        def gauge(name: str) -> Optional[int]:
            value = metrics.get(name)
            if isinstance(value, (int, float)):
                return int(value)
            return None

        capacity = info.get("max_total_num_tokens")
        if not isinstance(capacity, (int, float)):
            capacity = gauge("sglang:max_total_num_tokens")
        capacity = int(capacity) if isinstance(capacity, (int, float)) else None
        if capacity is not None and gauge("sglang:kv_available_tokens") is None:
            # No metrics endpoint (e.g. workers started without
            # --enable-metrics): plan from capacity alone and assume the
            # deployment is idle and exclusive.
            load = telemetry.load or {}
            return SqueezeState(
                engine="sglang", capacity=capacity, free=capacity,
                evictable=0, running=load.get("running"),
                waiting=load.get("waiting"),
                block_size=int(info.get("page_size") or 1),
                estimated=True)
        host_total = gauge("sglang:hicache_host_total_tokens")
        if host_total is None and info.get("hicache_size"):
            # hicache_size is in GiB, not tokens; leave it to metrics.
            host_total = None
        return SqueezeState(
            engine="sglang",
            capacity=capacity,
            free=gauge("sglang:kv_available_tokens"),
            evictable=gauge("sglang:kv_evictable_tokens"),
            used=gauge("sglang:kv_used_tokens"),
            running=gauge("sglang:num_running_reqs"),
            waiting=gauge("sglang:num_queue_reqs"),
            host_total=host_total,
            host_used=gauge("sglang:hicache_host_used_tokens"),
            block_size=int(info.get("page_size") or 1),
        )

    def cache_tiers(self, probe: Dict[str, Any]) -> Dict[str, Any]:
        """Tier sizes and the L3 identity, from /server_info + /metrics.

        Only device and host publish a size: an HiCache storage backend
        reports no total (mooncake is bounded by its cluster's segment config
        plus SSD offload, not by anything the engine will say), so
        `storage_total_tokens` stays None and the caller reads the backend's
        own config instead.
        """
        out = super().cache_tiers(probe)
        info = probe.get("server_info") or {}
        metrics = probe.get("metrics") or {}

        def num(key: str) -> Optional[int]:
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                return int(value)
            return None

        device = info.get("max_total_num_tokens")
        if not isinstance(device, (int, float)):
            device = num("sglang:max_total_num_tokens")
        backend = str(info.get("hicache_storage_backend") or "").strip()
        out.update({
            "device_tokens": int(device) if isinstance(device, (int, float))
            else None,
            "device_used_tokens": num("sglang:kv_used_tokens"),
            "device_free_tokens": num("sglang:kv_available_tokens"),
            "host_tokens": num("sglang:hicache_host_total_tokens"),
            "host_used_tokens": num("sglang:hicache_host_used_tokens"),
            "hicache_ratio": info.get("hicache_ratio"),
            "hicache_size_gib": info.get("hicache_size"),
            "storage_backend": backend or None,
            "storage_attached": bool(backend),
            "storage_total_tokens": num(
                "sglang:hicache_storage_total_tokens"),
            "write_policy": (str(info.get("hicache_write_policy"))
                             if info.get("hicache_write_policy") else None),
            "page_size": info.get("page_size"),
            "chunked_prefill_size": info.get("chunked_prefill_size"),
            "hierarchical_cache": bool(info.get("enable_hierarchical_cache")),
        })
        raw = info.get("hicache_storage_backend_extra_config")
        conf: Dict[str, Any] = {}
        if isinstance(raw, dict):
            conf = raw
        elif isinstance(raw, str) and raw.strip() not in ("", "null"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    conf = parsed
            except ValueError:
                conf = {}
        out["storage_config"] = self.public_config(conf)
        return out

    def write_policy(self, probe: Dict[str, Any]) -> Optional[str]:
        info = probe.get("server_info") or {}
        value = info.get("hicache_write_policy")
        return str(value) if value else None

    def squeeze_plan(self, state: SqueezeState, warm_tokens: int,
                     chunk_tokens: int = 64000) -> Optional[SqueezePlan]:
        if state.free is None or state.evictable is None:
            return None
        page = max(1, int(state.block_size or 1))
        warm = max(0, int(warm_tokens))
        # `used` nominally counts device slots held by in-flight requests, but
        # SGLang recomputes kv_available/kv_evictable/kv_used on a scheduler
        # step: a sample taken while the server is idle can still report the
        # finished warm request as used=warm / evictable=0 even though those
        # tokens are cached and evictable (measured on 0.5.20: one 64-token
        # request turns the same sample into evictable=warm / used=64).  On an
        # idle server that residual is device content, so count it.
        idle_used = 0 if (state.running or 0) else int(state.used or 0)
        contents = int(state.evictable) + idle_used
        # Eviction is LRU, so the fillers have to cover the free slots, every
        # older device token *and the warm set itself* before the warm KV leaves
        # the device; one extra page absorbs page rounding.  Capped at capacity,
        # which is all the device can ever hand out.
        older = max(0, contents - warm)
        target = int(state.free) + older + warm + page
        if state.capacity is not None:
            target = min(target, int(state.capacity))
        chunk = int(chunk_tokens or 64000)
        chunk -= chunk % page
        chunk = max(page, chunk)
        return SqueezePlan(
            target_tokens=target, chunk_tokens=chunk, block_size=page,
            reserve_tokens=page,
            reason="fill %d free + %d older + %d warm device tokens + 1 page"
                   % (state.free, older, warm))

    def telemetry_server_info(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(data, dict):
            return {}
        return {key: data.get(key) for key in SERVER_INFO_KEYS
                if key in data}

    def telemetry_load_url(self) -> Optional[str]:
        # /v1/loads replaced /get_load (0.5.20 warns on the old path; it is
        # slated for removal).  telemetry_load parses both shapes; capture
        # falls back to the legacy url for engines without /v1/loads.
        return "/v1/loads"

    def telemetry_load_fallback_url(self) -> Optional[str]:
        return "/get_load"

    def telemetry_load(self, data: Any) -> Dict[str, Any]:
        """sglang load probe, both shapes:
        /v1/loads   {"loads": [{dp_rank, num_running_reqs, num_waiting_reqs,
                                ...}], ...}
        /get_load   [{dp_rank, num_reqs, num_waiting_reqs, ...}]
        """
        if isinstance(data, dict):
            entries = data.get("loads")
            entries = entries if isinstance(entries, list) else []
        elif isinstance(data, list):
            entries = data
        else:
            return {}
        running = waiting = None
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            reqs = entry.get("num_running_reqs")
            if reqs is None:
                reqs = entry.get("num_reqs")  # legacy /get_load field name
            waits = entry.get("num_waiting_reqs")
            if isinstance(reqs, (int, float)):
                running = (running or 0) + int(reqs)
            if isinstance(waits, (int, float)):
                waiting = (waiting or 0) + int(waits)
        out: Dict[str, Any] = {}
        if running is not None:
            out["running"] = running
        if waiting is not None:
            out["waiting"] = waiting
        return out

    def _details(self, sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Find cached_tokens_details anywhere in the archived raw blocks."""
        blocks = (sample.get("extras") or {}).get("blocks") or {}
        for block in ("sglext", "meta_info"):
            container = blocks.get(block)
            if isinstance(container, dict):
                details = container.get("cached_tokens_details")
                if isinstance(details, dict):
                    return details
        details = blocks.get("cached_tokens_details")
        return details if isinstance(details, dict) else None

    def classify(self, sample: Dict[str, Any], target: int) -> Attribution:
        details = self._details(sample)
        cached = sample.get("cached_tokens")
        if details is None:
            if isinstance(cached, int):
                pass  # fall through to the cached_tokens fallback below
            elif getattr(self, "_reports_usage_details", False) and \
                    isinstance((sample.get("extras") or {}).get("blocks", {})
                               .get("usage"), dict):
                # usage arrived without any cached-token field on a build
                # that reports them: nothing was cached.
                return Attribution(
                    tier="miss", cached_tokens=0, confidence="low",
                    evidence="usage received without cached-token fields; "
                             "treated as a miss")
            if isinstance(cached, int):
                return Attribution(
                    tier=("miss" if cached <= 0 else "unavailable"),
                    cached_tokens=cached,
                    confidence=("high" if cached <= 0 else "low"),
                    evidence="usage.prompt_tokens_details.cached_tokens"
                    if cached > 0 else "usage.prompt_tokens_details",
                )
            return Attribution(tier="unavailable", cached_tokens=None,
                               confidence="none",
                               evidence="no cache fields in raw extras")

        device = int(details.get("device") or 0)
        host = int(details.get("host") or 0)
        storage = int(details.get("storage") or 0)
        backend = details.get("storage_backend")
        total = device + host + storage
        # Some builds count a lower-tier page after its reload into device
        # (or omit the storage key entirely): trust cached_tokens over the
        # split instead of reporting the hit as a miss.
        if isinstance(cached, int) and cached > total:
            if total <= 0:
                return Attribution(
                    tier="unavailable", cached_tokens=cached,
                    confidence="low",
                    evidence="cached_tokens=%d but the tier split is all "
                             "zero (lower-tier hit counted without a tier)"
                             % cached)
            total = cached
        threshold = negligible_cache_tokens(target)
        ignored = total if 0 < total < threshold else 0
        tiers = [name for name, value in
                 (("storage", storage), ("host", host), ("device", device))
                 if value > 0]
        if total <= 0:
            tier = "miss"
        elif ignored:
            tier = "miss"
        elif len(tiers) > 1:
            tier = "mixed"
        elif tiers:
            tier = tiers[0]
        else:
            tier = "unavailable"
        return Attribution(
            tier=tier, cached_tokens=total, device=device, host=host,
            storage=storage,
            storage_backend=str(backend) if backend else None,
            confidence="high", ignored_tokens=ignored,
            evidence="sglext.cached_tokens_details")

    def preflight(self, probe: Dict[str, Any],
                  telemetry: Optional[Telemetry]) -> List[str]:
        info = probe.get("server_info") or {}
        warnings: List[str] = []
        if not info.get("enable_cache_report"):
            warnings.append(
                "SGLang was started without --enable-cache-report: per-request "
                "cache details are unavailable and every tier reads as miss.")
        if info.get("enable_deterministic_inference") is False:
            warnings.append(
                "SGLang runs with enable_deterministic_inference=false; "
                "cross-batch token-level determinism is not guaranteed.")
        if info.get("speculative_algorithm"):
            warnings.append(
                "SGLang speculative decoding is on (%s); decode output is not "
                "strictly deterministic across batching."
                % info.get("speculative_algorithm"))
        if info.get("reasoning_parser"):
            warnings.append(
                "SGLang reasoning_parser=%r is set; content chunks may be "
                "split into reasoning_content." % info.get("reasoning_parser"))
        if info.get("enable_hierarchical_cache") is False:
            warnings.append(
                "SGLang hierarchical cache is off: host/storage tiers will "
                "always report 0.")
        return warnings

    def control_routes(self) -> Dict[str, str]:
        # Canonical action -> this engine's route.  The action name is shared
        # with every other adaptor; only the path is engine-specific.
        return {
            "drop_cache": "/flush_cache",
            "pause": "/pause_generation",
            "resume": "/continue_generation",
        }

    def storage_clear_route(self) -> Optional[str]:
        # HiCache L3 bytes survive /flush_cache; this clears the backend.
        return "/hicache/storage-backend/clear"

    def mooncake_targets(self, probe: Dict[str, Any]
                         ) -> Optional[MooncakeTargets]:
        """Resolve the mooncake cluster from HiCache's exposed config.

        /server_info carries hicache_storage_backend plus the
        hicache_storage_backend_extra_config JSON (master_server_address,
        protocol, master_metrics_port, ssd_offload_path, ...).  The master
        ports come from that document -- never hardcoded here; only the
        admin-port fallback (mooncake's factory 9003) applies when the
        deployment does not state one.
        """
        info = probe.get("server_info") or {}
        if str(info.get("hicache_storage_backend") or "") != "mooncake":
            return None
        raw = info.get("hicache_storage_backend_extra_config")
        conf: Dict[str, Any] = {}
        if isinstance(raw, dict):
            conf = raw
        elif isinstance(raw, str) and raw.strip() and raw.strip() != "null":
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    conf = parsed
            except ValueError:
                pass
        rpc = str(conf.get("master_server_address") or "").strip()
        if not rpc:
            return None
        host, _, _port = rpc.rpartition(":")
        admin_port = conf.get("master_metrics_port") or MOONCAKE_DEFAULT_ADMIN_PORT
        ssd = ()
        if conf.get("enable_ssd_offload") and conf.get("ssd_offload_path"):
            ssd = (str(conf["ssd_offload_path"]),)
        return MooncakeTargets(
            master_rpc=rpc,
            master_metrics="%s:%s" % (host or "127.0.0.1", admin_port),
            protocol=str(conf.get("protocol") or "tcp"),
            metadata_server=str(conf.get("metadata_server")
                                or "P2PHANDSHAKE"),
            tenant_id=str(conf.get("tenant_id") or "default"),
            ssd_paths=ssd,
            backend_label="hicache",
            extra={key: value for key, value in conf.items()},
        )
