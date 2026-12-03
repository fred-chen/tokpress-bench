"""vLLM adaptor: aggregate cache hits, Prometheus telemetry, prefix reset.

vLLM does not expose a device/host/storage split: the OpenAI response can only
carry the standard ``usage.prompt_tokens_details.cached_tokens`` total, and
even that appears only when the server enables prompt-token details.  The
adaptor therefore reports tier="unavailable" with a low confidence instead of
inventing a tier.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import json

from .base import (MOONCAKE_DEFAULT_ADMIN_PORT, Adaptor, Attribution,
                   Capabilities, MooncakeTargets, SqueezePlan, SqueezeState,
                   Telemetry, negligible_cache_tokens)

_METRIC = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{[^}]*\})?"
                     r"\s+(?P<value>[0-9.eE+-]+)$")

# Metric families kept around a run.
METRIC_FAMILIES = (
    "vllm:kv_cache_usage_perc",
    "vllm:cache_config_info",
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:spec_decode_num_drafts_total",
    "vllm:engine_sleep_state",
    "vllm:kv_offload_cpu_cache_usage_perc",
    "vllm:kv_offload_store_bytes_total",
    "vllm:kv_offload_load_bytes_total",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
)

# Labels worth keeping from vllm:cache_config_info.
CONFIG_LABELS = (
    "block_size",
    "cache_dtype",
    "enable_prefix_caching",
    "kv_cache_size_tokens",
    "kv_cache_memory_bytes",
    "kv_offloading_backend",
    "kv_offloading_size",
    "num_gpu_blocks",
)


def _metric_total(metrics: Dict[str, Any], name: str) -> Optional[float]:
    entry = metrics.get(name)
    if isinstance(entry, (int, float)):
        return float(entry)
    if isinstance(entry, dict):
        values = [v for v in entry.values() if isinstance(v, (int, float))]
        return sum(values) if values else None
    return None


def _parse_labels(text: str) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    for part in text.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        labels[key.strip()] = value.strip().strip('"')
    return labels


class VLLMAdaptor(Adaptor):
    name = "vllm"

    @staticmethod
    def matches(probe: Dict[str, Any]) -> bool:
        version = probe.get("version")
        prefix = probe.get("metric_prefixes", {}).get("vllm")
        owned = probe.get("owned_by") or []
        if prefix:
            return True
        return bool(version) and "vllm" in owned

    def capabilities(self, probe: Dict[str, Any]) -> Capabilities:
        config = ((probe.get("metrics") or {})
                  .get("vllm:cache_config_info") or {})
        return Capabilities(
            tier_breakdown="none",
            cached_total="usage-details",  # only when the server enables it
            telemetry=("metrics", "version"),
            control=("drop_cache", "sleep", "wake"),
            cache_layers=tuple(
                ["device"]
                + (["host"] if (
                       config.get("kv_offloading_backend")
                       not in (None, "None", "none", "disabled"))
                   or config.get("kv_offloading_size")
                   not in (None, "None", "none", "0", "0.0")
                   else [])),
            spec_decode_signal=True,
        )

    def per_request_tiers(self) -> bool:
        return False

    def cache_layer_requirements(self) -> Dict[str, str]:
        return {
            "host": "vLLM needs KV offloading (kv_offloading_size) for a "
                    "host tier",
            "storage": "vLLM's native offload tops out at the CPU tier; "
                       "there is no storage layer",
        }

    def request_extras(self, probe: Dict[str, Any]) -> Dict[str, Any]:
        # vLLM ignores return_cached_tokens_details, so send nothing.
        return {}

    def telemetry_metric_prefix(self) -> str:
        return "vllm:"

    def telemetry_metrics(self, text: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for line in text.splitlines():
            m = _METRIC.match(line.strip())
            if not m:
                continue
            name = m.group("name")
            if name not in METRIC_FAMILIES:
                continue
            value = float(m.group("value"))
            labels = _parse_labels((m.group("labels") or "{}")[1:-1])
            if name == "vllm:cache_config_info":
                out[name] = {key: labels.get(key) for key in CONFIG_LABELS}
                continue
            entry = out.setdefault(name, {})
            key = labels.get("sleep_state") or labels.get("model_name") or ""
            entry[key] = value
        return out

    def squeeze_state(self, probe: Dict[str, Any],
                      telemetry: Telemetry) -> Optional[SqueezeState]:
        metrics = telemetry.metrics or {}
        config = metrics.get("vllm:cache_config_info") or {}

        def number(value: Any) -> Optional[float]:
            if isinstance(value, (int, float)):
                return float(value)
            try:
                return float(str(value))
            except (TypeError, ValueError):
                return None

        def gauge(name: str) -> Optional[float]:
            entry = metrics.get(name)
            if isinstance(entry, (int, float)):
                return float(entry)
            if isinstance(entry, dict):
                values = [v for v in entry.values()
                          if isinstance(v, (int, float))]
                return max(values) if values else None
            return None

        capacity = number(config.get("kv_cache_size_tokens"))
        usage = gauge("vllm:kv_cache_usage_perc")
        used = (int(round(usage * capacity))
                if capacity is not None and usage is not None else None)
        free = (int(capacity - used)
                if capacity is not None and used is not None else None)
        block = number(config.get("block_size")) or 1
        mem_bytes = number(config.get("kv_cache_memory_bytes"))
        bytes_per_token = (mem_bytes / capacity
                           if mem_bytes and capacity else None)
        offload_size_gib = number(config.get("kv_offloading_size"))
        offload_capacity = None
        if offload_size_gib and bytes_per_token:
            offload_capacity = int(offload_size_gib * 1024 ** 3
                                   / bytes_per_token)
        offload_perc = gauge("vllm:kv_offload_cpu_cache_usage_perc")
        offload_used = (int(round(offload_perc * offload_capacity))
                        if offload_capacity and offload_perc is not None
                        else None)
        running = gauge("vllm:num_requests_running")
        waiting = gauge("vllm:num_requests_waiting")
        return SqueezeState(
            engine="vllm",
            capacity=int(capacity) if capacity is not None else None,
            free=free,
            evictable=used,
            used=used,
            running=int(running) if running is not None else None,
            waiting=int(waiting) if waiting is not None else None,
            host_total=offload_capacity,
            host_used=offload_used,
            block_size=int(block),
            offload_store_bytes=gauge("vllm:kv_offload_store_bytes_total"),
            offload_load_bytes=gauge("vllm:kv_offload_load_bytes_total"),
        )

    def filler_hit_delta(self, before: Telemetry,
                         after: Telemetry) -> Optional[float]:
        a = _metric_total(before.metrics, "vllm:prefix_cache_hits_total")
        b = _metric_total(after.metrics, "vllm:prefix_cache_hits_total")
        if a is None or b is None:
            return None
        return max(0.0, b - a)

    def offload_load_bytes(self, telemetry: Telemetry) -> Optional[float]:
        return _metric_total(telemetry.metrics,
                             "vllm:kv_offload_load_bytes_total")

    def squeeze_plan(self, state: SqueezeState, warm_tokens: int,
                     chunk_tokens: int = 64000) -> Optional[SqueezePlan]:
        if state.capacity is None or state.free is None \
                or state.evictable is None:
            return None
        block = max(1, int(state.block_size or 1))
        # Warm blocks are the newest LRU entries; freeing every block older
        # than them after filling the pool guarantees they move to the CPU
        # offload tier.  One extra block starts evicting the warm set.
        older = max(0, int(state.evictable) - max(0, int(warm_tokens)))
        target = int(state.free) + older + block
        target = min(target, int(state.capacity))
        target -= target % block
        chunk = int(chunk_tokens or 64000)
        chunk -= chunk % block
        chunk = max(block, chunk)
        return SqueezePlan(
            target_tokens=max(0, target), chunk_tokens=chunk,
            block_size=block, reserve_tokens=block,
            reason="fill %d free + %d older device tokens + 1 block"
                   % (state.free, older))

    def telemetry_server_info(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {}

    def telemetry_load_url(self) -> Optional[str]:
        return None

    def classify(self, sample: Dict[str, Any], target: int) -> Attribution:
        cached = sample.get("cached_tokens")
        if cached is None:
            return Attribution(
                tier="unavailable", cached_tokens=None, confidence="none",
                evidence="usage.prompt_tokens_details is absent; this vLLM "
                         "server does not report per-request cache tokens")
        cached = int(cached)
        threshold = negligible_cache_tokens(target)
        if cached <= 0:
            return Attribution(tier="miss", cached_tokens=0,
                               confidence="low",
                               evidence="usage.prompt_tokens_details.cached_tokens=0")
        if cached < threshold:
            return Attribution(tier="miss", cached_tokens=cached,
                               confidence="low", ignored_tokens=cached,
                               evidence="usage.prompt_tokens_details.cached_tokens")
        return Attribution(tier="unavailable", cached_tokens=cached,
                           confidence="low",
                           evidence="usage.prompt_tokens_details.cached_tokens; "
                                    "vLLM does not expose a tier split")

    def preflight(self, probe: Dict[str, Any],
                  telemetry: Optional[Telemetry]) -> List[str]:
        warnings: List[str] = []
        config = (probe.get("metrics") or {}).get("vllm:cache_config_info")
        if config and config.get("enable_prefix_caching") not in (None, "True",
                                                                  "true"):
            warnings.append(
                "vLLM reports enable_prefix_caching=false: cache runs will "
                "always miss.")
        metrics = (probe.get("metrics") or {})
        drafts = metrics.get("vllm:spec_decode_num_drafts_total") or {}
        if any(value > 0 for value in drafts.values() if isinstance(value, float)):
            warnings.append(
                "vLLM speculative decoding is active "
                "(vllm:spec_decode_num_drafts_total > 0); decode output is "
                "not strictly deterministic across batching.")
        sleep = metrics.get("vllm:engine_sleep_state") or {}
        if sleep and not sleep.get("awake"):
            warnings.append(
                "vLLM engine sleep state is not awake: %r" % sleep)
        return warnings

    def control_routes(self) -> Dict[str, str]:
        # Same canonical action, different vLLM route/payload.
        return {
            "drop_cache": "/reset_prefix_cache",
            "sleep": "/sleep",
            "wake": "/wake_up",
        }

    def mooncake_targets(self, probe: Dict[str, Any]
                         ) -> Optional[MooncakeTargets]:
        """Best-effort: vLLM rarely publishes the mooncake master address.

        Two honest sources:
        * /server_info (newer vLLM) with kv_transfer_config naming the
          Mooncake connector and carrying its extra config;
        * the vllm:cache_config_info metric labels (tells us mooncake IS
          mounted, but without an address -> None, the caller will ask
          for --master).
        """
        info = probe.get("server_info") or {}
        transfer = info.get("kv_transfer_config") or {}
        if isinstance(transfer, str):
            try:
                transfer = json.loads(transfer)
            except ValueError:
                transfer = {}
        if isinstance(transfer, dict) and transfer:
            connector = str(transfer.get("kv_connector") or "")
            extra = transfer.get("kv_connector_extra_config") or {}
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except ValueError:
                    extra = {}
            blob = (connector + " " + str(extra.get("shared_storage_path", ""))
                    ).lower()
            if "mooncake" in blob and isinstance(extra, dict):
                rpc = str(extra.get("master_service_address")
                          or extra.get("master_server_address") or "").strip()
                if rpc:
                    host, _, _ = rpc.rpartition(":")
                    admin_port = (extra.get("master_metrics_port")
                                  or MOONCAKE_DEFAULT_ADMIN_PORT)
                    return MooncakeTargets(
                        master_rpc=rpc,
                        master_metrics="%s:%s" % (host or "127.0.0.1",
                                                  admin_port),
                        protocol=str(extra.get("protocol") or "tcp"),
                        backend_label="kv-transfer",
                        extra={"kv_connector": connector},
                    )
        return None
