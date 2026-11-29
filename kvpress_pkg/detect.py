"""Engine detection for OpenAI-compatible endpoints (SGLang / vLLM only).

Detection is strictly read-only: it GETs /v1/models, /server_info, /version and
/metrics, and never touches a control route.  SGLang accepts GET on
/flush_cache, so a naive capability probe would silently flush the cache and
destroy the cold baseline of the next experiment.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import httpx

from .adaptors import adaptor_for
from .adaptors.base import Adaptor, Capabilities

DETECT_SCHEMA = "kvpress.detection/1"
CACHE_TTL_S = 30 * 60
PROBE_TIMEOUT_S = 5.0
KNOWN_PREFIXES = ("sglang:", "vllm:", "trt_llm:", "tgi_", "llamacpp:")


class DetectionError(SystemExit):
    pass


@dataclass
class Detection:
    endpoint: str
    engine: str
    confidence: str
    evidence: List[str] = field(default_factory=list)
    version: Optional[str] = None
    models: List[str] = field(default_factory=list)
    owned_by: List[str] = field(default_factory=list)
    metric_prefixes: List[str] = field(default_factory=list)
    server_info: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    capabilities: Dict[str, Any] = field(default_factory=dict)
    probed_at: str = ""
    control_probed: bool = False
    request_api: str = "completions"   # tokspress transport for this engine
    metrics_base: Optional[str] = None  # base for /metrics & /server_info
    pd_disaggregated: bool = False

    def adaptor(self) -> Adaptor:
        return adaptor_for(self.engine)

    def to_json(self) -> Dict[str, Any]:
        return {
            "schema": DETECT_SCHEMA,
            "endpoint": self.endpoint,
            "engine": self.engine,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "version": self.version,
            "models": self.models,
            "owned_by": self.owned_by,
            "metric_prefixes": self.metric_prefixes,
            "server_info": self.server_info,
            "metrics": self.metrics,
            "capabilities": self.capabilities,
            "probed_at": self.probed_at,
            "control_probed": self.control_probed,
            "request_api": self.request_api,
            "metrics_base": self.metrics_base,
            "pd_disaggregated": self.pd_disaggregated,
        }


def normalize_endpoint(endpoint: str) -> str:
    endpoint = str(endpoint).strip().rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    if not endpoint.startswith(("http://", "https://")):
        endpoint = "http://" + endpoint
    return endpoint.rstrip("/")


def _cache_key(endpoint: str, api_key: str) -> str:
    host = urlparse(endpoint).netloc.replace(":", "-")
    digest = hashlib.sha256((endpoint + "\0" + api_key).encode()).hexdigest()
    return "%s-%s" % (host, digest[:8])


def cache_path(endpoint: str, api_key: str) -> Path:
    return Path("runs") / ("detect-%s.json" % _cache_key(endpoint, api_key))


def load_cached(endpoint: str, api_key: str,
                ttl_s: int = CACHE_TTL_S) -> Optional[Detection]:
    path = cache_path(endpoint, api_key)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        probed = float(data.get("probed_epoch", 0))
    except Exception:
        return None
    if time.time() - probed > ttl_s:
        return None
    detection = Detection(endpoint=data["endpoint"],
                          engine=data["engine"],
                          confidence=data["confidence"],
                          evidence=data.get("evidence", []),
                          version=data.get("version"),
                          models=data.get("models", []),
                          owned_by=data.get("owned_by", []),
                          metric_prefixes=data.get("metric_prefixes", []),
                          server_info=data.get("server_info", {}),
                          metrics=data.get("metrics", {}),
                          capabilities=data.get("capabilities", {}),
                          probed_at=data.get("probed_at", ""),
                          request_api=data.get("request_api", "completions"),
                          metrics_base=data.get("metrics_base"),
                          pd_disaggregated=bool(data.get("pd_disaggregated")))
    return detection


def store_cached(detection: Detection, api_key: str) -> None:
    path = cache_path(detection.endpoint, api_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = detection.to_json()
    data["probed_epoch"] = time.time()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _get_json(client: httpx.Client, url: str) -> Any:
    try:
        response = client.get(url)
    except Exception:
        return None
    if response.status_code != 200:
        return None
    try:
        return response.json()
    except Exception:
        return None


def _get_text(client: httpx.Client, url: str, limit: int = 2_000_000) -> str:
    try:
        response = client.get(url)
    except Exception:
        return ""
    if response.status_code != 200:
        return ""
    return response.text[:limit]


def probe_endpoint(endpoint: str, api_key: str = "", insecure: bool = False,
                   timeout: float = PROBE_TIMEOUT_S,
                   include_metrics: bool = True) -> Detection:
    """Run the read-only probe and derive capabilities."""
    base = normalize_endpoint(endpoint)
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=2)
    evidence: List[str] = []
    with httpx.Client(headers=headers, verify=not insecure,
                      timeout=timeout, limits=limits,
                      follow_redirects=False) as client:
        models: List[str] = []
        owned_by: List[str] = []
        models_doc = _get_json(client, base + "/v1/models")
        if isinstance(models_doc, dict):
            items = models_doc.get("data") or []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("id"):
                        models.append(str(item["id"]))
                        if item.get("owned_by"):
                            owned_by.append(str(item["owned_by"]))
            evidence.append("GET /v1/models -> 200, %d model(s)" % len(models))
        else:
            evidence.append("GET /v1/models -> no usable JSON")

        server_info: Dict[str, Any] = {}
        info_doc = _get_json(client, base + "/server_info")
        if isinstance(info_doc, dict):
            server_info = info_doc
            evidence.append("GET /server_info -> 200 (%d fields)"
                            % len(info_doc))
        else:
            evidence.append("GET /server_info -> unavailable")

        version_doc: Any = _get_json(client, base + "/version")
        version: Optional[str] = None
        if isinstance(version_doc, dict) and version_doc.get("version"):
            version = str(version_doc["version"])
            evidence.append("GET /version -> %s" % version)
        elif isinstance(version_doc, str) and version_doc:
            version = version_doc
        elif server_info.get("version"):
            version = str(server_info["version"])
            evidence.append("GET /version -> unavailable; server_info.version "
                            "= %s" % version)
        else:
            evidence.append("GET /version -> unavailable")

        request_api = "completions"
        metrics_base = None
        pd_disaggregated = False
        if isinstance(server_info, dict) and server_info.get("router_manager"):
            evidence.append("GET /server_info -> sgl-router (router_manager)")
            router = resolve_router(client, base, evidence)
            if router is not None:
                server_info = router["server_info"]
                request_api = "generate"
                metrics_base = router["worker_base"]
                pd_disaggregated = router["pd"]

        metric_prefixes: List[str] = []
        metrics: Dict[str, Any] = {}
        metrics_text = ""
        if include_metrics:
            metrics_text = _get_text(client, base + "/metrics")
            if not metrics_text and metrics_base:
                metrics_text = _get_text(client, metrics_base + "/metrics")
            if metrics_text:
                found = {prefix[:-1] for prefix in KNOWN_PREFIXES
                         if any(line.startswith(prefix)
                                for line in metrics_text.splitlines()[:2000])}
                metric_prefixes = sorted(found)
                evidence.append("GET /metrics -> 200, prefixes: %s"
                                % (", ".join(metric_prefixes) or "none"))
            else:
                evidence.append("GET /metrics -> unavailable")

    detection = Detection(endpoint=base, engine="", confidence="none",
                          evidence=evidence, version=version, models=models,
                          owned_by=owned_by,
                          metric_prefixes=metric_prefixes,
                          server_info=server_info, metrics=metrics,
                          probed_at=time.strftime("%Y-%m-%dT%H:%M:%STZ",
                                                  time.gmtime()),
                          request_api=request_api,
                          metrics_base=metrics_base,
                          pd_disaggregated=pd_disaggregated)
    probe_view = {
        "server_info": server_info,
        "version": version,
        "owned_by": owned_by,
        "metric_prefixes": {prefix: True for prefix in metric_prefixes},
        "metrics": metrics,
    }
    sglang = has_sglang(probe_view)
    vllm = has_vllm(probe_view)
    if sglang and vllm:
        raise DetectionError(
            "conflicting engine evidence at %s: both SGLang (/server_info) and "
            "vLLM (/metrics vllm: prefix) responded. This is usually a gateway "
            "in front of mixed backends; run kvpress against one engine "
            "directly instead of guessing.\nEvidence:\n  - %s"
            % (base, "\n  - ".join(evidence)))
    if sglang:
        detection.engine = "sglang"
        detection.confidence = "high" if server_info else "medium"
        if isinstance(server_info, dict) \
                and not server_info.get("enable_cache_report"):
            # Without --enable-cache-report the completions schema on this
            # build never returns per-request cache attribution (verified:
            # usage.prompt_tokens_details is absent even when the request
            # asks for it).  The /generate native transport reports
            # cached_tokens_details per request regardless of that flag,
            # so attribute through it instead.
            detection.request_api = "generate"
            evidence.append("enable_cache_report=false -> token ids via "
                            "/generate (per-request cache attribution)")
    elif vllm:
        detection.engine = "vllm"
        detection.confidence = ("high" if "vllm" in metric_prefixes
                                else "medium")
    else:
        raise DetectionError(
            "could not identify the inference engine at %s. This version only "
            "supports SGLang and vLLM; refusing to continue with a generic "
            "adaptor.\nEvidence:\n  - %s" % (base, "\n  - ".join(evidence)))

    adaptor = adaptor_for(detection.engine)
    if metrics_text:
        detection.metrics = adaptor.telemetry_metrics(metrics_text)
    detection.server_info = adaptor.telemetry_server_info(server_info)
    probe_view["metrics"] = detection.metrics
    probe_view["server_info"] = detection.server_info
    probe_view["request_api"] = detection.request_api
    caps: Capabilities = adaptor.capabilities(probe_view)
    detection.capabilities = caps.to_json()
    return detection


def resolve_router(client: httpx.Client, base: str,
                   evidence: List[str]) -> Optional[Dict[str, Any]]:
    """sgl-router (PD or multi-worker) behind base: pick the prefill worker.

    The router's /server_info is a stub (router_manager=true) and its
    /v1/completions rejects token-id prompts, but /generate accepts
    input_ids and reports cached_tokens_details.  Cache state lives on the
    PREFILL worker, so telemetry must be collected from there.  Worker URLs
    are loopback from the router's own point of view, so we only swap the
    host for the router's and keep the worker port.
    """
    from urllib.parse import urlsplit, urlsplit as _u

    workers_doc = _get_json(client, base + "/workers")
    workers = workers_doc.get("workers") if isinstance(workers_doc, dict) \
        else None
    if not isinstance(workers, list) or not workers:
        return None
    healthy = [w for w in workers
               if isinstance(w, dict) and w.get("is_healthy", True)]
    prefill = [w for w in healthy
               if str(w.get("worker_type", "")).lower() == "prefill"]
    chosen = (prefill or healthy or workers)[0]
    pd = bool(prefill)
    router_netloc = urlsplit(base).netloc
    wparts = urlsplit(str(chosen.get("url") or ""))
    if not wparts.scheme or not wparts.port:
        evidence.append("GET /workers -> worker without a usable URL")
        return None
    worker_base = "%s://%s:%d" % (wparts.scheme,
                                  router_netloc.rsplit(":", 1)[0], wparts.port)
    info = _get_json(client, worker_base + "/server_info")
    if not isinstance(info, dict) or "max_total_num_tokens" not in info:
        evidence.append("GET /workers -> prefill worker %s has no usable "
                        "/server_info" % worker_base)
        return None
    evidence.append("GET /workers -> %d worker(s)%s; telemetry from %s"
                    % (len(workers), " (PD prefill/decode)" if pd else "",
                       worker_base))
    return {"worker_base": worker_base, "server_info": info, "pd": pd,
            "workers": len(workers)}


def has_sglang(probe_view: Dict[str, Any]) -> bool:
    info = probe_view.get("server_info") or {}
    if isinstance(info, dict) and "max_total_num_tokens" in info:
        return True
    return bool(probe_view.get("metric_prefixes", {}).get("sglang"))


def has_vllm(probe_view: Dict[str, Any]) -> bool:
    if probe_view.get("metric_prefixes", {}).get("vllm"):
        return True
    owned = probe_view.get("owned_by") or []
    return bool(probe_view.get("version")) and "vllm" in owned


def detect(endpoint: str, api_key: str = "", insecure: bool = False,
           refresh: bool = False, timeout: float = PROBE_TIMEOUT_S,
           use_cache: bool = True) -> Detection:
    base = normalize_endpoint(endpoint)
    if use_cache and not refresh:
        cached = load_cached(base, api_key)
        if cached is not None:
            cached.evidence = list(cached.evidence) + [
                "(served from the detection cache; pass --refresh to re-probe)"]
            return cached
    detection = probe_endpoint(base, api_key=api_key, insecure=insecure,
                               timeout=timeout)
    if use_cache:
        store_cached(detection, api_key)
    return detection
