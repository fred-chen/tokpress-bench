#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mock_openai_server.py -- a dependency-free (stdlib) mock of an SGLang/vLLM
OpenAI-compatible server used to exercise tokpress/kvpress without a GPU.

It simulates:
  * /v1/completions, /v1/chat/completions and SGLang's /generate
  * /v1/tokenize, /v1/models, /model_info, /server_info
  * /flush_cache, /reset_prefix_cache, /hicache/storage-backend/clear, /metrics

Two dialects are emulated: ``--engine sglang`` (default) reports
``sglext.cached_tokens_details`` and ``sglang:`` metrics; ``--engine vllm``
returns /version, owns the model as vllm, emits ``vllm:`` metrics and omits the
per-tier fields, like a stock vLLM server.
  * a three-tier prefix cache (device -> host -> storage) with capacities
  * configurable prefill / decode speeds and per-tier hit latency

Run it in one terminal:

  HF_HUB_OFFLINE=1 python mock_openai_server.py --port 30123 \\
      --tokenizer Qwen/Qwen3.5-27B

then point tokpress at http://127.0.0.1:30123.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

TOK = None  # tokenizer
CFG: Dict[str, Any] = {}
LOCK = threading.Lock()
METRICS: Dict[str, float] = {
    "sglang:prompt_tokens_total": 0.0,
    "sglang:prefill_effective_tokens_total{mode=\"input\"}": 0.0,
    "sglang:prefill_effective_tokens_total{mode=\"device_hit\"}": 0.0,
    "sglang:prefill_effective_tokens_total{mode=\"host_hit\"}": 0.0,
    "sglang:prefill_effective_tokens_total{mode=\"storage_hit\"}": 0.0,
    "sglang:generation_tokens_total": 0.0,
    "sglang:num_requests_total": 0.0,
    "sglang:cached_tokens_total{cache_source=\"device\"}": 0.0,
    "sglang:cached_tokens_total{cache_source=\"host\"}": 0.0,
    "sglang:cached_tokens_total{cache_source=\"storage\"}": 0.0,
    "vllm:kv_offload_store_bytes_total": 0.0,
    "vllm:kv_offload_load_bytes_total": 0.0,
}


# ---------------------------------------------------------------------------
# three tier LRU caches
# ---------------------------------------------------------------------------
class Tier:
    def __init__(self, name: str, capacity: int, hit_seconds: float) -> None:
        self.name = name
        self.capacity = capacity
        self.used = 0
        self.hit_seconds = hit_seconds
        self.items: "OrderedDict[Tuple[int, ...], int]" = OrderedDict()

    def longest_prefix(self, ids: Sequence[int]) -> int:
        best = 0
        for seq in self.items:
            n = 0
            limit = min(len(seq), len(ids))
            while n < limit and seq[n] == ids[n]:
                n += 1
            if n > best:
                best = n
                if best == len(ids):
                    break
        return best

    def insert(self, ids: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        if self.capacity <= 0:
            return [ids]
        if ids in self.items:
            self.items.move_to_end(ids)
            return []
        self.items[ids] = len(ids)
        self.used += len(ids)
        evicted = []
        while self.used > self.capacity and self.items:
            old, size = self.items.popitem(last=False)
            self.used -= size
            evicted.append(old)
        return evicted

    def clear(self) -> None:
        self.items.clear()
        self.used = 0


class Cache:
    def __init__(self, device_cap: int, host_cap: int, storage_cap: int,
                 device_ms: float, host_ms: float, storage_ms: float,
                 write_policy: str = "write_through") -> None:
        self.device = Tier("device", device_cap, device_ms / 1000.0)
        self.host = Tier("host", host_cap, host_ms / 1000.0)
        self.storage = Tier("storage", storage_cap, storage_ms / 1000.0)
        self.write_policy = write_policy
        self.lock = threading.Lock()

    def lookup(self, ids: Sequence[int]) -> Tuple[int, Optional[str]]:
        with self.lock:
            best_n = 0
            best_tier: Optional[str] = None
            # Prefer closer tiers only on exact ties; report the tier that
            # provides the longest prefix (that is what actually determines
            # how many tokens must be recomputed).
            for tier in (self.device, self.host, self.storage):
                n = tier.longest_prefix(ids)
                if n > best_n:
                    best_n = n
                    best_tier = tier.name
            if best_n and best_tier in ("host", "storage"):
                with LOCK:
                    METRICS["vllm:kv_offload_load_bytes_total"] += best_n
            return best_n, best_tier

    def insert_chain(self, ids: Tuple[int, ...]) -> None:
        with self.lock:
            if self.write_policy == "write_back":
                # write_back emulation: a finished prompt lives only in the
                # device tier.  The write-back to host happens at eviction,
                # and its ack chains the async L3 backup (sglang
                # _finish_write_through_ack -> write_backup_storage), so every
                # device eviction copies the entry to host AND storage.
                for ev in self.device.insert(ids):
                    for hv in self.host.insert(ev):
                        self.storage.insert(hv)
                    self.storage.insert(ev)
                return
            # write_through emulation: a finished prompt is backed up to
            # every lower tier immediately; each tier keeps its own LRU.
            # Device eviction therefore leaves the host (and storage) copies
            # in place.
            self.device.insert(ids)
            self.host.insert(ids)
            self.storage.insert(ids)

    def clear_prefix(self) -> None:
        with self.lock:
            self.device.clear()
            self.host.clear()

    def clear_l3(self) -> None:
        with self.lock:
            self.storage.clear()


# ---------------------------------------------------------------------------
# request handling helpers
# ---------------------------------------------------------------------------
def _template_ids(rendered: Any) -> List[int]:
    """apply_chat_template(tokenize=True) may return a list or a BatchEncoding."""
    if isinstance(rendered, dict):
        return list(rendered.get("input_ids") or [])
    input_ids = getattr(rendered, "input_ids", None)
    if input_ids is not None:
        return list(input_ids)
    try:
        return list(rendered["input_ids"])
    except Exception:
        return list(rendered)


def count_and_ids(body: Dict[str, Any], endpoint: str) -> Tuple[List[int], int]:
    """Return (ids, prompt_tokens) for an incoming request."""
    if endpoint == "completions":
        prompt = body.get("prompt")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            return list(prompt), len(prompt) + int(CFG.get("prompt_offset", 0))
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], list):
            prompt = prompt[0]
        if isinstance(prompt, str):
            ids = TOK.encode(prompt, add_special_tokens=False)
            return list(ids), len(ids)
        raise ValueError("unsupported prompt")
    if endpoint == "chat":
        messages = body.get("messages") or []
        rendered = TOK.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        ids = _template_ids(rendered)
        return ids, len(ids)
    if endpoint == "generate":
        ids = body.get("input_ids")
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        if isinstance(ids, list) and ids and isinstance(ids[0], int):
            return list(ids), len(ids)
        text = body.get("text") or ""
        ids = TOK.encode(text, add_special_tokens=False)
        return list(ids), len(ids)
    raise ValueError("bad endpoint")


def cache_details(ids: List[int]) -> Tuple[int, Dict[str, Any]]:
    n, tier = CACHE.lookup(ids)
    details: Dict[str, Any] = {"device": 0, "host": 0, "storage": 0}
    if tier and n > 0:
        details[tier] = n
        if tier == "storage":
            details["storage_backend"] = "MockMooncake"
    return n, details


def prefill_seconds(ids: List[int], cached: int, tier: Optional[str]) -> float:
    uncached = max(0, len(ids) - cached)
    base = 0.002
    compute = uncached / float(CFG["prefill_tok_s"])
    tier_lat = 0.0
    if cached > 0 and tier:
        tier_lat = getattr(CACHE, tier).hit_seconds
    return base + compute + tier_lat


def finalize(ids: List[int], details: Dict[str, int], cached: int) -> None:
    CACHE.insert_chain(tuple(ids))
    with LOCK:
        METRICS["vllm:kv_offload_store_bytes_total"] += len(ids)
        METRICS["sglang:prompt_tokens_total"] += len(ids)
        METRICS["sglang:num_requests_total"] += 1
        METRICS["sglang:prefill_effective_tokens_total{mode=\"input\"}"] += (
            max(0, len(ids) - cached))
        for tier in ("device", "host", "storage"):
            value = details.get(tier) or 0
            if value > 0:
                METRICS["sglang:prefill_effective_tokens_total{mode=\"%s_hit\"}"
                        % tier] += value
        for tier, value in details.items():
            if tier in ("device", "host", "storage") and isinstance(value, int) and value > 0:
                METRICS["sglang:cached_tokens_total{cache_source=\"%s\"}" % tier] += value


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        if CFG.get("verbose"):
            super().log_message(fmt, *args)

    # -- primitive response helpers --------------------------------------
    def send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def send_text(self, text: str, status: int = 200) -> None:
        raw = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def write_chunk(self, data: bytes) -> None:
        self.wfile.write(("%x\r\n" % len(data)).encode("ascii"))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def end_chunks(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    @staticmethod
    def sse(obj: Any) -> bytes:
        return ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")

    def read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    # -- routing ---------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/v1/models":
            self.send_json({"object": "list", "data": [{
                "id": CFG["model"],
                "object": "model",
                "owned_by": CFG["engine"],
                "max_model_len": CFG["max_model_len"],
            }]})
        elif path in ("/model_info", "/get_model_info"):
            self.send_json({
                "model_path": CFG["tokenizer"],
                "served_model_name": CFG["model"],
                "tokenizer_path": CFG["tokenizer"],
                "max_model_len": CFG["max_model_len"],
            })
        elif path == "/version" and CFG["engine"] == "vllm":
            self.send_json({"version": "mock-vllm-0.1"})
        elif path in ("/server_info", "/get_server_info"):
            if CFG["engine"] == "vllm":
                self.send_json({"error": {"message": "not found: %s" % path}},
                               404)
                return
            self.send_json({
                "version": "mock-1.0",
                "max_req_input_len": CFG["max_model_len"] - 8,
                "context_length": CFG["max_model_len"],
                "max_total_tokens": CFG["max_model_len"] * 8,
                "max_total_num_tokens": CACHE.device.capacity,
                "page_size": 16,
                "tp_size": 1,
                "enable_hierarchical_cache": True,
                "hicache_size": 1,
                "hicache_ratio": 1.0,
                "hicache_write_policy": CACHE.write_policy,
                "hicache_storage_backend": (
                    None if CFG.get("no_storage_backend")
                    else "MockMooncake"),
                # what a real backend publishes as its own config; the
                # access_key is here so the redaction test has something to
                # catch
                "hicache_storage_backend_extra_config": (
                    None if CFG.get("no_storage_backend") else json.dumps({
                        "global_segment_size": "16gb",
                        "enable_ssd_offload": True,
                        "ssd_offload_path": "/tmp/mock-ssd",
                        "protocol": "tcp",
                        "master_server_address": "127.0.0.1:50051",
                        "access_key": "AKIA-MUST-NOT-LEAK"})),
                "enable_metrics": not CFG.get("no_metrics", False),
                "enable_cache_report": not CFG.get("no_cache_report", False),
            })
        elif path == "/hicache/storage-backend":
            self.send_json({"storage_backend": "MockMooncake", "attached": True})
        elif path == "/v1/loads":
            if CFG["engine"] == "vllm" or CFG.get("no_loads"):
                self.send_json({"error": {"message": "not found"}}, 404)
                return
            entry = {"dp_rank": 0, "num_running_reqs": 0,
                     "num_waiting_reqs": 0, "num_used_tokens": 0,
                     "num_total_tokens": 0, "max_total_num_tokens": 0,
                     "token_usage": 0.0}
            if CFG.get("loads_running"):
                entry["num_running_reqs"] = int(CFG["loads_running"])
            self.send_json({"timestamp": time.time(),
                            "version": "0.5.20", "accelerator": "mock",
                            "num_accelerators": 1, "loads": [entry]})
        elif path == "/get_load":
            if CFG["engine"] == "vllm":
                self.send_json({"error": {"message": "not found"}}, 404)
                return
            self.send_json([{"dp_rank": 0, "num_reqs": 0,
                             "num_waiting_reqs": 0, "num_tokens": 0,
                             "num_pending_tokens": 0, "ts_tic": 0.0}])
        elif path == "/metrics":
            if CFG.get("no_metrics"):
                self.send_json({"error": {"message": "not found"}}, 404)
                return
            lines = ["# HELP mock metrics", "# TYPE mock gauge"]
            with LOCK:
                if CFG["engine"] == "vllm":
                    block = 16
                    capacity = max(1, CACHE.device.capacity)
                    lines.append(
                        'vllm:cache_config_info{block_size="16",'
                        'cache_dtype="bfloat16",enable_prefix_caching="True",'
                        'kv_cache_size_tokens="%d",'
                        'kv_cache_memory_bytes="%d",'
                        'kv_offloading_backend="native",'
                        'kv_offloading_size="1.0"} 1.0'
                        % (capacity, capacity * 1024))
                    lines.append('vllm:kv_cache_usage_perc %.6f'
                                 % (CACHE.device.used / capacity))
                    lines.append('vllm:num_requests_running 0.0')
                    lines.append('vllm:num_requests_waiting 0.0')
                    lines.append('vllm:kv_offload_cpu_cache_usage_perc %.6f'
                                 % (CACHE.host.used
                                    / max(1, CACHE.host.capacity)))
                    lines.append('vllm:kv_offload_store_bytes_total %.1f'
                                 % METRICS["vllm:kv_offload_store_bytes_total"])
                    lines.append('vllm:kv_offload_load_bytes_total %.1f'
                                 % METRICS["vllm:kv_offload_load_bytes_total"])
                    hits = sum(METRICS["sglang:cached_tokens_total{cache_source=\"%s\"}" % tier]
                               for tier in ("device", "host", "storage"))
                    lines.append('vllm:prefix_cache_hits_total %.1f' % hits)
                    lines.append('vllm:prefix_cache_queries_total '
                                 '%.1f' % METRICS["sglang:prompt_tokens_total"])
                    lines.append('vllm:engine_sleep_state{sleep_state="awake"} 1.0')
                    lines.append('vllm:spec_decode_num_drafts_total 0.0')
                else:
                    lines.append('sglang:max_total_num_tokens %d'
                                 % CACHE.device.capacity)
                    lines.append('sglang:kv_available_tokens %d'
                                 % max(0, CACHE.device.capacity
                                       - CACHE.device.used))
                    lines.append('sglang:kv_evictable_tokens %d'
                                 % CACHE.device.used)
                    lines.append('sglang:kv_used_tokens 0')
                    lines.append('sglang:num_running_reqs 0.0')
                    lines.append('sglang:num_queue_reqs 0.0')
                    lines.append('sglang:hicache_host_total_tokens %d'
                                 % CACHE.host.capacity)
                    lines.append('sglang:hicache_host_used_tokens %d'
                                 % CACHE.host.used)
                    for key, value in METRICS.items():
                        if key.startswith("vllm:"):
                            continue
                        if "{" in key:
                            name, label_body = key.split("{", 1)
                            labels = "{" + label_body
                        else:
                            name, labels = key, ""
                        lines.append("%s%s %s" % (name, labels, repr(value)))
            self.send_text("\n".join(lines) + "\n")
        elif path in ("/health", "/ready"):
            self.send_json({"status": "ok"})
        else:
            self.send_json({"error": {"message": "not found: %s" % path}}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        body = self.read_body()
        try:
            if path in ("/v1/completions", "/v1/chat/completions"):
                endpoint = "chat" if path.endswith("chat/completions") else "completions"
                self.handle_openai(body, endpoint)
            elif path in ("/generate",):
                self.handle_openai(body, "generate")
            elif path in ("/v1/tokenize", "/tokenize"):
                if CFG.get("no_tokenize"):
                    self.send_json({"error": {"message": "tokenize endpoint disabled"}}, 404)
                    return
                self.handle_tokenize(body)
            elif path == "/flush_cache":
                CACHE.clear_prefix()
                self.send_text("Cache flushed.\n")
            elif path in ("/reset_prefix_cache",):
                q = parse_qs(urlparse(self.path).query)
                if q.get("reset_external", ["false"])[0].lower() == "true":
                    CACHE.clear_l3()
                else:
                    CACHE.clear_prefix()
                self.send_text("Prefix cache reset.\n")
            elif path == "/hicache/storage-backend/clear":
                if CFG.get("no_storage_backend"):
                    # what a plain sglang does: nothing is attached, so the
                    # request is refused (HTTP 400) rather than being a no-op
                    self.send_text(
                        "Hierarchical cache or LMCache is not enabled.\n", 400)
                else:
                    CACHE.clear_l3()
                    self.send_text(
                        "Hierarchical cache storage backend cleared.\n")
            else:
                self.send_json({"error": {"message": "not found: %s" % path}}, 404)
        except Exception as exc:  # keep the mock alive
            self.send_json({"error": {"message": "%s: %s" % (type(exc).__name__, exc)}}, 500)

    # -- endpoints --------------------------------------------------------
    def handle_tokenize(self, body: Dict[str, Any]) -> None:
        if body.get("messages") is not None:
            rendered = TOK.apply_chat_template(body["messages"], tokenize=True,
                                               add_generation_prompt=True)
            ids = _template_ids(rendered)
        else:
            ids = TOK.encode(str(body.get("prompt") or ""), add_special_tokens=False)
        self.send_json({"count": len(ids), "tokens": list(ids),
                        "max_model_len": CFG["max_model_len"]})

    def handle_openai(self, body: Dict[str, Any], endpoint: str) -> None:
        ids, prompt_tokens = count_and_ids(body, endpoint)
        if prompt_tokens > CFG["max_model_len"]:
            self.send_json({"error": {"message": "prompt too long: %d" % prompt_tokens}}, 400)
            return
        if CFG.get("no_token_ids") and endpoint == "completions" and isinstance(body.get("prompt"), list):
            self.send_json({"error": {"message": "prompt must be a string, got list"}}, 400)
            return
        cached, details = cache_details(ids)
        sent_details = ({} if CFG.get("no_cache_details")
                        or CFG["engine"] == "vllm" else details)
        tier = next((k for k, v in details.items()
                     if k in ("device", "host", "storage") and isinstance(v, int) and v > 0), None)
        cache_source = tier
        prefill_s = prefill_seconds(ids, cached, cache_source)

        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1)
        if endpoint == "generate":
            sp = body.get("sampling_params") or {}
            max_tokens = int(sp.get("max_new_tokens") or sp.get("max_tokens") or 1)
        max_tokens = max(1, max_tokens)
        stream = bool(body.get("stream"))
        stream_opts = body.get("stream_options") or {}
        if CFG.get("reject_extras") and CFG["engine"] == "sglang" and (
            "return_cached_tokens_details" in body
            or "continuous_usage_stats" in stream_opts
        ):
            self.send_json({"error": {"message": "unrecognized request field(s)"}}, 400)
            return
        include_usage = bool(stream_opts.get("include_usage"))
        # sglang dialect: return_token_ids streams the generated ids per
        # chunk -- DELTA lists, or CUMULATIVE ones when the server runs with
        # incremental_streaming_output.  tokpress must fold both.
        want_ids = (bool(body.get("return_token_ids"))
                    and CFG["engine"] == "sglang")
        ids_cumulative = bool(CFG.get("ids_cumulative"))
        continuous = bool(stream_opts.get("continuous_usage_stats"))
        want_details = bool(body.get("return_cached_tokens_details"))
        if CFG.get("no_usage") and stream:
            include_usage = False
            continuous = False

        rid = "mock-%d" % int(time.time() * 1e6)
        created = int(time.time())

        # emulate prefill, then the first decode token
        time.sleep(prefill_s)

        if not stream:
            time.sleep((max_tokens - 1) / float(CFG["decode_tok_s"]))
            finish_reason = "length"
            if endpoint == "chat":
                payload = {
                    "id": rid, "object": "chat.completion", "created": created,
                    "model": CFG["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                       "content": "token " * max_tokens},
                                 "finish_reason": finish_reason}],
                    "usage": self.usage(prompt_tokens, max_tokens, cached, details, want_details),
                    "sglext": {"cached_tokens_details": sent_details},
                }
            elif endpoint == "generate":
                payload = {
                    "text": "token " * max_tokens,
                    "meta_info": {
                        "id": rid, "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_tokens, "cached_tokens": cached,
                        "finish_reason": {"type": finish_reason},
                        "cached_tokens_details": sent_details,
                    },
                }
            else:
                payload = {
                    "id": rid, "object": "text_completion", "created": created,
                    "model": CFG["model"],
                    "choices": [{"index": 0, "text": "token " * max_tokens,
                                 "finish_reason": finish_reason}],
                    "usage": self.usage(prompt_tokens, max_tokens, cached, details, want_details),
                    "sglext": {"cached_tokens_details": sent_details},
                }
            self.send_json(payload)
            finalize(ids, details, cached)
            return

        # streaming
        self.start_sse()
        if endpoint == "chat":
            self.write_chunk(self.sse({
                "id": rid, "object": "chat.completion.chunk", "created": created,
                "model": CFG["model"],
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                             "finish_reason": None}],
            }))
            time.sleep(0.001)
        sent = 0
        for i in range(max_tokens):
            if i > 0:
                time.sleep(1.0 / float(CFG["decode_tok_s"]))
            sent += 1
            text = "tok%d " % i
            if endpoint == "chat":
                chunk = {
                    "id": rid, "object": "chat.completion.chunk", "created": created,
                    "model": CFG["model"],
                    "choices": [{"index": 0, "delta": {"content": text},
                                 "finish_reason": None}],
                }
            elif endpoint == "generate":
                chunk = {
                    "text": text,
                    "meta_info": {"prompt_tokens": prompt_tokens,
                                  "completion_tokens": sent},
                }
            else:
                choice = {"index": 0, "text": text, "finish_reason": None}
                if want_ids:
                    choice["token_ids"] = ([900000 + j for j in range(sent)]
                                           if ids_cumulative else [900000 + i])
                chunk = {
                    "id": rid, "object": "text_completion", "created": created,
                    "model": CFG["model"],
                    "choices": [choice],
                }
            if continuous:
                chunk["usage"] = self.usage(prompt_tokens, sent, cached, details, want_details)
            self.write_chunk(self.sse(chunk))

        if include_usage or continuous:
            final = {
                "id": rid, "object": "chat.completion.chunk" if endpoint == "chat" else "text_completion",
                "created": created, "model": CFG["model"], "choices": [],
                "usage": self.usage(prompt_tokens, max_tokens, cached, details, want_details),
            }
            if endpoint == "generate":
                final["meta_info"] = {
                    "prompt_tokens": prompt_tokens, "completion_tokens": max_tokens,
                    "cached_tokens": cached, "cached_tokens_details": sent_details,
                }
            else:
                final["sglext"] = {"cached_tokens_details": sent_details} if want_details else {}
            self.write_chunk(self.sse(final))
        else:
            # final chunk with finish reason and no usage
            if endpoint == "chat":
                final = {"id": rid, "object": "chat.completion.chunk", "created": created,
                         "model": CFG["model"],
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            elif endpoint == "generate":
                final = {"text": "", "meta_info": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": max_tokens,
                    "cached_tokens": cached,
                    "cached_tokens_details": sent_details,
                    "finish_reason": {"type": "length"}}}
            else:
                final = {"id": rid, "object": "text_completion", "created": created,
                         "model": CFG["model"],
                         "choices": [{"index": 0, "text": "", "finish_reason": "length"}]}
            self.write_chunk(self.sse(final))
        self.write_chunk(b"data: [DONE]\n\n")
        self.end_chunks()
        finalize(ids, details, cached)

    @staticmethod
    def usage(prompt_tokens: int, completion_tokens: int, cached: int,
              details: Dict[str, int], want_details: bool) -> Dict[str, Any]:
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if CFG["engine"] == "sglang" or CFG.get("vllm_prompt_details"):
            if not (CFG.get("usage_details_on_hit_only") and cached == 0):
                usage["prompt_tokens_details"] = {"cached_tokens": cached}
        return usage


def main() -> None:
    global TOK, CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30123)
    ap.add_argument("--engine", choices=("sglang", "vllm"), default="sglang",
                    help="emulated engine dialect")
    ap.add_argument("--vllm-prompt-details", action="store_true",
                    help="vLLM mode: also return prompt_tokens_details")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--model", default="mock-model")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--prefill-tok-s", type=float, default=12000.0)
    ap.add_argument("--decode-tok-s", type=float, default=200.0)
    ap.add_argument("--device-ms", type=float, default=1.0)
    ap.add_argument("--host-ms", type=float, default=8.0)
    ap.add_argument("--storage-ms", type=float, default=25.0)
    ap.add_argument("--device-capacity", type=int, default=200000)
    ap.add_argument("--host-capacity", type=int, default=1000000)
    ap.add_argument("--storage-capacity", type=int, default=5000000)
    ap.add_argument("--write-policy", choices=("write_through", "write_back"),
                    default="write_through",
                    help="emulated HiCache device->host write policy")
    ap.add_argument("--skip-tokenizer", action="store_true",
                    help="do not load a tokenizer (token-id prompts only)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--usage-details-on-hit-only", action="store_true",
                    help="omit usage.prompt_tokens_details when nothing was "
                         "cached (emulates sglang 0.5.20)")
    ap.add_argument("--no-cache-report", action="store_true",
                    help="report enable_cache_report=false in /server_info")
    ap.add_argument("--no-storage-backend", action="store_true",
                    help="start WITHOUT an L3 storage backend: /server_info "
                         "reports no hicache_storage_backend and the clear "
                         "route answers 400 (what a plain engine does)")
    ap.add_argument("--no-metrics", action="store_true",
                    help="return 404 for /metrics (server started without "
                         "--enable-metrics)")
    ap.add_argument("--no-tokenize", action="store_true", help="return 404 for /v1/tokenize")
    ap.add_argument("--reject-extras", action="store_true",
                    help="400 on return_cached_tokens_details/continuous_usage_stats")
    ap.add_argument("--no-usage", action="store_true",
                    help="omit streaming usage (non-stream requests keep usage)")
    ap.add_argument("--no-token-ids", action="store_true",
                    help="400 when a completion prompt is a list of token ids")
    ap.add_argument("--ids-cumulative", action="store_true",
                    help="stream token_ids as cumulative lists (sglang "
                         "incremental_streaming_output)")
    ap.add_argument("--prompt-offset", type=int, default=0,
                    help="report len(ids)+N prompt tokens (simulates a server-added BOS)")
    ap.add_argument("--no-cache-details", action="store_true",
                    help="omit per-tier cached_tokens_details (usage.cached_tokens remains)")
    ap.add_argument("--no-loads", action="store_true",
                    help="404 /v1/loads (engine predates the load endpoint)")
    ap.add_argument("--loads-running", type=int, default=0,
                    help="num_running_reqs reported by /v1/loads")
    args = ap.parse_args()

    if not args.skip_tokenizer:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(args.tokenizer)
    CFG.update({
        "engine": args.engine,
        "vllm_prompt_details": args.vllm_prompt_details,
        "model": args.model, "tokenizer": args.tokenizer,
        "max_model_len": args.max_model_len,
        "prefill_tok_s": args.prefill_tok_s, "decode_tok_s": args.decode_tok_s,
        "verbose": args.verbose,
        "no_tokenize": args.no_tokenize,
        "reject_extras": args.reject_extras,
        "no_usage": args.no_usage,
        "no_metrics": args.no_metrics,
        "no_storage_backend": args.no_storage_backend,
        "no_cache_report": args.no_cache_report,
        "usage_details_on_hit_only": args.usage_details_on_hit_only,
        "no_loads": args.no_loads, "loads_running": args.loads_running,
        "no_token_ids": args.no_token_ids,
        "ids_cumulative": args.ids_cumulative,
        "no_cache_details": args.no_cache_details,
        "prompt_offset": args.prompt_offset,
    })
    CACHE = Cache(args.device_capacity, args.host_capacity, args.storage_capacity,
                  args.device_ms, args.host_ms, args.storage_ms,
                  write_policy=args.write_policy)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print("mock server: http://%s:%d  engine=%s model=%s tokenizer=%s"
          % (args.host, args.port, args.engine, args.model, args.tokenizer),
          flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
