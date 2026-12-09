"""`kvpress run --cache-layer host|storage`: place the just-sent KV in a lower tier.

Neither engine exposes a "move these entries down a tier" command, so
kvpress
implements the placement itself:

* ``host``    - the warm rows are the *newest* device-tier contents.
                Squeezing ``free + older + warm + 1 block`` of fresh tokens
                (from dataset rows the run did not touch) evicts every older
                device token and then the warm set itself, so the warm KV
                lands in the host tier.  The fillers are ordinary tokpress
                requests, counted by what the server confirms it allocated.
* ``storage`` – placement follows the engine's write policy
                (``hicache_write_policy`` from ``/server_info``).  Under
                ``write_through``/``write_through_selective`` the backup is
                already in flight when the warm rows finish, so ``drop_cache``
                alone (device+host invalidated, L3 untouched) places them.
                Under ``write_back`` nothing leaves the device tier until an
                eviction happens -- and the write-back ack chains the L3
                backup then -- so kvpress squeezes like ``host`` first, waits
                for the backups, and only then drops device+host.
                The host tier is TRANSIT for storage placement: L2 need not
                be able to hold the whole warm set (overflowing pages are
                written back to L3 before the host frees them), so the L2
                residency gate exists ONLY for ``--cache-layer host``.

``device`` (the default) leaves the run untouched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .contract import load_result
from .report import _table
from .telemetry import capture

DEFAULT_FILLER_CHUNK = 64000
MAX_CONSECUTIVE_SKIPS = 32


def _log(message: str, verbose: bool = False) -> None:
    if verbose:
        print("[kvpress] %s" % message, file=sys.stderr, flush=True)


def _send(experiment: Dict[str, Any], label: str, rows_offset: int,
          num_requests: int, prompt_tokens: int, verbose: bool = False,
          extras: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Path]:
    run_cfg = experiment["run"]
    target_cfg = experiment["target"]
    argv = [str(_TOKPRESS()), "send",
            "--dataset", str(run_cfg["dataset"]),
            "--endpoint", str(target_cfg["endpoint"]),
            "--prompt-tokens", str(prompt_tokens),
            "--num-requests", str(num_requests),
            "--dataset-offset", str(rows_offset),
            "--capture-raw", "first", "--label", label,
            "--no-verify-dataset"]
    # only override tokpress's timeout when the experiment asks for one: a
    # hard-coded 600 s here silently cut the slowest cells (2026-12-09: a
    # request that had produced nothing for 600 s was declared hung while a
    # slower-but-healthy neighbour was still decoding).
    if target_cfg.get("timeout") is not None:
        argv += ["--timeout", str(float(target_cfg["timeout"]))]
    if str(run_cfg.get("request_api") or "") == "generate":
        argv += ["--api", "generate"]
    if str(target_cfg.get("model") or "") and not (
            str(run_cfg.get("request_api") or "") == "generate"):
        argv += ["--model", str(target_cfg["model"])]
    if str(target_cfg.get("api_key") or ""):
        argv += ["--api-key", str(target_cfg["api_key"])]
    if target_cfg.get("insecure"):
        argv += ["--insecure"]
    if extras:
        argv += ["--request-extra", json.dumps(extras, sort_keys=True)]
    before = _result_files(label)
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise SystemExit("tokpress (%s) failed with exit code %d\n%s\n%s"
                         % (label, proc.returncode, proc.stdout, proc.stderr))
    new = sorted(_result_files(label) - before)
    if not new:
        raise SystemExit("tokpress (%s) produced no result file\n%s"
                         % (label, proc.stderr))
    return load_result(new[-1]), Path(new[-1])


def _TOKPRESS():
    from .run import TOKPRESS
    return TOKPRESS


def _result_files(label: str) -> set:
    return set(Path("runs").glob("tokpress-%s-*.json" % label))


def _model_context(endpoint: str, api_key: str, insecure: bool,
                   detection: Any) -> int:
    """Max prompt tokens a request may carry; conservative default 8192."""
    info = detection.server_info or {}
    for key in ("context_length", "max_total_num_tokens"):
        value = info.get(key)
        if isinstance(value, (int, float)) and value > 8:
            return int(value) - 8
    import httpx
    try:
        headers = {"Authorization": "Bearer " + api_key} if api_key else {}
        with httpx.Client(headers=headers, verify=not insecure, timeout=5.0,
                          follow_redirects=False) as client:
            doc = client.get(endpoint + "/v1/models").json()
        for item in doc.get("data") or []:
            value = item.get("max_model_len")
            if isinstance(value, (int, float)) and value > 8:
                return int(value) - 8
    except Exception:
        pass
    return 8192


def _filler_rows(row_count: int, offset: int, num_requests: int,
                 start: int) -> List[int]:
    """Candidate filler rows, most-recently-unused first.

    Walks DOWNWARD from the row just before the warm window (wrapping),
    because tooling and prior experiments always consume rows upward from
    0: the high rows are the freshest. Ascending walks re-send rows whose
    KV still lives in the L3 backend (drop_cache does not clear L3), and
    with prefetch_policy=wait_complete every such hit is loaded back into
    the HOST pool at full prompt size -- turning cheap device churn into
    expensive L2 churn and evicting the warm copy from L2.
    `start` is kept for signature stability and ignored.
    """
    warm = set(range(offset, min(offset + num_requests, row_count)))
    order = [r for r in range(offset - 1, -1, -1)] \
        + [r for r in range(row_count - 1, offset + num_requests - 1, -1)]
    return [r for r in order if r not in warm]


SETTLE_BACKUP_S = float(os.environ.get("KVPRESS_SETTLE_BACKUP_S", "4"))
DROP_RETRY_S = float(os.environ.get("KVPRESS_DROP_RETRY_S", "5"))
DROP_MAX_ATTEMPTS = int(os.environ.get("KVPRESS_DROP_MAX_ATTEMPTS", "3"))


def apply_cache_layer(experiment: Dict[str, Any], detection: Any,
                      adaptor: Any, result: Dict[str, Any],
                      verbose: bool = False,
                      metrics_base: Optional[str] = None
                      ) -> Optional[Dict[str, Any]]:
    """Run the placement phase after the normal run; returns the doc."""
    run_cfg = experiment["run"]
    layer = str(run_cfg.get("cache_layer") or "device")
    if layer == "device":
        return None

    target_cfg = experiment["target"]
    endpoint = detection.endpoint
    tbase = metrics_base or detection.metrics_base or detection.endpoint
    api_key = str(target_cfg.get("api_key") or "")
    insecure = bool(target_cfg.get("insecure"))
    caps = detection.capabilities or {}
    supported = list(caps.get("cache_layers") or ["device"])
    if layer not in supported:
        reason = adaptor.cache_layer_requirements().get(
            layer, "the engine advertises cache_layers=[%s]"
            % ", ".join(supported))
        raise SystemExit("--cache-layer %s is not available: %s"
                         % (layer, reason))

    dataset = result.get("dataset") or {}
    row_count = int(dataset.get("row_count") or 0)
    row_len = int(dataset.get("row_len") or 0)
    offset = int(dataset.get("dataset_offset") or 0)
    num_requests = int(dataset.get("num_requests") or 1)
    warm_tokens = sum(int(s.get("prompt_tokens_server")
                          or s.get("prompt_tokens_target") or 0)
                      for s in result.get("samples") or []
                      if s.get("ok"))
    warm_rows = [r for r in range(offset, min(offset + num_requests,
                                              row_count))]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base_label = str(run_cfg.get("label") or "run")
    warnings: List[str] = []

    doc: Dict[str, Any] = {
        "schema": "kvpress.cache_layer/1",
        "requested": layer,
        "engine": detection.engine,
        "warm": {"rows": warm_rows, "requests": num_requests,
                 "prompt_tokens": int(dataset.get("prompt_tokens") or 0),
                 "device_tokens_est": warm_tokens},
        "method": None, "plan": None, "filler": None, "drop_cache": None,
        "write_policy": None,
        "preflush": run_cfg.get("preflush_audit"),
        "preflush_skipped": (run_cfg.get("cache_preflush", True) is False),
        "state_before": None, "state_after": None,
        "achieved": None, "warnings": warnings,
    }

    if layer == "host":
        _squeeze_host(experiment, detection, adaptor, doc, endpoint, tbase,
                      api_key, insecure, row_count, row_len, offset,
                      num_requests, warm_tokens, stamp, base_label, warnings,
                      verbose)
    elif layer == "storage":
        policy = adaptor.write_policy(
            {"server_info": detection.server_info or {}})
        doc["write_policy"] = policy
        if policy == "write_back":
            _squeeze_to_storage(experiment, detection, adaptor, doc,
                                endpoint, tbase, api_key, insecure, row_count,
                                row_len, offset, num_requests, warm_tokens,
                                stamp, base_label, warnings, verbose)
        else:
            _drop_to_storage(experiment, detection, adaptor, doc, endpoint,
                             tbase, api_key, insecure, stamp, base_label,
                             warnings, verbose)

    warnings.append(
        "placement is never replayed in place: every L2/L3 hit would "
        "load_back into HBM and destroy the placed state (read-is-transfer). "
        "'achieved' proves the placement step; the landing tier is proven by "
        "the next run of the same prompts WITHOUT --cache-layer")

    runs_dir = Path("runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / ("kvpress-cache-layer-%s-%s.json" % (base_label, stamp))
    doc["report_path"] = str(path)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return doc


def _settle_device_gauges(experiment, detection, adaptor, tbase, api_key,
                          insecure, row_count, offset, num_requests, warnings,
                          verbose):
    """Sample the device gauges the engine actually refreshed.

    SGLang recomputes kv_available/kv_evictable/kv_used on a scheduler step, so
    reading /metrics right after the warm request returns the *in-flight* split
    (used=warm, evictable=0).  Planning a squeeze from that sample under-fills
    it by exactly the warm volume, so the warm KV never leaves the device and a
    replay hits device instead of host.  One tiny request forces a step.
    """
    page = int((detection.server_info or {}).get("page_size") or 1)
    rows = _filler_rows(row_count, offset, num_requests,
                        (offset + num_requests) % max(1, row_count))
    state = None
    for attempt in range(1, 4):
        sample = capture(tbase, api_key, insecure, adaptor,
                         include_metrics=True, include_server_info=False)
        state = adaptor.squeeze_state({"server_info": detection.server_info},
                                      sample)
        if state is None or state.free is None or state.evictable is None:
            return state
        if (state.running or 0) or not rows:
            return state
        if int(state.evictable or 0) or not int(state.used or 0):
            return state
        _log("device gauges still report the warm request as in-flight; "
             "kicking the scheduler (%d/3)" % attempt, verbose)
        _send(experiment, "clkick-%d" % attempt, rows[0], 1,
              max(page * 2, 128), verbose)
        time.sleep(1.0)
    warnings.append("the engine kept reporting the warm request as in-flight; "
                    "the squeeze plan may be approximate")
    return state


def _squeeze_host(experiment, detection, adaptor, doc, endpoint, tbase,
                  api_key, insecure, row_count, row_len, offset, num_requests,
                  warm_tokens, stamp, base_label, warnings, verbose,
                  target: str = "host") -> None:
    run_cfg = experiment["run"]
    doc["method"] = "eviction-fill"
    state = _settle_device_gauges(experiment, detection, adaptor, tbase, api_key,
                                  insecure, row_count, offset, num_requests,
                                  warnings, verbose)
    doc["state_before"] = state.to_json() if state else None
    if state is None or state.free is None or state.evictable is None:
        raise SystemExit("%s did not report the device cache gauges that "
                         "--cache-layer host needs" % detection.engine)
    if (state.running or 0) > 0 or (state.waiting or 0) > 0:
        raise SystemExit("engine is busy (running=%s waiting=%s); cache-layer "
                         "placement requires an idle server"
                         % (state.running, state.waiting))
    if state.estimated:
        warnings.append(
            "engine exposes no cache gauges (no /metrics): the plan assumes "
            "an idle, exclusive deployment and refills the whole device pool "
            "(~%s tokens)" % state.capacity)
    plan = adaptor.squeeze_plan(state, warm_tokens,
                                int(experiment["run"].get("filler_chunk")
                                    or DEFAULT_FILLER_CHUNK))
    doc["plan"] = plan.to_json() if plan else None
    if plan is None:
        raise SystemExit("%s could not build a squeeze plan from %s"
                         % (detection.engine, state.to_json()))
    if not state.estimated and state.host_total and \
            state.host_used + plan.target_tokens + warm_tokens > \
            state.host_total:
        if target == "storage":
            # Residency is not the goal here: the host tier is a conveyor.
            # Under write_back an L2 eviction writes the page to the storage
            # backend BEFORE freeing it, so warm and filler pages flow
            # through L2 into L3 regardless of how small L2 is.  The only
            # real ceiling is L3 capacity -- proven by the next replay's
            # tier column, not guessable here.
            warnings.append(
                "host tier is TRANSIT for storage placement: host_used %s + "
                "fillers %s + warm %s > host_total %s; pages flow through L2 "
                "into L3 (write_back backs up before freeing). No L2 "
                "residency is required; L3 capacity is the only ceiling and "
                "the next run WITHOUT --cache-layer proves the landing tier."
                % (state.host_used, plan.target_tokens, warm_tokens,
                   state.host_total))
            doc["host_transit"] = True
        else:
            # write_through makes every filler token land in L2 at insert
            # time and the warm copy is the OLDEST host entry (written
            # before the fillers, never refreshed by device hits): any host
            # overflow at all evicts the target first. This is arithmetic,
            # not a race -- refuse instead of guaranteeing an L3 landing the
            # user did not ask for.
            raise SystemExit(
            "host tier cannot absorb the squeeze: host_used %s + fillers %s "
            "+ warm %s > host_total %s. Start from a clean cache (default "
            "preflush was %s) or size L2 larger (--hicache-size / "
            "--hicache-ratio > device pool + warm); on a write_through "
            "deployment there is no smaller squeeze that also evicts the "
            "warm rows. --no-cache-preflush does not lift this gate."
                % (state.host_used, plan.target_tokens, warm_tokens,
                   state.host_total,
                   "skipped (--no-cache-preflush)"
                   if run_cfg.get("cache_preflush") is False
                   else ("a pre-run drop_cache ran but the host still does "
                         "not fit" if run_cfg.get("preflush_audit")
                         else "not applicable")))
    if plan.target_tokens <= 0:
        doc["achieved"] = "nothing-to-squeeze"
        warnings.append("device cache is empty; nothing to squeeze")
        return
    chunk = min(plan.chunk_tokens, max(plan.block_size, _model_context(
        endpoint, api_key, insecure, detection)))
    chunk -= chunk % plan.block_size
    chunk = max(plan.block_size, min(chunk, max(plan.block_size, row_len)))

    candidates = _filler_rows(row_count, offset, num_requests,
                              (offset + num_requests) % max(1, row_count))
    if not candidates:
        raise SystemExit("the dataset has no rows outside the warm window to "
                         "squeeze with (row_count=%d, num_requests=%d)"
                         % (row_count, num_requests))
    cap_needed = chunk * len(candidates)
    if cap_needed < plan.target_tokens:
        warnings.append(
            "only %d filler rows are available (%d tokens at chunk %d), less "
            "than the %d-token squeeze target; placement will be partial"
            % (len(candidates), cap_needed, chunk, plan.target_tokens))

    allocated = 0
    rows_used: List[int] = []
    rows_skipped: List[int] = []
    runs: List[str] = []
    skips = 0
    pos = 0
    # Every filler token that lands in device is ALSO copied (fresh
    # write-through insert) or loaded back (L3 hit under wait_complete)
    # into the host pool: L2 churn tracks prompt volume sent, not device
    # allocation. Stop one batch before overflow -- overflow would evict
    # the oldest host entry, which is always the warm copy.
    host_churn_budget = (None if state.estimated or not state.host_total
                         else max(0, state.host_total - state.host_used))
    served_total = 0
    while allocated < plan.target_tokens and pos < len(candidates):
        row = candidates[pos]
        pos += 1
        per_request = max(plan.block_size,
                          min(chunk, plan.target_tokens - allocated))
        per_request -= per_request % plan.block_size
        per_request = max(plan.block_size, per_request)
        if host_churn_budget is not None and target != "storage" and \
                served_total + per_request > host_churn_budget:
            warnings.append(
                "stopped fillers at %d/%d target tokens: the host tier "
                "cannot absorb more filler churn (budget %d, spent %d). "
                "Continuing would overflow L2 and evict the warm copy "
                "(oldest entry). Likely cause: filler rows are already in "
                "L3 (drop_cache does not clear it) and load back into L2; "
                "clear the storage backend or use fresh dataset rows."
                % (allocated, plan.target_tokens, host_churn_budget,
                   served_total))
            doc["host_budget_exhausted"] = {
                "allocated": allocated, "served": served_total,
                "budget": host_churn_budget}
            break
        probe_before = capture(tbase, api_key, insecure, adaptor,
                               include_metrics=True, include_server_info=False)
        label = "clfill-%s-%02d" % (stamp, pos - 1)
        filler_extras = dict(adaptor.request_extras(
            {"server_info": detection.server_info, "metrics": {}}))
        batch, path = _send(experiment, label, row, 1, per_request, verbose,
                            extras=filler_extras or None)
        runs.append(str(path))
        samples = batch.get("samples") or []
        served = sum(int(s.get("prompt_tokens_server")
                         or s.get("prompt_tokens_target") or 0)
                     for s in samples if s.get("ok"))
        cached = 0
        known = True
        for sample in samples:
            attribution = adaptor.classify(sample, per_request)
            if attribution.cached_tokens is None:
                known = False
                break
            cached += attribution.cached_tokens
        new_tokens = max(0, served - cached) if known else served
        if served > 0:
            served_total += served
        if known and served > 0 and cached * 4 >= served * 3:
            # >=75% of this filler row was cached: it mostly churns L2
            # (load-back) while barely moving device. Skip it.
            rows_skipped.append(row)
            skips += 1
            _log("filler row %d skipped: %d/%d tokens already cached "
                 "(L2/L3 residue)" % (row, cached, served), verbose)
            if skips >= MAX_CONSECUTIVE_SKIPS:
                warnings.append(
                    "%d consecutive filler rows were >=75%% cached; the "
                    "dataset region is polluted by earlier experiments. "
                    "Nothing left to squeeze with -- clear the storage "
                    "backend or use fresh rows." % skips)
                break
            continue
        if not known and served > 0:
            probe_after = capture(tbase, api_key, insecure, adaptor,
                                  include_metrics=True,
                                  include_server_info=False)
            hits = adaptor.filler_hit_delta(probe_before, probe_after)
            if hits is not None:
                new_tokens = max(0, int(round(served - hits)))
        if new_tokens > 0:
            rows_used.append(row)
            allocated += new_tokens
            skips = 0
        else:
            rows_skipped.append(row)
            skips += 1
            if skips >= MAX_CONSECUTIVE_SKIPS:
                warnings.append(
                    "%d filler rows allocated nothing (already cached); stop. "
                    "Use a fresh dataset offset for the fillers." % skips)
                break
        _log("filler row %d: %d new device tokens (%d/%d)"
             % (row, new_tokens, allocated, plan.target_tokens), verbose)

    after = capture(tbase, api_key, insecure, adaptor,
                    include_metrics=True, include_server_info=False)
    doc["state_after"] = (adaptor.squeeze_state(
        {"server_info": detection.server_info}, after).to_json()
        if state else None)
    doc["filler"] = {"requests": len(runs), "allocated_tokens": allocated,
                     "served_tokens": served_total,
                     "chunk_tokens": chunk, "rows_used": rows_used,
                     "rows_skipped_cached": rows_skipped, "runs": runs}
    if allocated >= plan.target_tokens:
        doc["achieved"] = "squeezed"
    elif allocated > 0:
        doc["achieved"] = "partial"
        warnings.append("only %d of %d squeeze tokens were allocated"
                        % (allocated, plan.target_tokens))
    else:
        doc["achieved"] = "failed"
        warnings.append("the squeeze allocated nothing")
    warnings.append("filler KV now occupies the device tier; the run's "
                    "entries moved to a lower tier")


def _drop_to_storage(experiment, detection, adaptor, doc, endpoint, tbase,
                     api_key, insecure, stamp, base_label, warnings,
                     verbose) -> None:
    from .control import run_control

    doc["method"] = "drop_cache"
    # write-through backup to L3 is asynchronous; give it a moment before
    # the device/host tiers are invalidated.
    _log("waiting %.0fs for HiCache storage backup" % SETTLE_BACKUP_S, verbose)
    time.sleep(SETTLE_BACKUP_S)
    audit = run_control(endpoint, "drop_cache", api_key=api_key,
                        insecure=insecure)
    doc["drop_cache"] = {
        "ok": bool(audit.get("ok")),
        "route": audit.get("route"),
        "audit_path": audit.get("audit_path"),
        "error": audit.get("error"),
    }
    if not audit.get("ok"):
        doc["achieved"] = "failed"
        warnings.append("drop_cache failed: %s" % audit.get("error"))
        return
    doc["achieved"] = "dropped"
    warnings.append("device and host tiers were invalidated; the KV of the "
                    "run survives only in the L3 storage backend")


def _squeeze_to_storage(experiment, detection, adaptor, doc, endpoint, tbase,
                        api_key, insecure, row_count, row_len, offset,
                        num_requests, warm_tokens, stamp, base_label,
                        warnings, verbose) -> None:
    """write_back storage placement: squeeze to host, then drop.

    Under ``write_back`` the warm rows have no copy below the device tier
    until an eviction happens; the eviction write-back ack is what chains
    the async L3 backup (unified_radix_cache._finish_write_through_ack ->
    write_backup_storage).  So: run the host squeeze, let the backups land,
    and only then invalidate device+host.  A drop before the eviction would
    destroy the only copy -- which is exactly what ``write_through`` mode
    must NOT do; the next replay's tier column proves either way.
    """
    from .control import run_control

    _squeeze_host(experiment, detection, adaptor, doc, endpoint, tbase,
                  api_key, insecure, row_count, row_len, offset,
                  num_requests, warm_tokens, stamp, base_label, warnings,
                  verbose, target="storage")
    doc["method"] = "eviction-fill+drop_cache"
    achieved = doc.get("achieved")
    if achieved in (None, "failed"):
        warnings.append(
            "write_back: the squeeze did not evict the warm rows, so no "
            "host write-back (and no L3 backup) happened; drop_cache "
            "skipped -- dropping now would destroy the only copy")
        return
    if achieved == "partial":
        warnings.append(
            "write_back: the squeeze was partial; any warm copy still in "
            "the device tier will be destroyed by drop_cache without ever "
            "reaching L3 (the next replay's tier column will show it)")
    # Backup patience scales with volume: the flush gate refuses while
    # ongoing_backup > 0, so retry drops until this budget runs out.  Large
    # transits (millions of tokens) need minutes, not the 3x5s default;
    # small placements break out on the first successful drop anyway.
    served = int((doc.get("filler") or {}).get("served_tokens") or 0)
    budget_s = max(SETTLE_BACKUP_S + DROP_MAX_ATTEMPTS * DROP_RETRY_S,
                   min(900.0, (warm_tokens + served) / 2000.0))
    _log("waiting up to %.0fs for eviction-triggered L3 backups to land"
         % budget_s, verbose)
    deadline = time.time() + budget_s
    time.sleep(min(SETTLE_BACKUP_S, budget_s))
    audit = None
    attempt = 0
    while True:
        attempt += 1
        audit = run_control(endpoint, "drop_cache", api_key=api_key,
                            insecure=insecure)
        if audit.get("ok") or time.time() >= deadline:
            break
        # the flush gate refuses while ongoing_backup > 0; give the
        # still-writing L3 backups a moment and retry.
        _log("drop_cache refused (attempt %d): %s; retrying in %.0fs "
             "(backup budget %.0fs left)"
             % (attempt, audit.get("error"), DROP_RETRY_S,
                max(0.0, deadline - time.time())), verbose)
        time.sleep(DROP_RETRY_S)
    doc["drop_cache"] = {
        "ok": bool(audit.get("ok")),
        "route": audit.get("route"),
        "audit_path": audit.get("audit_path"),
        "error": audit.get("error"),
        "attempts": attempt,
    }
    if not audit.get("ok"):
        doc["achieved"] = "failed"
        warnings.append("drop_cache failed after %d attempts within %.0fs "
                        "backup budget: %s"
                        % (attempt, budget_s, audit.get("error")))
        return
    doc["achieved"] = "dropped"
    warnings.append("write_back: the warm KV was evicted to host (the "
                    "write-back ack chained the L3 backup), then device and "
                    "host tiers were invalidated; the run survives only in "
                    "the L3 storage backend")


def _load_bytes(adaptor, tbase, api_key, insecure) -> Optional[float]:
    telemetry = capture(tbase, api_key, insecure, adaptor,
                        include_metrics=True, include_server_info=False)
    return adaptor.offload_load_bytes(telemetry)


def render_markdown(doc: Dict[str, Any]) -> str:
    lines = ["#### Cache layer: %s" % doc["requested"], ""]
    plan = doc.get("plan") or {}
    filler = doc.get("filler") or {}
    rows: List[Tuple[Any, ...]] = [
        ["engine", doc.get("engine")],
        ["method", doc.get("method")],
        ["warm rows", _rows_text((doc.get("warm") or {}).get("rows"))],
    ]
    if doc.get("method") == "eviction-fill":
        state = doc.get("state_before") or {}
        rows += [
            ["device free / evictable",
             "%s / %s" % (state.get("free"), state.get("evictable"))],
            ["squeeze target", plan.get("target_tokens")],
            ["allocated by fillers", filler.get("allocated_tokens")],
            ["filler requests", filler.get("requests")],
            ["filler rows", _rows_text(filler.get("rows_used"))],
        ]
    if doc.get("preflush") is not None or doc.get("preflush_skipped"):
        pre = doc.get("preflush")
        rows += [["preflush (pre-run drop_cache)",
                 pre.get("ok") if pre else "skipped by flag"]]
    if doc.get("drop_cache") is not None:
        drop = doc["drop_cache"]
        rows += [["drop_cache route", drop.get("route")],
                 ["drop_cache ok", drop.get("ok")]]
    rows.append(["achieved", doc.get("achieved")])
    lines.append(_table(("item", "value"), rows))
    lines.append("")
    lines.append("report: %s" % doc.get("report_path"))
    return "\n".join(lines)


def _rows_text(rows: Optional[List[int]]) -> str:
    if not rows:
        return "-"
    if len(rows) > 16:
        return "%d rows (%s..%s)" % (len(rows), rows[0], rows[-1])
    return ", ".join(str(r) for r in rows)
