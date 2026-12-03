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
            "--timeout", str(float(target_cfg.get("timeout") or 600.0)),
            "--no-verify-dataset"]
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
SETTLE_VERIFY_S = float(os.environ.get("KVPRESS_SETTLE_VERIFY_S", "3"))
VERIFY_MAX_ATTEMPTS = 3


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
        "verify": None, "state_before": None, "state_after": None,
        "achieved": None, "warnings": warnings,
    }

    prompt_tokens = int(dataset.get("prompt_tokens") or 0)
    pre_confirmed = False
    if run_cfg.get("cache_verify"):
        # Before touching anything, make the server itself confirm the warm
        # entries are visible in its radix cache.  PD prefill commits radix
        # entries late; without this, a verify miss cannot be told apart
        # from "never cached", and every replay pollutes the state it
        # measures.  After confirmation the post-placement replay is a
        # single authoritative probe.
        pre = _confirm_warm(experiment, detection, adaptor, endpoint,
                            api_key, insecure, offset, num_requests,
                            prompt_tokens, stamp, warnings, verbose)
        doc["warm_visible"] = pre
        pre_confirmed = bool(pre["confirmed"])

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

    if not run_cfg.get("cache_verify"):
        warnings.append(
            "placement was not replayed (--cache-verify off): 'achieved' only "
            "proves the fillers allocated the planned volume, not which tier "
            "serves the warm rows; replay them or rerun with --cache-verify")

    if run_cfg.get("cache_verify"):
        _verify(experiment, detection, adaptor, doc, endpoint, tbase, api_key,
                insecure, layer, offset, num_requests, prompt_tokens, stamp,
                base_label, warnings, verbose,
                pre_confirmed=pre_confirmed)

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
                  warm_tokens, stamp, base_label, warnings, verbose) -> None:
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
        # write_through makes every filler token land in L2 at insert time
        # and the warm copy is the OLDEST host entry (written before the
        # fillers, never refreshed by device hits): any host overflow at all
        # evicts the target first. This is arithmetic, not a race -- refuse
        # instead of guaranteeing an L3 landing the user did not ask for.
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
               else ("a pre-run drop_cache ran but the host still does not "
                     "fit" if run_cfg.get("preflush_audit")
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
        if host_churn_budget is not None and \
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
                        insecure=insecure, refresh=False)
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
    must NOT do and what the achieved labels (dropped-to-storage /
    dropped-lost) prove either way.
    """
    from .control import run_control

    _squeeze_host(experiment, detection, adaptor, doc, endpoint, tbase,
                  api_key, insecure, row_count, row_len, offset,
                  num_requests, warm_tokens, stamp, base_label, warnings,
                  verbose)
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
            "reaching L3 (verify will report dropped-lost)")
    _log("waiting %.0fs for eviction-triggered L3 backups to land"
         % SETTLE_BACKUP_S, verbose)
    time.sleep(SETTLE_BACKUP_S)
    audit = None
    attempt = 0
    for attempt in range(1, DROP_MAX_ATTEMPTS + 1):
        audit = run_control(endpoint, "drop_cache", api_key=api_key,
                            insecure=insecure, refresh=False)
        if audit.get("ok"):
            break
        if attempt < DROP_MAX_ATTEMPTS:
            # the flush gate refuses while ongoing_backup > 0; give the
            # still-writing L3 backups a moment and retry.
            _log("drop_cache refused (attempt %d/%d): %s; retrying in %.0fs"
                 % (attempt, DROP_MAX_ATTEMPTS, audit.get("error"),
                    DROP_RETRY_S), verbose)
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
        warnings.append("drop_cache failed after %d attempts: %s"
                        % (attempt, audit.get("error")))
        return
    doc["achieved"] = "dropped"
    warnings.append("write_back: the warm KV was evicted to host (the "
                    "write-back ack chained the L3 backup), then device and "
                    "host tiers were invalidated; the run survives only in "
                    "the L3 storage backend")


def _confirm_warm(experiment, detection, adaptor, endpoint, api_key,
                  insecure, offset, num_requests, prompt_tokens, stamp,
                  warnings, verbose) -> Dict[str, Any]:
    extras = dict(adaptor.request_extras(
        {"server_info": detection.server_info, "metrics": {},
         "request_api": detection.request_api}))
    attempts = 0
    confirmed = False
    while attempts < VERIFY_MAX_ATTEMPTS and not confirmed:
        attempts += 1
        if attempts > 1:
            _log("warm entries not cached yet; retrying confirm (%d/%d)"
                 % (attempts, VERIFY_MAX_ATTEMPTS), verbose)
            time.sleep(SETTLE_VERIFY_S)
        result, _path = _send(
            experiment, "clwarm-%s-a%d" % (stamp, attempts), offset,
            num_requests, prompt_tokens, verbose, extras=extras or None)
        samples = result.get("samples") or []
        confirmed = bool(samples) and all(
            s.get("ok")
            and (adaptor.classify(s, prompt_tokens).cached_tokens or 0) > 0
            for s in samples)
    if not confirmed:
        warnings.append(
            "the warm entries were never reported as cached before "
            "placement (late PD commit, or prefix caching off): the "
            "--cache-verify verdict stays informational and achieved is "
            "not re-labelled")
    return {"confirmed": confirmed, "attempts": attempts}


def _placement_verdict(layer, achieved, ok_all, host_hits, past_host, n,
                       any_cached, pre_confirmed):
    """Replay evidence outranks the allocation counter.

    Every probe reading device==0 && host>0 proves L2 residency whatever
    churn evicted the device copy (prefill allocations, or L3 load-backs
    whose tokens the filler counter skipped).  Where the replay cannot
    prove it -- device>0 reloads, mixed results -- only a completed
    placement step ("squeezed"/"dropped") lends credit.
    """
    if not n or not pre_confirmed:
        return achieved
    if layer == "host":
        if ok_all and host_hits == n:
            return "squeezed-to-host"
        if ok_all and achieved == "squeezed":
            return "squeezed-reloaded"
        if past_host == n:
            return "past-host"
        if achieved == "squeezed":
            return "squeezed-partial" if any_cached else "evicted-lost"
        return achieved
    if layer == "storage" and achieved == "dropped":
        return "dropped-to-storage" if ok_all else "dropped-lost"
    return achieved


def _verify(experiment, detection, adaptor, doc, endpoint, tbase, api_key,
            insecure, layer, offset, num_requests, prompt_tokens, stamp,
            base_label, warnings, verbose, pre_confirmed=False) -> None:
    extras = dict(adaptor.request_extras(
        {"server_info": detection.server_info, "metrics": {},
         "request_api": detection.request_api}))
    # device->host eviction and PD KV transfer settle asynchronously.
    _log("waiting %.0fs before the verify replay" % SETTLE_VERIFY_S, verbose)
    time.sleep(SETTLE_VERIFY_S)
    load_before = _load_bytes(adaptor, tbase, api_key, insecure)
    label = "clverify-%s" % stamp
    result, path = _send(experiment, label, offset, num_requests,
                         prompt_tokens, verbose, extras=extras or None)
    attempts = 1
    while (not pre_confirmed and attempts < VERIFY_MAX_ATTEMPTS and all(
            not (s.get("cached_tokens") or 0) for s in
            (result.get("samples") or []) if s.get("ok"))):
        # PD prefill commits the radix entry late (the entry only becomes
        # visible to the next request after a scheduler tick); each replay
        # doubles as another touch, so retry with a short settle.
        attempts += 1
        _log("verify saw no cache hit; replaying (attempt %d/%d)"
             % (attempts, VERIFY_MAX_ATTEMPTS), verbose)
        time.sleep(SETTLE_VERIFY_S)
        label = "clverify-%s-r%d" % (stamp, attempts)
        result, path = _send(experiment, label, offset, num_requests,
                             prompt_tokens, verbose, extras=extras or None)
    load_after = _load_bytes(adaptor, tbase, api_key, insecure)
    samples = []
    tiers = {}
    ok_all = True
    past_host = 0
    host_hits = 0
    reloaded_hits = 0
    for sample in result.get("samples") or []:
        attribution = adaptor.classify(sample, prompt_tokens)
        tiers[attribution.tier] = tiers.get(attribution.tier, 0) + 1
        entry = {"index": sample.get("index"),
                 "row": sample.get("dataset_row"),
                 "ok": bool(sample.get("ok")),
                 "ttft_ms": sample.get("ttft_ms"),
                 "tier": attribution.tier,
                 "device": attribution.device,
                 "host": attribution.host,
                 "storage": attribution.storage,
                 "cached_tokens": attribution.cached_tokens}
        samples.append(entry)
        if not sample.get("ok"):
            ok_all = False
            continue
        cached = attribution.cached_tokens or 0
        tiersplit = adaptor.per_request_tiers()
        # reload_credit: the placement step itself proved the warm KV left
        # the device (server-confirmed allocations reached the squeeze
        # target / the drop_cache wiped device+host).  A later hit whose
        # split says "device" is then a lower-tier reload, not a failure.
        # Credit a device hit as a lower-tier reload only once an earlier
        # verify sample in this same placement showed the KV coming back from a
        # lower tier.  Otherwise the allocation-level claim certifies its own
        # placement and a failed squeeze (device hit) reads back as success.
        credit = (doc.get("achieved") in ("squeezed", "dropped")
                  and (host_hits + reloaded_hits) > 0)
        host_hit = attribution.device == 0 and attribution.host > 0
        below = (attribution.device == 0 and attribution.host == 0
                 and cached > 0)
        if not tiersplit:
            # The engine cannot split tiers; any hit is lower-tier evidence
            # (host for this layer), and "below_host" is not claimable.
            below = False
        reload = cached > 0 and (attribution.device > 0 or not tiersplit)
        if layer == "host":
            placed = host_hit or (credit and reload and not below)
            if not placed and below:
                past_host += 1
        else:
            placed = cached > 0 and attribution.host == 0
        entry["state"] = ("host_hit" if host_hit else
                          "below_host" if below else
                          "hit" if (cached and not tiersplit) else
                          "reloaded" if (placed and layer == "host") else
                          "hit" if cached else "miss")
        if host_hit:
            host_hits += 1
        elif placed and layer == "host":
            reloaded_hits += 1
        if not placed:
            ok_all = False
    load_delta = (load_after - load_before
                  if load_before is not None and load_after is not None
                  else None)
    # Refine the allocation-level verdict into a placement verdict.
    doc["achieved"] = _placement_verdict(
        layer, doc.get("achieved"), ok_all, host_hits, past_host,
        len(samples), any((e.get("cached_tokens") or 0) > 0
                          for e in samples), pre_confirmed)
    doc["verify"] = {
        "attempts": attempts,
        "pre_confirmed": pre_confirmed,
        "past_host": past_host,
        "host_hits": host_hits,
        "reloaded_hits": reloaded_hits,
        "result_path": str(path),
        "samples": samples,
        "tier_counts": tiers,
        "offload_load_bytes_delta": load_delta,
        "note": "the probe reloads lower-tier hits back into HBM",
    }
    if past_host:
        warnings.append("--cache-verify: %d replay(s) landed BELOW the host "
                        "tier (storage-only): the host copy was evicted, the "
                        "KV did not stay in memory" % past_host)
    if not ok_all:
        warnings.append("--cache-verify: at least one replay did not land in "
                        "the requested %s tier (see the Replay table)" % layer)
    elif layer == "host" and not adaptor.per_request_tiers() \
            and load_delta == 0:
        warnings.append("--cache-verify: no CPU-offload load traffic was "
                        "observed during the replay")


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
    verify = doc.get("verify")
    if verify:
        lines += ["", "#### Replay (--cache-verify)", ""]
        header = ("#", "row", "ok", "TTFT ms", "device", "host", "storage",
                  "tier", "placement")
        table = [(s.get("index"), s.get("row"), "ok" if s.get("ok") else "err",
                  s.get("ttft_ms"), s.get("device"), s.get("host"),
                  s.get("storage"), s.get("tier"), s.get("state"))
                 for s in verify.get("samples") or []]
        lines.append(_table(header, table))
    lines.append("")
    lines.append("report: %s" % doc.get("report_path"))
    return "\n".join(lines)


def _rows_text(rows: Optional[List[int]]) -> str:
    if not rows:
        return "-"
    if len(rows) > 16:
        return "%d rows (%s..%s)" % (len(rows), rows[0], rows[-1])
    return ", ".join(str(r) for r in rows)
