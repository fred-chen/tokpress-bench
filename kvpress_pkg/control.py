"""Gated engine control actions (flush/pause/reset/sleep)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from .adaptors import adaptor_for
from .detect import detect
from .telemetry import capture

SUPPORTED_ACTIONS = ("drop_cache", "clear_storage", "pause", "resume",
                     "sleep", "wake")
L3_ABSENT = "no L3 storage backend is attached to this engine; nothing to clear"
# Engine-neutral effects.  How each engine implements an action (which route,
# which payload) belongs to that engine's adaptor, not to this help text.
ACTION_HELP = {
    "drop_cache": "invalidate the prefix cache held in engine memory. "
                  "Nothing is copied to another tier, and an attached L3 "
                  "storage backend is untouched unless --include-storage "
                  "is passed",
    "clear_storage": "clear only the attached L3 storage backend, leaving the "
                     "device and host tiers of the prefix cache in place "
                     "(what a deployment without L3 must look like mid-run)",
    "pause": "stop admitting new work; in-flight requests hold until resume",
    "resume": "resume scheduling after pause",
    "sleep": "put the engine to sleep and release GPU memory; vLLM must be "
             "started with --enable-sleep-mode",
    "wake": "wake a sleeping engine and restore its memory",
}


def run_control(endpoint: str, action: str, api_key: str = "",
                insecure: bool = False,
                dry_run: bool = False, include_storage: bool = False,
                timeout: float = 30.0) -> Dict[str, Any]:
    if action not in SUPPORTED_ACTIONS:
        raise SystemExit("unknown control action %r; supported: %s"
                         % (action, ", ".join(SUPPORTED_ACTIONS)))
    if include_storage and action != "drop_cache":
        raise SystemExit("--include-storage only applies to drop_cache")

    detection = detect(endpoint, api_key=api_key, insecure=insecure)
    adaptor = adaptor_for(detection.engine)
    # Which tiers the engine says it has.  An sglang started without a storage
    # backend answers HTTP 400 on the clear route ("hierarchical cache is not
    # enabled") -- that is an ABSENCE, not a failure, and treating it as one
    # killed whole sweeps on plain engines (2026-12-09, a100 endpoint without
    # L2/L3: the device flush had already succeeded, only the sweep died).
    layers = list((detection.capabilities or {}).get("cache_layers") or [])
    l3_attached = "storage" in layers if layers else None
    if action == "clear_storage":
        # the storage backend IS the target here, not an extra tier to sweep
        # along with a device flush, so the storage phase stays off
        route = adaptor.storage_clear_route()
        if route is None:
            raise SystemExit("%s has no storage-backend clear route; "
                             "clear_storage is not available"
                             % detection.engine)
    else:
        route = adaptor.control_routes().get(action)
        if route is None:
            raise SystemExit(
                "%s does not support %r; it supports: %s"
                % (detection.engine, action,
                   ", ".join(sorted(adaptor.control_routes())) or "none"))
    storage_route = adaptor.storage_clear_route() if include_storage else None
    if include_storage and storage_route is None:
        raise SystemExit("%s has no storage-backend clear route; "
                         "--include-storage is not available"
                         % detection.engine)
    skip_reason = None
    if l3_attached is False:
        if action == "clear_storage":
            return {"schema": "kvpress.control/1", "action": action,
                    "engine": detection.engine,
                    "endpoint": detection.endpoint, "route": route,
                    "ok": True, "skipped": L3_ABSENT, "dry_run": dry_run,
                    "audit_path": None}
        if storage_route:
            storage_route, skip_reason = None, L3_ABSENT

    if dry_run:
        planned = {
            "schema": "kvpress.control/1",
            "action": action,
            "engine": detection.engine,
            "endpoint": detection.endpoint,
            "route": route,
            "dry_run": True,
            "audit_path": None,
        }
        if storage_route:
            planned["storage_route"] = storage_route
        if skip_reason:
            planned["storage_skipped"] = skip_reason
        return planned

    before = capture(detection.endpoint, api_key, insecure, adaptor,
                     include_metrics=True, include_server_info=True)
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    audit: Dict[str, Any] = {
        "schema": "kvpress.control/1",
        "action": action,
        "engine": detection.engine,
        "endpoint": detection.endpoint,
        "route": route,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "before": before.to_json(),
    }
    if skip_reason:
        audit["storage_skipped"] = skip_reason
    try:
        with httpx.Client(headers=headers, verify=not insecure,
                          timeout=timeout, follow_redirects=False) as client:
            response = client.post(detection.endpoint + route, json={})
        audit["http_status"] = response.status_code
        audit["body"] = response.text[:2000]
        if response.status_code in (200, 202, 204):
            audit["ok"] = True
        elif response.status_code in (404, 405):
            audit["ok"] = False
            audit["error"] = ("%s is not available on this %s deployment "
                              "(HTTP %d); the adaptor declares the action but "
                              "the server did not register the route"
                              % (route, detection.engine, response.status_code))
        else:
            audit["ok"] = False
            audit["error"] = "HTTP %d: %s" % (response.status_code,
                                              response.text[:500])
    except Exception as exc:
        audit["ok"] = False
        audit["error"] = "%s: %s" % (type(exc).__name__, exc)

    if audit.get("ok") and storage_route:
        storage: Dict[str, Any] = {"route": storage_route}
        try:
            with httpx.Client(headers=headers, verify=not insecure,
                              timeout=timeout, follow_redirects=False) as client:
                response = client.post(detection.endpoint + storage_route,
                                       json={})
            storage["http_status"] = response.status_code
            storage["body"] = response.text[:500]
            storage["ok"] = response.status_code in (200, 202, 204)
            if not storage["ok"]:
                storage["error"] = "HTTP %d" % response.status_code
        except Exception as exc:
            storage["ok"] = False
            storage["error"] = "%s: %s" % (type(exc).__name__, exc)
        audit["storage"] = storage
        if not storage["ok"]:
            audit["ok"] = False
            audit["error"] = ("memory cache was dropped but storage clear "
                              "failed: %s" % storage.get("error", "unknown"))

    if audit.get("ok"):
        after = capture(detection.endpoint, api_key, insecure, adaptor,
                        include_metrics=True, include_server_info=True)
        audit["after"] = after.to_json()
    audit["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime())
    runs = Path("runs")
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / ("control-%s-%s.json"
                   % (action, time.strftime("%Y%m%d-%H%M%S",
                                            time.localtime())))
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    audit["audit_path"] = str(path)
    return audit
