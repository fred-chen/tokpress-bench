"""Telemetry snapshots around a tokspress run."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import httpx

from .adaptors.base import Adaptor, Telemetry


def capture(endpoint: str, api_key: str, insecure: bool, adaptor: Adaptor,
            include_metrics: bool = True,
            include_server_info: bool = True,
            timeout: float = 10.0, limit: int = 4_000_000) -> Telemetry:
    headers = {"Authorization": "Bearer " + api_key} if api_key else {}
    telemetry = Telemetry(captured_at=time.strftime("%Y-%m-%dT%H:%M:%STZ",
                                                    time.gmtime()))
    with httpx.Client(headers=headers, verify=not insecure,
                      timeout=timeout, follow_redirects=False) as client:
        if include_metrics:
            try:
                response = client.get(endpoint + "/metrics")
                if response.status_code == 200:
                    telemetry.metrics = adaptor.telemetry_metrics(
                        response.text[:limit])
                else:
                    telemetry.errors.append(
                        "GET /metrics -> HTTP %d" % response.status_code)
            except Exception as exc:
                telemetry.errors.append("GET /metrics failed: %r" % exc)
        load_url = adaptor.telemetry_load_url()
        if load_url:
            urls = [load_url]
            fallback = adaptor.telemetry_load_fallback_url()
            if fallback:
                urls.append(fallback)
            for url in urls:
                try:
                    response = client.get(endpoint + url)
                    if response.status_code == 200:
                        try:
                            telemetry.load = adaptor.telemetry_load(
                                response.json())
                        except Exception:
                            pass
                        if telemetry.load:
                            break
                except Exception:
                    pass  # load probe is optional; never fatal
        if include_server_info:
            try:
                response = client.get(endpoint + "/server_info")
                if response.status_code == 200:
                    doc = response.json()
                    if isinstance(doc, dict):
                        telemetry.server_info = adaptor.telemetry_server_info(doc)
                else:
                    telemetry.errors.append(
                        "GET /server_info -> HTTP %d" % response.status_code)
            except Exception as exc:
                telemetry.errors.append("GET /server_info failed: %r" % exc)
    return telemetry


def diff_counters(before: Telemetry, after: Telemetry,
                  family: str) -> Dict[str, float]:
    """Per-label counter delta for a metric family (after - before)."""
    a = (before.metrics.get(family) or {})
    b = (after.metrics.get(family) or {})
    out: Dict[str, float] = {}
    for key, value in b.items():
        if not isinstance(value, (int, float)):
            continue
        previous = a.get(key)
        out[key] = float(value) - (float(previous) if previous is not None
                                   else 0.0)
    return out
