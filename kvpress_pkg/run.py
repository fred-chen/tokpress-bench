"""kvpress run: detect the engine, invoke tokspress, analyse, report."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import ANALYSIS_SCHEMA, __version__
from .adaptors import adaptor_for
from .analysis import (analyze_samples, cross_check_sglang, preflight,
                       summarize)
from . import cache_layer
from .contract import (load_result, request_extras_for, resolve_engine,
                       tokspress_argv)
from .detect import DetectionError, detect
from .report import render_markdown, write_analysis
from .telemetry import capture

TOKPRESS = Path(__file__).resolve().parent.parent / "tokpress"


def _log(message: str) -> None:
    print("[kvpress] %s" % message, file=sys.stderr, flush=True)


def _parse_toml(path: Path) -> Dict[str, Any]:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore
        except ImportError:
            raise SystemExit("kvpress needs Python 3.11+ or the 'tomli' package")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except Exception as exc:
        raise SystemExit("could not read %s: %s" % (path, exc))
    if not isinstance(data, dict):
        raise SystemExit("%s must contain TOML tables" % path)
    allowed = {"run", "target", "telemetry"}
    unknown = set(data) - allowed
    if unknown:
        raise SystemExit("unknown TOML section(s) %s in %s; allowed: %s"
                         % (", ".join(sorted(unknown)), path,
                            ", ".join(sorted(allowed))))
    return data


def load_experiment(path: str) -> Dict[str, Any]:
    """Read one experiment TOML.  Validation happens after CLI overrides."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise SystemExit("experiment config not found: %s" % p)
    data = _parse_toml(p)
    return {
        "path": str(p),
        "run": dict(data.get("run") or {}),
        "target": dict(data.get("target") or {}),
        "telemetry": dict(data.get("telemetry") or {}),
    }


def empty_experiment() -> Dict[str, Any]:
    """Experiment built entirely from CLI flags."""
    return {"path": None, "run": {}, "target": {}, "telemetry": {}}


def validate_experiment(experiment: Dict[str, Any],
                        source: str = "<cli>") -> None:
    run = experiment["run"]
    target = experiment["target"]
    telemetry = experiment["telemetry"]
    where = experiment.get("path") or source
    if not target.get("endpoint"):
        raise SystemExit("%s: --endpoint (or [target].endpoint) is required"
                         % where)
    if not run.get("dataset"):
        raise SystemExit("%s: --dataset (or [run].dataset) is required"
                         % where)
    for key in ("prompt_tokens", "num_requests"):
        value = run.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise SystemExit("%s: %s must be an integer >= 1"
                             % (where, key))
    offset = run.get("dataset_offset")
    if offset is not None and (isinstance(offset, bool)
                               or not isinstance(offset, int) or offset < 0):
        raise SystemExit("%s: dataset_offset must be an integer >= 0" % where)
    for key in ("decode_tokens",):
        value = run.get(key)
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, int) or value < 1):
            raise SystemExit("%s: %s must be an integer >= 1" % (where, key))
    layer = run.get("cache_layer")
    if layer is None:
        run["cache_layer"] = "device"
    elif layer not in ("device", "host", "storage"):
        raise SystemExit("%s: cache_layer must be device, host or storage"
                         % where)
    if run.get("filler_chunk") is not None:
        value = run["filler_chunk"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise SystemExit("%s: filler_chunk must be an integer >= 1"
                             % where)
    # cache_verify stays tri-state (None/True/False): run_experiment flips
    # None to True only for --cache-layer host|storage; plain runs keep the
    # falsy default.
    extras = run.get("request_extra") or []
    if isinstance(extras, str):
        extras = [extras]
    if not isinstance(extras, list):
        raise SystemExit("%s: request_extra must be a list of JSON objects"
                         % where)
    run["request_extra"] = extras
    if telemetry.get("metrics") is None:
        telemetry["metrics"] = True
    if telemetry.get("server_info") is None:
        telemetry["server_info"] = True


def _vllm_counter_delta(before: Any, after: Any,
                        family: str) -> Optional[int]:
    """Integer counter delta for one vLLM metric family, or None."""
    before_metrics = getattr(before, "metrics", {}) or {}
    after_metrics = getattr(after, "metrics", {}) or {}
    previous = (before_metrics.get(family) or {})
    current = (after_metrics.get(family) or {})
    if not previous or not current:
        return None
    total = 0.0
    for key, value in current.items():
        if not isinstance(value, (int, float)):
            continue
        total += float(value) - float(previous.get(key, 0) or 0)
    return int(round(total))


def _label(experiment: Dict[str, Any]) -> str:
    """Effective label, slugged exactly like tokpress names its result
    files (dataset_slug) so the runs/tokpress-<label>-*.json glob always
    matches what tokpress actually wrote."""
    label = str(experiment["run"].get("label") or "").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-._")
    return slug or "run"


def _existing(label: str) -> set:
    pattern = str(Path("runs") / ("tokpress-%s-*.json" % label))
    return set(glob.glob(pattern))


def run_experiment(experiment: Dict[str, Any], dry_run: bool = False,
                   verbose: bool = False) -> Dict[str, Any]:
    run_cfg = experiment["run"]
    target = experiment["target"]
    endpoint = str(target["endpoint"])
    api_key = str(target.get("api_key") or os.environ.get("TOKPRESS_API_KEY")
                  or os.environ.get("OPENAI_API_KEY") or "")
    insecure = bool(target.get("insecure", False))

    log = _log if verbose else (lambda message: None)
    detection = detect(endpoint, api_key=api_key, insecure=insecure)
    engine = resolve_engine(detection.engine)
    adaptor = adaptor_for(engine)
    detection.capabilities = adaptor.capabilities({
        "server_info": detection.server_info,
        "metrics": detection.metrics,
        "version": detection.version,
        "owned_by": detection.owned_by,
        "request_api": detection.request_api,
        "metric_prefixes": {p: True for p in detection.metric_prefixes},
    }).to_json()
    log("engine detected: %s (%s) at %s"
         % (detection.engine, detection.confidence, detection.endpoint))

    run_cfg["request_api"] = detection.request_api
    layer = str(run_cfg.get("cache_layer") or "device")
    extras = request_extras_for(adaptor, detection, run_cfg.get("request_extra"))
    if (run_cfg.get("record_output_ids") or run_cfg.get("prefix_ids")) and \
            str(detection.engine or "").lower() != "sglang":
        # both features ride return_token_ids, which only sglang answers;
        # fail here rather than silently sending an engine-inert request
        raise SystemExit(
            "--record-output-ids/--prefix-ids ride return_token_ids, an "
            "sglang request field; engine detected as %s"
            % (detection.engine or "unknown"))
    if extras:
        log("request extras: %s"
             % json.dumps(extras, ensure_ascii=False, sort_keys=True))

    label = _label(experiment)
    run_cfg["label"] = label  # tokpress must name its result after it
    before_files = _existing(label)
    argv = [str(TOKPRESS)] + tokspress_argv(run_cfg, target, extras)
    if dry_run:
        print("kvpress dry-run")
        print("engine:   %s (%s)" % (detection.engine, detection.confidence))
        print("endpoint: %s" % detection.endpoint)
        print("tokpress: %s" % " ".join(argv[1:]))
        if layer in ("host", "storage") and run_cfg.get(
                "cache_preflush", True):
            print("preflush: drop_cache before the measured run "
                  "(--no-cache-preflush to keep current cache state)")
        print("evidence:")
        for line in detection.evidence:
            print("  - %s" % line)
        return {"dry_run": True}

    if layer in ("host", "storage"):
        if run_cfg.get("cache_verify") is None:
            # Verify OFF by default: any replay that HITS the placed tier
            # must load the KV back into HBM to prefill, so a self-proving
            # placement run destroys the very state the next same-prompt
            # run wants to measure.  The follow-up run IS the verification.
            run_cfg["cache_verify"] = False
        if run_cfg.get("cache_preflush", True):
            if "drop_cache" in ((detection.capabilities or {})
                                .get("control") or []):
                from .control import run_control
                audit = run_control(detection.endpoint, "drop_cache",
                                    api_key=api_key, insecure=insecure)
                run_cfg["preflush_audit"] = {
                    "ok": bool(audit.get("ok")),
                    "route": audit.get("route"),
                    "audit_path": audit.get("audit_path"),
                    "error": audit.get("error"),
                }
                if not audit.get("ok"):
                    raise SystemExit(
                        "cache-layer pre-run drop_cache failed: %s (retry "
                        "with --no-cache-preflush to place onto the current "
                        "cache state instead)" % audit.get("error"))
                log("cache-layer preflush: device+host invalidated, "
                    "placement starts clean")
            else:
                run_cfg["cache_preflush"] = False
                log("engine cannot drop_cache: placement will reuse the "
                    "existing device/host state (budget gate still applies)")

    telemetry_cfg = experiment["telemetry"]
    caps = detection.capabilities or {}
    want_metrics = bool(telemetry_cfg.get("metrics")) and \
        "metrics" in (caps.get("telemetry") or [])
    want_info = bool(telemetry_cfg.get("server_info")) and \
        "server_info" in (caps.get("telemetry") or [])
    metrics_base = detection.metrics_base or detection.endpoint
    before = capture(metrics_base, api_key, insecure, adaptor,
                     include_metrics=want_metrics,
                     include_server_info=want_info)
    log("telemetry before captured")

    log("running tokspress ...")
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise SystemExit("tokpress failed with exit code %d\n%s\n%s"
                         % (proc.returncode, proc.stdout, proc.stderr))

    def _tail(lines: int = 30) -> str:
        text = (proc.stderr or proc.stdout or "").strip()
        return "\n".join(text.splitlines()[-lines:])

    if proc.returncode:
        log("tokpress exited %d:\n%s" % (proc.returncode, _tail()))

    new_files = sorted(_existing(label) - before_files)
    if not new_files:
        raise SystemExit("tokpress produced no result file matching "
                         "runs/tokpress-%s-*.json (exit %d)\n%s"
                         % (label, proc.returncode, _tail()))
    result_path = Path(new_files[-1])
    result = load_result(result_path)

    after = capture(metrics_base, api_key, insecure, adaptor,
                    include_metrics=want_metrics,
                    include_server_info=want_info)
    log("telemetry after captured")

    target_tokens = int(result["config"].get("prompt_tokens", 0))
    attributions = analyze_samples(result.get("samples") or [], adaptor,
                                   target_tokens)
    summary = summarize(attributions)
    warnings: List[str] = []
    for item, sample in zip(attributions, result.get("samples") or []):
        if not sample.get("ok"):
            warnings.append("request %s failed: %s"
                            % (sample.get("index"), sample.get("error")))
    warnings.extend(preflight(adaptor, detection, before))
    if engine == "sglang":
        cross = cross_check_sglang(attributions, before, after)
        if cross.get("available") and not cross.get("consistent"):
            warnings.append(
                "SGLang per-request tier sums disagree with metric counters: "
                "%s vs %s (%s)" % (cross["from_samples"], cross["from_metrics"],
                                   cross.get("note") or ""))
    else:
        cross = {"available": False,
                 "reason": "engine exposes no per-tier counters"}

    aggregate = None
    if engine == "vllm":
        hits = _vllm_counter_delta(before, after,
                                   "vllm:prefix_cache_hits_total")
        queries = _vllm_counter_delta(before, after,
                                      "vllm:prefix_cache_queries_total")
        aggregate = {"prefix_cache_hits_delta": hits,
                     "prefix_cache_queries_delta": queries}
        if hits is None:
            aggregate["note"] = ("vLLM exposes prefix-cache counters only as "
                                 "aggregates; per-request tier attribution is "
                                 "unavailable")
        if not any(sample.get("cached_tokens") is not None
                   for sample in result.get("samples") or []):
            warnings.append(
                "This vLLM server does not return "
                "usage.prompt_tokens_details.cached_tokens; per-request cached "
                "tokens are unknown (aggregate prefix-cache hits were "
                "recorded in telemetry instead).")

    analysis = {
        "schema": ANALYSIS_SCHEMA,
        "version": __version__,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "experiment": experiment["path"],
        "detection": detection.to_json(),
        "run": {
            "result_path": str(result_path),
            "schema": result.get("schema"),
            "config_digest": (result.get("run") or {}).get("config_digest"),
            "summary": result.get("summary"),
            "config": result.get("config"),
        },
        "attribution": summary,
        "attributions": [item.to_json() for item in attributions],
        "cross_check": cross,
        "aggregate_cache": aggregate,
        "telemetry": {"before": before.to_json(), "after": after.to_json()},
        "preflight": preflight(adaptor, detection, before),
        "warnings": warnings,
    }
    cache_doc = None
    if str(run_cfg.get("cache_layer") or "device") != "device":
        cache_doc = cache_layer.apply_cache_layer(experiment, detection,
                                                  adaptor, result,
                                                  verbose=verbose,
                                                  metrics_base=metrics_base)
        analysis["cache_layer"] = {
            k: cache_doc.get(k)
            for k in ("requested", "method", "achieved", "report_path")}
        # `warnings` is the same list object the analysis dict references.
        warnings.extend(w for w in (cache_doc.get("warnings") or [])
                        if w not in warnings)
    analysis_path = write_analysis(label, analysis)
    analysis["analysis_path"] = str(analysis_path)
    print(render_markdown(analysis, result.get("samples") or []))
    if cache_doc is not None:
        print()
        print(cache_layer.render_markdown(cache_doc))
    return analysis


def analyze_result(path: str, engine_override: Optional[str] = None,
                   label: Optional[str] = None) -> Dict[str, Any]:
    """Re-analyse a stored tokspress result without re-running requests."""
    result_path = Path(path)
    result = load_result(result_path)
    endpoint = (result.get("run") or {}).get("endpoint") or ""
    detection: Optional[Any] = None
    if engine_override:
        engine = resolve_engine(engine_override)
    else:
        if not endpoint:
            raise SystemExit("%s has no run.endpoint; pass --engine "
                             "sglang|vllm to analyse offline" % result_path)
        try:
            detection = detect(endpoint)
            engine = resolve_engine(detection.engine)
        except DetectionError as exc:
            raise SystemExit("%s\n(Pass --engine sglang|vllm to analyse this "
                             "file offline.)" % exc)

    adaptor = adaptor_for(engine)
    target_tokens = int((result.get("config") or {}).get("prompt_tokens", 0))
    attributions = analyze_samples(result.get("samples") or [], adaptor,
                                   target_tokens)
    summary = summarize(attributions)
    warnings = ["request %s failed: %s" % (s.get("index"), s.get("error"))
                for s in (result.get("samples") or []) if not s.get("ok")]
    if detection is not None:
        warnings.extend(preflight(adaptor, detection, None))

    analysis = {
        "schema": ANALYSIS_SCHEMA,
        "version": __version__,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "offline-analysis",
        "detection": (detection.to_json() if detection is not None else {
            "engine": engine,
            "confidence": "assumed",
            "endpoint": endpoint,
            "evidence": ["engine supplied with --engine; no live probe"],
        }),
        "run": {
            "result_path": str(result_path),
            "schema": result.get("schema"),
            "config_digest": (result.get("run") or {}).get("config_digest"),
            "summary": result.get("summary"),
            "config": result.get("config"),
        },
        "attribution": summary,
        "attributions": [item.to_json() for item in attributions],
        "cross_check": {"available": False,
                        "reason": "offline analysis has no telemetry snapshots"},
        "telemetry": {"before": {}, "after": {}},
        "preflight": [],
        "warnings": warnings,
    }
    analysis_path = write_analysis(label or "analyze", analysis)
    analysis["analysis_path"] = str(analysis_path)
    print(render_markdown(analysis, result.get("samples") or []))
    return analysis
