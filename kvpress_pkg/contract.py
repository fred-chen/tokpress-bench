"""tokpress result contract helpers used by kvpress."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .adaptors.base import Adaptor


RESULT_SCHEMA = "tokpress.result/1"
SUPPORTED_ENGINES = ("sglang", "vllm")


def deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_result(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit("could not read result file %s: %s" % (path, exc))
    if not isinstance(data, dict):
        raise SystemExit("%s is not a tokspress result object" % path)
    if data.get("schema") != RESULT_SCHEMA:
        raise SystemExit(
            "%s has schema %r; this kvpress version only reads %r"
            % (path, data.get("schema"), RESULT_SCHEMA))
    return data


def resolve_engine(engine: str) -> str:
    if engine not in SUPPORTED_ENGINES:
        raise SystemExit("unsupported engine %r; supported: %s"
                         % (engine, ", ".join(SUPPORTED_ENGINES)))
    return engine


def request_extras_for(adaptor: Adaptor, detection: Any,
                       configured: Sequence[str]) -> Dict[str, Any]:
    """Adaptor extras first, then explicit experiment extras (deep-merged)."""
    merged: Dict[str, Any] = {}
    for item in configured:
        try:
            parsed = json.loads(item)
        except Exception as exc:
            raise SystemExit("request_extra is not valid JSON: %s (%s)"
                             % (item, exc))
        if not isinstance(parsed, dict):
            raise SystemExit("request_extra must be a JSON object: %s" % item)
        merged = deep_merge(merged, parsed)
    probe_view = {
        "server_info": detection.server_info,
        "metrics": detection.metrics,
        "version": detection.version,
        "owned_by": detection.owned_by,
        "request_api": detection.request_api,
        "metric_prefixes": {p: True for p in detection.metric_prefixes},
    }
    return deep_merge(adaptor.request_extras(probe_view), merged)


def tokspress_argv(run_cfg: Dict[str, Any], target: Dict[str, Any],
                   extras: Dict[str, Any]) -> List[str]:
    argv: List[str] = ["send"]
    argv += ["--dataset", str(run_cfg["dataset"])]
    argv += ["--endpoint", str(target["endpoint"])]
    if target.get("model"):
        argv += ["--model", str(target["model"])]
    if target.get("api_key"):
        argv += ["--api-key", str(target["api_key"])]
    if run_cfg.get("request_api") == "generate":
        argv += ["--api", "generate"]
    # stage-2 prompt prefixes: one --prefix-ids per ids file (a recorded
    # run's result JSON is the usual source); pure passthrough, the file
    # format is tokpress's business
    npt = int(run_cfg.get("new_prompt_tokens") or 0)
    if npt > 0:
        argv += ["--new-prompt-tokens", str(npt)]
    prefix_ids = run_cfg.get("prefix_ids") or None
    if prefix_ids:
        for path in (prefix_ids if isinstance(prefix_ids, (list, tuple))
                     else [prefix_ids]):
            argv += ["--prefix-ids", str(path)]
    roi = run_cfg.get("record_output_ids")
    if roi:
        # True = flag only; a string = flag + exact target file (= binds)
        argv += ["--record-output-ids"
                 + ("=" + str(roi) if not isinstance(roi, bool) else "")]
    if run_cfg.get("order"):
        argv += ["--order", str(run_cfg["order"])]
    for key, flag in (("prompt_tokens", "--prompt-tokens"),
                      ("num_requests", "--num-requests"),
                      ("decode_tokens", "--decode-tokens"),
                      ("label", "--label"),
                      ("capture_raw", "--capture-raw")):
        if run_cfg.get(key) is not None:
            argv += [flag, str(run_cfg[key])]
    if run_cfg.get("dataset_offset") is not None:
        argv += ["--dataset-offset", str(run_cfg["dataset_offset"])]
    if run_cfg.get("verify_dataset", False):
        argv += ["--verify-dataset"]
    else:
        argv += ["--no-verify-dataset"]
    if target.get("timeout") is not None:
        argv += ["--timeout", str(target["timeout"])]
    if target.get("insecure"):
        argv += ["--insecure"]
    if run_cfg.get("verbose"):
        argv += ["--verbose"]
    if extras:
        argv += ["--request-extra",
                 json.dumps(extras, ensure_ascii=False, sort_keys=True)]
    return argv
