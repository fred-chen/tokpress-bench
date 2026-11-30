"""kvpress command line."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from typing import Optional, Sequence

from . import __version__
from .adaptors import ADAPTORS
from .control import ACTION_HELP, SUPPORTED_ACTIONS, run_control
from .detect import DetectionError, detect
from .run import (analyze_result, empty_experiment, load_experiment, run_experiment, validate_experiment)

TOP_HELP = """usage: kvpress <command> [options]

Commands:
  detect    identify the engine behind an OpenAI-compatible endpoint
  run       detect, invoke tokspress, collect telemetry and report
            (--cache-layer places the run's KV in the host/storage tier)
  analyze   re-analyse a stored tokspress result without re-running
  control   engine actions (flush/pause/sleep; `control -h` lists effects)

Examples:
  ./kvpress detect --endpoint http://192.0.2.10:19000
  ./kvpress run --config experiments/sglang-19000.toml
  ./kvpress run --config experiments/sglang-19000.toml --cache-layer host --cache-verify
  ./kvpress analyze runs/tokpress-*.json --engine sglang
  ./kvpress control drop_cache --endpoint http://192.0.2.10:19000 --dry-run
"""


def _add_endpoint_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--endpoint", required=True,
                   help="OpenAI-compatible base URL, e.g. http://host:8000/v1")
    p.add_argument("--api-key", default="",
                   help="bearer token; otherwise TOKPRESS_API_KEY/OPENAI_API_KEY")
    p.add_argument("--insecure", action="store_true",
                   help="disable TLS certificate verification")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kvpress", add_help=False)
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("detect", help="identify the engine and capabilities")
    _add_endpoint_args(p)
    p.add_argument("--refresh", action="store_true",
                   help="ignore the 30-minute detection cache")
    p.add_argument("--json", action="store_true",
                   help="print the detection document as JSON")
    p.add_argument("--timeout", type=float, default=5.0,
                   help="per-probe timeout in seconds")

    p = sub.add_parser(
        "run", help="run one experiment end to end",
        description="Every experiment key can be given as a flag; flags "
                    "override the TOML. --config is optional when --endpoint "
                    "and --dataset are given.")
    p.add_argument("--config", default=None,
                   help="experiment TOML file; optional when all required "
                        "keys are on the command line")
    p.add_argument("--dry-run", action="store_true",
                   help="detect and print the tokspress command; send nothing")
    p.add_argument("--refresh", action="store_true",
                   help="force a fresh engine probe")
    p.add_argument("--verbose", action="store_true",
                   help="show detection/telemetry progress on stderr")

    target = p.add_argument_group("target ([target] in TOML)")
    target.add_argument("--endpoint", default=None,
                        help="OpenAI-compatible base URL")
    target.add_argument("--model", default=None, help="served model name")
    target.add_argument("--api-key", default=None, help="bearer token")
    target.add_argument("--timeout", type=float, default=None,
                        help="request timeout in seconds")
    target.add_argument("--insecure", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="disable TLS certificate verification")

    run = p.add_argument_group("run ([run] in TOML)")
    run.add_argument("--dataset", default=None, help="dataset .ids file")
    run.add_argument("--prompt-tokens", type=int, default=None,
                     help="prompt token ids per request")
    run.add_argument("--num-requests", type=int, default=None,
                     help="number of prompts in flight (>= 1, <= 128)")
    run.add_argument("--dataset-offset", type=int, default=None,
                     help="request i uses row offset+i; rows are never cycled")
    run.add_argument("--decode-tokens", type=int, default=None,
                     help="completion tokens per request (1 = prefill-only)")
    run.add_argument("--label", default=None,
                     help="label used in result and analysis file names")
    run.add_argument("--capture-raw", choices=("none", "first", "all"),
                     default=None, help="raw reply capture mode")
    run.add_argument("--cache-layer", choices=("device", "host", "storage"),
                     default=None,
                     help="after the run, place its KV in the given tier; "
                          "host squeezes it out of HBM with filler rows the "
                          "run did not send, storage drops device+host so "
                          "only L3 survives (default device = no-op)")
    run.add_argument("--cache-verify",
                     action=argparse.BooleanOptionalAction, default=None,
                     help="replay the warm prompts after placement and show "
                          "the landing tier. DESTRUCTIVE: every hit is "
                          "loaded back into HBM, so the next same-prompt "
                          "run measures HBM, not the placed tier. Default "
                          "off -- placement leaves the KV where it put it; "
                          "run the same prompt again to both verify and "
                          "measure the tier's benefit in one shot")
    run.add_argument("--cache-preflush",
                     action=argparse.BooleanOptionalAction, default=None,
                     help="drop_cache BEFORE the measured run when "
                          "--cache-layer host|storage is requested, so the "
                          "placement starts from an empty device+host (on by "
                          "default; the run is then reproducible regardless "
                          "of prior experiments' cache residue)")
    run.add_argument("--filler-chunk", type=int, default=None,
                     help="tokens per --cache-layer host filler request "
                          "(default 64000, capped by the model context)")
    run.add_argument("--request-extra", action="append", metavar="JSON",
                     default=None,
                     help="extra request-body JSON object; repeatable, "
                          "replaces [run].request_extra")
    run.add_argument("--verify-dataset",
                     action=argparse.BooleanOptionalAction, default=None,
                     help="re-hash the dataset payload before sending")

    telemetry = p.add_argument_group("telemetry ([telemetry] in TOML)")
    telemetry.add_argument("--metrics",
                           action=argparse.BooleanOptionalAction,
                           default=None, help="collect /metrics before/after")
    telemetry.add_argument("--server-info",
                           action=argparse.BooleanOptionalAction,
                           default=None,
                           help="collect /server_info before/after")

    p = sub.add_parser("analyze", help="re-analyse a stored result")
    p.add_argument("paths", nargs="+", help="tokpress result JSON file(s)")
    p.add_argument("--engine", choices=("sglang", "vllm"), default=None,
                   help="skip detection and analyse offline with this adaptor")
    p.add_argument("--refresh", action="store_true",
                   help="force a fresh engine probe when detecting")
    p.add_argument("--label", default="analyze",
                   help="label for the analysis output file")

    epilog = ["actions (engine support, effect):", ""]
    for action in SUPPORTED_ACTIONS:
        engines = [name for name, factory in ADAPTORS.items()
                   if action in factory().control_routes()]
        epilog.append("  %-14s %s" % (action, ", ".join(engines) or "-"))
        epilog.extend(textwrap.wrap(ACTION_HELP[action], width=86,
                                    initial_indent="      ",
                                    subsequent_indent="      "))
        epilog.append("")
    epilog += [
        "",
        "the engine is detected automatically and each adaptor maps an",
        "action to its own route; an action the detected engine does not",
        "support is rejected before any request is sent.",
        "use --dry-run to see the resolved engine and route.",
    ]
    p = sub.add_parser(
        "control",
        help="engine control actions (effects below)",
        description="Change inference-engine state; every call is audited.",
        epilog="\n".join(epilog),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("action",
                   choices=list(SUPPORTED_ACTIONS),
                   help="engine action; see the action list at the end of "
                        "this help page")
    _add_endpoint_args(p)
    p.add_argument("--dry-run", action="store_true",
                   help="print the engine/route that would be called; do nothing")
    p.add_argument("--include-storage", action="store_true",
                   help="drop_cache only: also clear an attached L3 storage "
                        "backend (SGLang HiCache); backend-wide, so use with "
                        "care on shared storage")
    p.add_argument("--refresh", action="store_true",
                   help="force a fresh engine probe")
    p.add_argument("--json", action="store_true",
                   help="print the audit document as JSON")
    return parser


def detect_main(args: argparse.Namespace) -> int:
    detection = detect(args.endpoint, api_key=args.api_key,
                       insecure=args.insecure, refresh=args.refresh,
                       timeout=args.timeout)
    if args.json:
        print(json.dumps(detection.to_json(), ensure_ascii=False, indent=2))
        return 0
    print("endpoint:  %s" % detection.endpoint)
    print("engine:    %s (%s)" % (detection.engine, detection.confidence))
    print("version:   %s" % (detection.version or "-"))
    print("models:    %s" % (", ".join(detection.models) or "-"))
    print("prefixes:  %s" % (", ".join(detection.metric_prefixes) or "-"))
    caps = detection.capabilities or {}
    print("capabilities:")
    for key in ("tier_breakdown", "cached_total", "telemetry", "control",
                "cache_layers", "spec_decode_signal"):
        value = caps.get(key)
        if isinstance(value, (list, tuple)):
            value = ", ".join(value) or "-"
        print("  %-18s %s" % (key + ":", value))
    print("evidence:")
    for line in detection.evidence:
        print("  - %s" % line)
    return 0


_RUN_OVERRIDES = {
    "dataset": "dataset",
    "prompt_tokens": "prompt_tokens",
    "num_requests": "num_requests",
    "dataset_offset": "dataset_offset",
    "decode_tokens": "decode_tokens",
    "label": "label",
    "capture_raw": "capture_raw",
    "request_extra": "request_extra",
    "verify_dataset": "verify_dataset",
    "cache_layer": "cache_layer",
    "cache_verify": "cache_verify",
    "cache_preflush": "cache_preflush",
    "filler_chunk": "filler_chunk",
}
_TARGET_OVERRIDES = {
    "endpoint": "endpoint",
    "model": "model",
    "api_key": "api_key",
    "timeout": "timeout",
    "insecure": "insecure",
}
_TELEMETRY_OVERRIDES = {"metrics": "metrics", "server_info": "server_info"}


def _apply_overrides(experiment: Dict[str, Any],
                     args: argparse.Namespace) -> None:
    for attr, key in _RUN_OVERRIDES.items():
        value = getattr(args, attr, None)
        if value is not None:
            experiment["run"][key] = value
    for attr, key in _TARGET_OVERRIDES.items():
        value = getattr(args, attr, None)
        if value is not None:
            experiment["target"][key] = value
    for attr, key in _TELEMETRY_OVERRIDES.items():
        value = getattr(args, attr, None)
        if value is not None:
            experiment["telemetry"][key] = value


def run_main(args: argparse.Namespace) -> int:
    experiment = (load_experiment(args.config) if args.config
                  else empty_experiment())
    _apply_overrides(experiment, args)
    validate_experiment(experiment, args.config or "--cli")
    run_experiment(experiment, dry_run=args.dry_run, refresh=args.refresh,
                   verbose=args.verbose)
    return 0


def analyze_main(args: argparse.Namespace) -> int:
    for path in args.paths:
        analyze_result(path, engine_override=args.engine,
                       refresh=args.refresh, label=args.label)
    return 0


def control_main(args: argparse.Namespace) -> int:
    audit = run_control(args.endpoint, args.action, api_key=args.api_key,
                        insecure=args.insecure, refresh=args.refresh,
                        dry_run=args.dry_run,
                        include_storage=args.include_storage)
    if args.json:
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    else:
        print("action:   %s" % audit["action"])
        print("engine:   %s" % audit["engine"])
        print("endpoint: %s" % audit["endpoint"])
        print("route:    %s" % audit["route"])
        if audit.get("storage_route"):
            print("storage:  %s" % audit["storage_route"])
        if audit.get("dry_run"):
            print("dry-run:  no request sent")
            return 0
        print("ok:       %s" % audit.get("ok"))
        if audit.get("storage") is not None:
            print("storage:  %s (HTTP %s)"
                  % (audit["storage"].get("route"),
                     audit["storage"].get("http_status")))
        if audit.get("error"):
            print("error:    %s" % audit["error"])
        print("audit:    %s" % audit["audit_path"])
    return 0 if audit.get("ok") else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(TOP_HELP)
        return 0
    if argv[0] in ("--version", "-V"):
        print("kvpress %s" % __version__)
        return 0
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        print(TOP_HELP)
        return 0
    try:
        if args.command == "detect":
            return detect_main(args)
        if args.command == "run":
            return run_main(args)
        if args.command == "analyze":
            return analyze_main(args)
        if args.command == "control":
            return control_main(args)
    except DetectionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except SystemExit:
        raise
    return 1
