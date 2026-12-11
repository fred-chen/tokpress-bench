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
from .mooncake import BenchError
from .detect import DetectionError, detect, load_detection
from .sampling import guarantees, recommend, review
from .run import (analyze_result, empty_experiment, load_experiment, run_experiment, validate_experiment)

TOP_HELP = """usage: kvpress <command> [options]

Commands:
  detect    identify the engine behind an OpenAI-compatible endpoint
  run       detect, invoke tokspress, collect telemetry and report
            (--cache-layer places the run's KV in the host/storage tier)
  analyze   re-analyse a stored tokspress result without re-running
  control   engine actions (flush/pause/sleep; `control -h` lists effects)
  mooncake  bench|purge the mooncake cluster directly, bypassing the
            inference stack (the engine endpoint is used only to locate
            the master; ports are parsed from the deployment, not fixed)

Examples:
  ./kvpress detect --endpoint http://192.0.2.10:19000
  ./kvpress run --config experiments/sglang-19000.toml
  ./kvpress run --config experiments/sglang-19000.toml --cache-layer host
  ./kvpress analyze runs/tokpress-*.json --engine sglang
  ./kvpress control drop_cache --endpoint http://192.0.2.10:19000 --dry-run
  ./kvpress mooncake bench --endpoint http://ai4090:30000/v1 --objects 512
  ./kvpress mooncake purge --endpoint http://ai4090:30000/v1 --yes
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
    p.add_argument("--json", action="store_true",
                   help="print the detection document as JSON")
    p.add_argument("--timeout", type=float, default=5.0,
                   help="per-probe timeout in seconds")
    p.add_argument("--from-analysis", dest="from_analysis", default=None,
                   metavar="JSON",
                   help="replay the detection block of an analysis JSON "
                        "written by an earlier probe instead of contacting "
                        "the engine (no network at all)")
    p.add_argument("--prompt-tokens", dest="prompt_tokens", type=int,
                   default=None, metavar="M",
                   help="initial prompt length of the workload you plan to "
                        "sweep; with it, detect also computes a recommended "
                        "concurrency ladder for the reported cache tiers")
    p.add_argument("--decode-tokens", dest="decode_tokens", type=int,
                   default=None, metavar="N",
                   help="generated tokens per round (required together "
                        "with --prompt-tokens)")
    p.add_argument("--turns", type=int, default=1, metavar="K",
                   help="conversation rounds; the LAST round's footprint "
                        "sizes the ladder (default 1)")
    p.add_argument("--new-prompt-tokens", dest="new_prompt_tokens",
                   type=int, default=0, metavar="L",
                   help="fresh user tokens appended after each round's "
                        "answer (three-segment model, default 0)")
    p.add_argument("--safety", type=float, default=0.9,
                   help="capacity derating factor for the saturation maths "
                        "(default 0.9)")
    p.add_argument("--max-concurrency", dest="max_concurrency", type=int,
                   default=512,
                   help="drop recommended points above this concurrency "
                        "(default 512)")
    p.add_argument("--concurrency", type=str, default=None, metavar="LIST",
                   help="comma-separated concurrency points you plan to "
                        "run; with a geometry given, detect grades that "
                        "ladder against the same guarantees its "
                        "recommendation enforces")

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
                     help="number of prompts in flight (>= 1; bounded by the dataset's row count)")
    run.add_argument("--dataset-offset", type=int, default=None,
                     help="request i uses row offset+i; rows are never cycled")
    run.add_argument("--decode-tokens", type=int, default=None,
                     help="completion tokens per request (1 = prefill-only)")
    run.add_argument("--label", default=None,
                     help="label used in result and analysis file names")
    run.add_argument("--capture-raw", choices=("none", "first", "all"),
                     default=None, help="raw reply capture mode")
    run.add_argument("--record-output-ids", nargs="?", const=True,
                     default=None, metavar="IDSFILE",
                     help="forward tokpress --record-output-ids: archive the "
                          "ids the engine generates for every sample (the "
                          "material --prefix-ids later replays; needs the "
                          "sglang dialect).  With =IDSFILE also write the "
                          "{row: ids} map to that exact path")
    run.add_argument("--new-prompt-tokens", dest="new_prompt_tokens",
                     type=int, default=0, metavar="L",
                     help="forward tokpress --new-prompt-tokens: L fresh "
                          "dataset tokens interleaved between the prefix "
                          "stages (0 = two-stage prompt, unchanged)")
    run.add_argument("--prefix-ids", dest="prefix_ids",
                     action="append", default=None, metavar="IDSFILE",
                     help="forward tokpress --prefix-ids: a file of token ids "
                          "appended to each request's dataset slice (stage 2 "
                          "of the prompt); repeatable, later files override")
    run.add_argument("--order", choices=("asc", "desc"), default=None,
                     help="forward tokpress --order: desc dispatches dataset "
                          "rows high-to-low, so a replay wave collects the "
                          "rows an earlier wave warmed LAST (the resident "
                          "tail) before recomputes evict them")
    run.add_argument("--cache-layer", choices=("device", "host", "storage"),
                     default=None,
                     help="after the run, place its KV in the given tier; "
                          "host squeezes it out of HBM with filler rows the "
                          "run did not send, storage keeps only the L3 copy "
                          "(drop for write_through, squeeze+drop for "
                          "write_back); default device = no-op")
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
    p.add_argument("--label", default="analyze",
                   help="label for the analysis output file")

    mcp = sub.add_parser(
        "mooncake",
        help="direct mooncake access (bench / purge), engine stack bypassed",
        description="Locate the mooncake cluster behind --endpoint via the "
                    "engine's exposed config (SGLang: hicache storage extra "
                    "config; vLLM best-effort), then talk to mooncake "
                    "natively: the wheel client for the data plane, the "
                    "master HTTP admin API for monitoring and purge.")
    mcsub = mcp.add_subparsers(dest="mc_command")

    mb = mcsub.add_parser(
        "bench", help="put/get/exist throughput, latency and bandwidth "
                      "against the store, with master counters around it")
    _add_endpoint_args(mb)
    mb.add_argument("--label", default="bench", help="run label")
    mb.add_argument("--objects", type=int, default=256,
                    help="objects per phase; --seconds: seed-pool size for "
                         "timed readers; reader-only runs (no put phase): "
                         "number of EXISTING keys to sample from the "
                         "cluster and read")
    mb.add_argument("--value-size", default="1mb", metavar="SIZE",
                    help="object size, e.g. 4096 / 64kb / 1mb (default 1mb)")
    mb.add_argument("--concurrency", type=int, default=4,
                    help="client threads (default 4)")
    mb.add_argument("--phases", default="put,get",
                    help="comma list over put,get,exist plus batch phases; "
                         "both spellings accepted (put_batch|batch_put, "
                         "get_batch|batch_get, batch_is_exist) -- default "
                         "put,get; batch phases need the native wheel "
                         "transport")
    mb.add_argument("--batch-size", type=int, default=32,
                    help="items per batch_* call for batch phases "
                         "(default 32)")
    mb.add_argument("--seconds", type=float, default=0.0,
                    help="run each phase for N seconds instead of a fixed "
                         "--objects count; writers recycle keys (constant "
                         "footprint) and readers cycle a seeded pool of "
                         "--objects keys; sustained load, bounded size")
    mb.add_argument("--warmup", type=float, default=0.1,
                    help="fraction of each phase's samples dropped from "
                         "latency stats (default 0.1)")
    mb.add_argument("--keep-keys", action="store_true",
                    help="leave bench objects in the store (default: remove)")
    mb.add_argument("--transport", choices=("auto", "native", "rest"),
                    default="auto",
                    help="data-plane channel: auto = native wheel when "
                         "importable, else fall back to a reachable store "
                         "REST service; native / rest force one")
    mb.add_argument("--rest-url", default=None, metavar="URL",
                    help="store REST service base URL (default: probe "
                         "http://<engine|master host>:<--rest-port>)")
    mb.add_argument("--rest-port", type=int, default=8080,
                    help="port for REST auto-discovery (default 8080)")
    mb.add_argument("--segment-size", default="1gb", metavar="SIZE",
                    help="segment the bench client mounts (default 1gb; "
                         "0 = pure client, no mounted segment)")
    mb.add_argument("--replica-num", type=int, default=None,
                    help="DRAM replicas per put (default: mirror the "
                         "engine's hicache extra-config replica_num)")
    mb.add_argument("--nof-replica-num", type=int, default=None,
                    help="NVMe-oF replicas per put (default: mirror the "
                         "engine's nof_replica_num; setting only this "
                         "implies --replica-num 0 -- the engine's "
                         "nof-only placement)")
    mb.add_argument("--dfs-replica-num", type=int, default=None,
                    help="DFS replicas per put (default: mirror the "
                         "engine's dfs_replica_num; setting only this "
                         "implies --replica-num 0)")
    mb.add_argument("--protocol", default=None, metavar="tcp|rdma",
                    help="override the transport protocol parsed from "
                         "the engine config")
    mb.add_argument("--rdma-device", default=None, metavar="NAME",
                    help="override the RDMA device parsed from the "
                         "engine config (e.g. mlx5_4)")
    mb.add_argument("--master", default=None, metavar="HOST[:PORT]",
                    help="override the parsed master rpc address")
    mb.add_argument("--metrics-port", type=int, default=None,
                    help="override the parsed admin/metrics port")
    mb.add_argument("--allow-remote", action="store_true",
                    help="skip the same-node precondition (bench from a "
                         "host other than the mooncake master/engine node)")
    mb.add_argument("--json", action="store_true",
                    help="print the result document as JSON instead of MD")
    mb.add_argument("--verbose", action="store_true",
                    help="progress on stderr")

    mp = mcsub.add_parser(
        "purge", help="remove ALL keys/values incl. SSD-offloaded files "
                      "(destructive; needs --yes)")
    _add_endpoint_args(mp)
    mp.add_argument("--yes", action="store_true",
                    help="actually perform the removal; without it the "
                         "command only prints the plan")
    mp.add_argument("--dry-run", action="store_true",
                    help="print what would be called; no request sent")
    mp.add_argument("--tenant-id", default=None,
                    help="restrict removal to one tenant (default: all)")
    mp.add_argument("--timeout", type=float, default=60.0,
                    help="seconds to wait for the key count to reach 0")
    mp.add_argument("--master", default=None, metavar="HOST[:PORT]",
                    help="override the parsed master rpc address")
    mp.add_argument("--metrics-port", type=int, default=None,
                    help="override the parsed admin/metrics port")
    mp.add_argument("--allow-remote", action="store_true",
                    help="skip the same-node precondition (purge from a "
                         "host other than the mooncake master node)")
    mp.add_argument("--json", action="store_true",
                    help="print the audit document as JSON")
    mp.add_argument("--verbose", action="store_true",
                    help="progress on stderr")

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
    p.add_argument("--json", action="store_true",
                   help="print the audit document as JSON")
    return parser


def detect_main(args: argparse.Namespace) -> int:
    detection = (load_detection(args.from_analysis, args.endpoint)
                 if getattr(args, "from_analysis", None)
                 else detect(args.endpoint, api_key=args.api_key,
                             insecure=args.insecure, timeout=args.timeout))
    rec = None
    if args.prompt_tokens is not None:
        if not args.decode_tokens or args.decode_tokens < 1 \
                or args.prompt_tokens < 1:
            print("detect: --prompt-tokens needs a positive --decode-tokens",
                  file=sys.stderr)
            return 2
        rec = recommend(detection.cache or {}, args.prompt_tokens,
                        args.decode_tokens, turns=args.turns,
                        new_prompt=args.new_prompt_tokens,
                        safety=args.safety, cap=args.max_concurrency)
    if rec is not None and getattr(args, "concurrency", None):
        try:
            planned = [int(x) for x in str(args.concurrency).split(",")
                       if str(x).strip()]
        except ValueError:
            print("detect: --concurrency wants comma-separated integers",
                  file=sys.stderr)
            return 2
        rec["review"] = {"concurrency": sorted(planned),
                         "findings": review(planned, rec),
                         "guarantees": guarantees(planned, rec)}
    elif getattr(args, "concurrency", None):
        print("detect: --concurrency grading needs a geometry "
              "(--prompt-tokens/--decode-tokens)", file=sys.stderr)
        return 2
    if args.json:
        doc = detection.to_json()
        if rec:
            doc["recommend"] = rec
        print(json.dumps(doc, ensure_ascii=False, indent=2))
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
    cache = detection.cache or {}
    print("cache tiers:")

    def _tok(value):
        return "{:,}".format(int(value)) if isinstance(
            value, (int, float)) else "--"

    extras = []
    if cache.get("device_used_tokens") is not None:
        extras.append("used %s" % _tok(cache["device_used_tokens"]))
    if cache.get("device_free_tokens") is not None:
        extras.append("free %s" % _tok(cache["device_free_tokens"]))
    print("  device  %s tok%s" % (_tok(cache.get("device_tokens")),
                                  ("  [" + ", ".join(extras) + "]")
                                  if extras else ""))
    host_bits = []
    if cache.get("host_used_tokens") is not None:
        host_bits.append("used %s" % _tok(cache["host_used_tokens"]))
    if cache.get("hicache_ratio"):
        host_bits.append("hicache_ratio %s" % cache["hicache_ratio"])
    if cache.get("hicache_size_gib"):
        host_bits.append("hicache_size %s GiB" % cache["hicache_size_gib"])
    if cache.get("write_policy"):
        host_bits.append(cache["write_policy"])
    if cache.get("host_tokens") is not None:
        print("  host    %s tok%s" % (_tok(cache["host_tokens"]),
                                      ("  [" + ", ".join(host_bits) + "]")
                                      if host_bits else ""))
    else:
        print("  host    --  no L2 pool reported "
              "(enable_hierarchical_cache=%s)"
              % str(bool(cache.get("hierarchical_cache"))).lower())
    backend = cache.get("storage_backend")
    if backend:
        print("  storage %s  attached  %s" % (
            backend,
            _tok(cache["storage_total_tokens"]) + " tok reported"
            if cache.get("storage_total_tokens") is not None else
            "no total reported (bounded by the backend's own config)"))
        for key, value in (cache.get("storage_config") or {}).items():
            print("          %-24s %s" % (key, value))
    else:
        print("  storage --  no storage backend attached")
    if cache.get("page_size") or cache.get("chunked_prefill_size"):
        print("  match   page_size %s, chunked_prefill_size %s (a prefix hit "
              "covers chunk*(ceil(aligned/chunk)-1) tok)"
              % (cache.get("page_size"), cache.get("chunked_prefill_size")))
    print("evidence:")
    for line in detection.evidence:
        print("  - %s" % line)
    if rec is None:
        print("tip: --prompt-tokens M --decode-tokens N [--turns K "
              "--new-prompt-tokens L] adds a recommended concurrency ladder")
        return 0
    g = rec["geometry"]
    print("recommended concurrency ladder "
          "(for --concurrency of the capacity sweep):")
    print("  footprint  %s tok/conversation  (M=%d N=%d K=%d L=%d, safety"
          " %g)" % ("{:,}".format(rec["footprint_tokens"]), g["prompt"],
                    g["decode"], g["turns"], g["new_prompt_tokens"],
                    rec["safety"]))
    print("  saturation %s" % "  ".join(
        "%s K=%s" % (t, rec["saturation"][t] if rec["saturation"][t]
                     is not None else "--")
        for t in ("device", "host", "storage")))
    def _iv(t):
        iv = rec["benefit_intervals"][t]
        if not iv:
            return "--"
        return "%d-%d" % tuple(iv) if iv[1] is not None \
            else "%d-inf" % iv[0]
    print("  benefit    %s" % "  ".join(
        "%s:%s" % (t, _iv(t))
        for t in ("device", "host", "storage")))
    print("  points     %s" % ",".join(str(p) for p in rec["concurrency"]))
    rv = rec.get("review")
    if rv:
        if not rv["findings"]:
            gsum = "; ".join(
                "%s band %d-%d: %d inside, %d/%d around knee %d%s"
                % (r["tier"], r["band"][0], r["band"][1], len(r["inside"]),
                   r["bracket"][0], r["bracket"][1], r["band"][1],
                   ", tail %d past last knee" % r["tail"]
                   if "tail" in r else "")
                for r in (rv.get("guarantees") or []))
            print("  review     %s satisfies the same guarantees%s"
                  % (",".join(str(p) for p in rv["concurrency"]),
                     " (%s)" % gsum if gsum else ""))
        else:
            print("  review     %s:" % ",".join(str(p)
                                                for p in rv["concurrency"]))
            for f in rv["findings"]:
                if f["kind"] == "interval":
                    print("             %s band %d-%d holds %d point(s), "
                          "want >=%d" % (f["tier"], f["lo"], f["hi"],
                                         f["have"], f["need"]))
                elif f["kind"] == "below":
                    print("             %s knee %d: no sample below"
                          % (f["tier"], f["knee"]))
                elif f["kind"] == "above":
                    print("             %s knee %d: no sample above"
                          % (f["tier"], f["knee"]))
                else:
                    print("             %s knee %d: only %d tail probe(s) "
                          "past it, want >=%d"
                          % (f["tier"], f["knee"], f["have"], f["need"]))
    for note in rec["notes"]:
        print("  note:      %s" % note)
    return 0


_RUN_OVERRIDES = {
    "dataset": "dataset",
    "prompt_tokens": "prompt_tokens",
    "num_requests": "num_requests",
    "dataset_offset": "dataset_offset",
    "decode_tokens": "decode_tokens",
    "label": "label",
    "capture_raw": "capture_raw",
    "new_prompt_tokens": "new_prompt_tokens",
    "prefix_ids": "prefix_ids",
    "record_output_ids": "record_output_ids",
    "order": "order",
    "request_extra": "request_extra",
    "verify_dataset": "verify_dataset",
    "cache_layer": "cache_layer",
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
    run_experiment(experiment, dry_run=args.dry_run,
                   verbose=args.verbose)
    return 0


def analyze_main(args: argparse.Namespace) -> int:
    for path in args.paths:
        analyze_result(path, engine_override=args.engine,
                       label=args.label)
    return 0


def control_main(args: argparse.Namespace) -> int:
    audit = run_control(args.endpoint, args.action, api_key=args.api_key,
                        insecure=args.insecure,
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
        if audit.get("storage_skipped"):
            print("storage:  skipped -- %s" % audit["storage_skipped"])
        if audit.get("skipped"):
            print("skipped:  %s" % audit["skipped"])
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


def mooncake_bench_main(args: argparse.Namespace) -> int:
    from .mooncake import BenchConfig, run_bench
    phases = tuple(x.strip() for x in args.phases.split(",") if x.strip())
    from .mooncake import ALL_PHASES, normalize_phase
    phases = tuple(normalize_phase(x) for x in phases)
    bad = [x for x in phases if x not in ALL_PHASES]
    if bad or not phases:
        raise SystemExit("--phases: unknown %s (allowed: %s; aliases "
                         "batch_put/batch_get also accepted)"
                         % (",".join(bad or phases or ["<empty>"]),
                            ",".join(ALL_PHASES)))
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.concurrency < 1 or args.objects < 1:
        raise SystemExit("--concurrency and --objects must be >= 1")
    from .mooncake import parse_size
    cfg = BenchConfig(
        objects=args.objects,
        value_bytes=parse_size(args.value_size),
        concurrency=args.concurrency,
        phases=phases,
        seconds=args.seconds,
        warmup_ratio=args.warmup,
        keep_keys=args.keep_keys,
        segment_bytes=parse_size(args.segment_size, default=0),
        label=args.label,
        transport=args.transport,
        rest_url=args.rest_url,
        rest_port=args.rest_port,
        batch_size=args.batch_size,
        replica_num=args.replica_num,
        nof_replica_num=args.nof_replica_num,
        dfs_replica_num=args.dfs_replica_num,
        protocol=args.protocol,
        rdma_device=args.rdma_device,
    )
    return run_bench(args.endpoint, cfg, api_key=args.api_key,
                     insecure=args.insecure,
                     master=args.master, metrics_port=args.metrics_port,
                     as_json=args.json, verbose=args.verbose,
                     allow_remote=args.allow_remote)


def mooncake_purge_main(args: argparse.Namespace) -> int:
    from .mooncake import run_purge
    return run_purge(args.endpoint, yes=args.yes, dry_run=args.dry_run,
                     tenant_id=args.tenant_id, api_key=args.api_key,
                     insecure=args.insecure,
                     master=args.master, metrics_port=args.metrics_port,
                     timeout=args.timeout, as_json=args.json,
                     verbose=args.verbose,
                     allow_remote=args.allow_remote)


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
        if args.command == "mooncake":
            if args.mc_command == "bench":
                return mooncake_bench_main(args)
            if args.mc_command == "purge":
                return mooncake_purge_main(args)
            mcp_note = build_parser()   # no sub-command chosen
            mcp_note.parse_args(["mooncake", "-h"])
            return 0
    except DetectionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except BenchError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except SystemExit:
        raise
    return 1
