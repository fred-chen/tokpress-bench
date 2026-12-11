"""End-to-end: kvpress detects the engine, runs tokspress, writes analysis."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tests.conftest import ROOT

KVPRESS = ROOT / "kvpress"


def experiment(path: Path, dataset: Path, endpoint: str, label: str,
               prompt_tokens: int = 32) -> Path:
    path.write_text("""
[run]
label = "%s"
dataset = "%s"
prompt_tokens = %d
num_requests = 1
verify_dataset = false

[target]
endpoint = "%s"
model = "mock"

[telemetry]
metrics = true
""" % (label, dataset, prompt_tokens, endpoint))
    return path


def run_kvpress(workdir: Path, *args):
    return subprocess.run([str(KVPRESS), *args], cwd=str(workdir),
                          capture_output=True, text=True)


def test_sglang_end_to_end(workdir, dataset, sglang_server):
    config = experiment(workdir / "exp.toml", dataset, sglang_server.endpoint,
                        "e2e-sglang")
    proc = run_kvpress(workdir, "run", "--config", str(config))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    analysis_files = sorted(workdir.glob("runs/kvpress-e2e-sglang-*.analysis.json"))
    assert analysis_files, proc.stdout
    analysis = json.loads(analysis_files[-1].read_text())
    for head in ("#### 1. 吞吐分析", "#### 2. TTFT 时延分析",
                 "#### 3. 请求完成时间分析", "#### 4. 命中率分析"):
        assert head in proc.stdout, proc.stdout
    assert "total/avg" in proc.stdout       # per-request summary rows
    assert "prefill tok/s" in proc.stdout
    assert "decode tok/s" in proc.stdout
    # the full tokspress report and kvpress details stay in the files
    assert "### tokpress run report" not in proc.stdout
    assert "Telemetry" not in proc.stdout
    assert "Evidence" not in proc.stdout
    assert analysis["detection"]["engine"] == "sglang"
    assert analysis["detection"]["capabilities"]["tier_breakdown"] == "full"
    assert analysis["run"]["summary"]["prompt_tokens_exact_all_ok"] is True
    assert analysis["attribution"]["requests"] == 1
    assert analysis["cross_check"]["available"] is True


def test_run_without_label_uses_default(workdir, dataset, sglang_server):
    path = workdir / "exp.toml"
    path.write_text("""
[run]
dataset = "%s"
prompt_tokens = 32
num_requests = 1
verify_dataset = false

[target]
endpoint = "%s"
model = "mock"

[telemetry]
metrics = true
""" % (dataset, sglang_server.endpoint))
    proc = run_kvpress(workdir, "run", "--config", str(path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # default label "run" must match on BOTH sides: tokpress result and
    # the kvpress analysis written next to it
    assert list(workdir.glob("runs/tokpress-run-*.json")), proc.stdout
    assert list(workdir.glob("runs/kvpress-run-*.analysis.json")), proc.stdout


def test_decode_report_four_blocks(workdir, dataset, sglang_server):
    config = experiment(workdir / "exp.toml", dataset, sglang_server.endpoint,
                        "e2e-decode")
    proc = run_kvpress(workdir, "run", "--config", str(config),
                       "--decode-tokens", "4")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for head in ("#### 1. 吞吐分析", "#### 2. TTFT 时延分析",
                 "#### 3. 请求完成时间分析", "#### 4. 命中率分析"):
        assert head in proc.stdout, proc.stdout
    assert "总完成时间（wall" in proc.stdout
    assert "p75" in proc.stdout            # P50/P75/P95/P99 统计行
    assert "total/avg" in proc.stdout
    assert "prefill tok/s" in proc.stdout
    assert "decode tok/s" in proc.stdout
    analysis_files = sorted(workdir.glob("runs/kvpress-e2e-decode-*.analysis.json"))
    analysis = json.loads(analysis_files[-1].read_text())
    summary = analysis["run"]["summary"]
    assert summary["tpot_ms"]["n"] == 1
    assert summary["output_tokens_per_s"]["mean"] > 0
    assert summary["ttft_ms"]["p75"] is not None
    assert summary["total_tokens_per_s"] > 0
    assert summary["request_prefill_tokens_per_s"]["n"] == 1
    assert summary["request_total_tokens_per_s"]["n"] == 1


def test_report_four_blocks_render():
    """The console report is exactly the four user-specified blocks, with
    P50/P75/P95/P99 stats (p90 stays JSON-only)."""
    from kvpress_pkg.report import render_markdown

    md = render_markdown({
        "detection": {},
        "run": {"summary": {
            "ok": 2, "failed": 0, "requests": 2, "wall_s": 3.5,
            "total_tokens_per_s": 900.0, "prefill_tokens_per_s": 800.0,
            "completion_tokens_per_s": 100.0,
            "ttft_ms": {"n": 2, "mean": 10.0, "p50": 9.0, "p75": 11.0,
                        "p95": 12.0, "p99": 13.0, "min": 8.0, "max": 12.0},
            "latency_ms": {"n": 2, "mean": 30.0, "p50": 29.0, "p75": 31.0,
                           "p95": 32.0, "p99": 33.0, "min": 28.0,
                           "max": 32.0},
            "cache_hit_token_rate": 0.25, "cached_tokens_total": 100,
            "prompt_tokens_total": 400,
            "cache_hit_rate": {"n": 2, "mean": 0.25, "p50": 0.25,
                               "p75": 0.3, "p95": 0.4, "p99": 0.5,
                               "min": 0.2, "max": 0.3},
        }},
    })
    for head in ("#### 1. 吞吐分析", "#### 2. TTFT 时延分析",
                 "#### 3. 请求完成时间分析", "#### 4. 命中率分析"):
        assert head in md
    assert "总完成时间（wall，首请求发出 → 末请求完成）：3.5 s" in md
    assert "总命中率（按 token 加权）：25.00%（cached 100 / prompt 400 tok）" in md

    def cells(line_start):
        row = [ln for ln in md.splitlines()
               if ln.startswith("| " + line_start)][0]
        return [c.strip() for c in row.split("|")[1:-1]]

    assert cells("TTFT (ms)")[1:] == ["2", "10", "9", "11", "12", "13",
                                      "8", "12"]
    assert cells("完成时间 (ms)")[1:] == ["2", "30", "29", "31", "32", "33",
                                           "28", "32"]
    assert cells("命中率 (%)")[1:] == ["2", "25", "25", "30", "40", "50",
                                        "20", "30"]
    assert "p90" not in md


def test_warnings_printed_inline():
    from kvpress_pkg.report import render_markdown

    md = render_markdown({
        "detection": {}, "run": {"summary": {}},
        "warnings": ["something looked off"],
    })
    assert "#### Warnings" in md
    assert "- something looked off" in md
    assert "details in analysis.json" not in md


def test_vllm_end_to_end(workdir, dataset, vllm_server):
    config = experiment(workdir / "exp.toml", dataset, vllm_server.endpoint,
                        "e2e-vllm")
    proc = run_kvpress(workdir, "run", "--config", str(config))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    analysis_files = sorted(workdir.glob("runs/kvpress-e2e-vllm-*.analysis.json"))
    analysis = json.loads(analysis_files[-1].read_text())
    assert analysis["detection"]["engine"] == "vllm"
    assert analysis["attribution"]["tier_counts"] == {"unavailable": 1}
    aggregate = analysis["aggregate_cache"]
    assert aggregate["prefix_cache_queries_delta"] == 32


def test_control_runs_directly(workdir, sglang_server):
    proc = run_kvpress(workdir, "control", "drop_cache",
                       "--endpoint", sglang_server.endpoint)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok:       True" in proc.stdout
    assert list(workdir.glob("runs/control-drop_cache-*.json"))


def test_control_dry_run_maps_to_engine_route(workdir, sglang_server,
                                              vllm_server):
    proc = run_kvpress(workdir, "control", "drop_cache",
                       "--endpoint", sglang_server.endpoint, "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "engine:   sglang" in proc.stdout
    assert "route:    /flush_cache" in proc.stdout
    assert not list(workdir.glob("runs/control-*.json"))

    proc = run_kvpress(workdir, "control", "drop_cache",
                       "--endpoint", vllm_server.endpoint, "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "engine:   vllm" in proc.stdout
    assert "route:    /reset_prefix_cache" in proc.stdout


def test_control_rejects_unsupported_action(workdir, sglang_server):
    proc = run_kvpress(workdir, "control", "sleep",
                       "--endpoint", sglang_server.endpoint, "--dry-run")
    assert proc.returncode != 0
    assert "does not support" in (proc.stdout + proc.stderr)


def test_dataset_offset_and_label_override(workdir, dataset, sglang_server):
    config = experiment(workdir / "exp.toml", dataset, sglang_server.endpoint,
                        "base-label")
    proc = run_kvpress(workdir, "run", "--config", str(config), "--dry-run",
                       "--dataset-offset", "3", "--label", "sweep-03")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--dataset-offset 3" in proc.stdout
    assert "--label sweep-03" in proc.stdout

    proc = run_kvpress(workdir, "run", "--config", str(config), "--dry-run",
                       "--num-requests", "4")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--num-requests 4" in proc.stdout

    proc = run_kvpress(workdir, "run", "--config", str(config), "--dry-run",
                       "--num-requests", "0")
    assert proc.returncode != 0
    assert "num_requests must be an integer >= 1" in (proc.stdout + proc.stderr)


def test_control_help_lists_effects(workdir):
    proc = run_kvpress(workdir, "control", "-h")
    assert proc.returncode == 0
    for action in ("drop_cache", "pause", "resume", "sleep", "wake"):
        assert action in proc.stdout
    assert "sglang, vllm" in proc.stdout
    # engine-native route names stay hidden behind the adaptor
    assert "flush_cache" not in proc.stdout
    assert "reset_prefix_cache" not in proc.stdout


def test_control_include_storage(workdir, sglang_server, vllm_server):
    proc = run_kvpress(workdir, "control", "drop_cache",
                       "--endpoint", sglang_server.endpoint, "--dry-run",
                       "--include-storage")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "storage:  /hicache/storage-backend/clear" in proc.stdout

    proc = run_kvpress(workdir, "control", "drop_cache",
                       "--endpoint", sglang_server.endpoint,
                       "--include-storage")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok:       True" in proc.stdout
    audits = sorted(workdir.glob("runs/control-drop_cache-*.json"))
    audit = json.loads(audits[-1].read_text())
    assert audit["storage"]["ok"] is True

    proc = run_kvpress(workdir, "control", "drop_cache",
                       "--endpoint", vllm_server.endpoint, "--dry-run",
                       "--include-storage")
    assert proc.returncode != 0
    assert "no storage-backend clear route" in (proc.stdout + proc.stderr)


def test_run_from_cli_without_config(workdir, dataset, sglang_server):
    proc = run_kvpress(workdir, "run", "--endpoint", sglang_server.endpoint,
                       "--dataset", str(dataset), "--prompt-tokens", "32",
                       "--num-requests", "2", "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--dataset %s" % dataset in proc.stdout
    assert "--prompt-tokens 32" in proc.stdout
    assert "--num-requests 2" in proc.stdout


def test_cli_overrides_config(workdir, dataset, sglang_server):
    config = experiment(workdir / "exp.toml", dataset, sglang_server.endpoint,
                        "base")
    proc = run_kvpress(workdir, "run", "--config", str(config), "--dry-run",
                       "--prompt-tokens", "48", "--decode-tokens", "3",
                       "--decode-tokens", "3", "--capture-raw", "none",
                       "--verify-dataset", "--dataset-offset", "2")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--prompt-tokens 48" in proc.stdout
    assert "--decode-tokens 3" in proc.stdout
    assert "--decode-tokens 3" in proc.stdout
    assert "--capture-raw none" in proc.stdout
    assert "--verify-dataset" in proc.stdout
    assert "--no-verify-dataset" not in proc.stdout
    assert "--dataset-offset 2" in proc.stdout


def test_verify_dataset_off_by_default(workdir, dataset, sglang_server):
    # config without verify_dataset, no CLI flag: integrity checking is
    # opt-in (the filename digest already pins the content)
    path = workdir / "exp.toml"
    path.write_text("""
[run]
label = "noverify"
dataset = "%s"
prompt_tokens = 32
num_requests = 1

[target]
endpoint = "%s"
model = "mock"

[telemetry]
metrics = true
""" % (dataset, sglang_server.endpoint))
    proc = run_kvpress(workdir, "run", "--config", str(path), "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "--no-verify-dataset" in proc.stdout
    assert "--verify-dataset" not in proc.stdout.replace("--no-verify-dataset",
                                                         "")


def test_prompt_tokens_must_be_positive(workdir, dataset, sglang_server):
    config = experiment(workdir / "exp.toml", dataset, sglang_server.endpoint,
                        "base")
    proc = run_kvpress(workdir, "run", "--config", str(config), "--dry-run",
                       "--prompt-tokens", "0")
    assert proc.returncode != 0
    assert "prompt_tokens must be an integer >= 1" in (proc.stdout + proc.stderr)


def test_control_clear_storage_only_touches_l3(workdir, sglang_server,
                                               vllm_server):
    """The tier experiment's device / device+host lines need L3 emptied in
    front of their waves WITHOUT losing the device and host copies, so
    `clear_storage` posts only the storage-backend route -- unlike
    `drop_cache --include-storage`, which flushes the tree first."""
    proc = run_kvpress(workdir, "control", "clear_storage",
                       "--endpoint", sglang_server.endpoint, "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "route:    /hicache/storage-backend/clear" in proc.stdout

    proc = run_kvpress(workdir, "control", "clear_storage",
                       "--endpoint", sglang_server.endpoint)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    audits = sorted(workdir.glob("runs/control-clear_storage-*.json"))
    audit = json.loads(audits[-1].read_text())
    assert audit["route"] == "/hicache/storage-backend/clear"
    assert audit["ok"] is True
    # no separate storage phase: the storage backend WAS the target
    assert "storage" not in audit

    proc = run_kvpress(workdir, "control", "clear_storage",
                       "--endpoint", vllm_server.endpoint, "--dry-run")
    assert proc.returncode != 0
    assert "no storage-backend clear route" in (proc.stdout + proc.stderr)


def test_control_on_an_engine_without_l3(workdir, sglang_plain):
    """A plain engine answers the storage clear with HTTP 400.  That is an
    ABSENCE, not a failure: treating it as one killed an entire sweep on
    2026-12-09 after the device flush had already succeeded."""
    proc = run_kvpress(workdir, "control", "drop_cache", "--endpoint",
                       sglang_plain.endpoint, "--include-storage")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok:       True" in proc.stdout
    assert "storage:  skipped" in proc.stdout
    audit = json.loads(sorted(workdir.glob("runs/control-drop_cache-*.json"))
                       [-1].read_text())
    assert audit["ok"] is True
    assert "storage" not in audit                  # never even posted
    assert "no L3" in audit["storage_skipped"]

    proc = run_kvpress(workdir, "control", "clear_storage", "--endpoint",
                       sglang_plain.endpoint)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "skipped:" in proc.stdout

    proc = run_kvpress(workdir, "control", "drop_cache", "--endpoint",
                       sglang_plain.endpoint, "--dry-run",
                       "--include-storage")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "storage:  /hicache/storage-backend/clear" not in proc.stdout
    assert "skipped" in proc.stdout
