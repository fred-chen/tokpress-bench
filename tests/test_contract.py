"""tokpress result contract tests against the mock engine."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from tests.conftest import TOKPRESS


def run_send(workdir: Path, dataset: Path, server, *extra):
    argv = [str(TOKPRESS), "send", "--dataset", str(dataset),
            "--prompt-tokens", "32", "--num-requests", "2",
            "--endpoint", server.endpoint, "--model", "mock",
            "--label", "contract", "--no-verify-dataset", *extra]
    proc = subprocess.run(argv, cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    files = sorted((workdir / "runs").glob("tokpress-contract-*.json"))
    assert files, proc.stdout
    return json.loads(files[-1].read_text())


def test_result_schema_and_exact_tokens(workdir, dataset, sglang_server):
    result = run_send(workdir, dataset, sglang_server,
                      "--request-extra", '{"return_cached_tokens_details": true}')
    assert result["schema"] == "tokpress.result/1"
    assert result["version"] == "0.1.0"
    assert set(result["run"]) >= {"label", "endpoint", "model", "config_digest"}
    assert result["summary"]["prompt_tokens_exact_all_ok"] is True
    for sample in result["samples"]:
        assert sample["prompt_tokens_server"] == 32
        assert sample["http_status"] == 200
        assert "extras" in sample
        assert "cached_device" not in sample
        assert "cache_source" not in sample


def test_extras_are_raw_and_tier_fields_absent(workdir, dataset, sglang_server):
    result = run_send(workdir, dataset, sglang_server,
                      "--request-extra", '{"return_cached_tokens_details": true}')
    sample = result["samples"][0]
    blocks = sample["extras"]["blocks"]
    usage = blocks["usage"]
    assert isinstance(usage["prompt_tokens_details"]["cached_tokens"], int)
    assert sample["cached_tokens"] == usage["prompt_tokens_details"]["cached_tokens"]
    assert isinstance(blocks["sglext"], dict)


def test_csv_has_no_tier_columns(workdir, dataset, sglang_server):
    run_send(workdir, dataset, sglang_server)
    csv_path = sorted((workdir / "runs").glob("tokpress-contract-*.csv"))[-1]
    with open(csv_path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert "cached_tokens" in header
    assert "cached_device" not in header
    assert "cache_source" not in header


def test_request_extra_cannot_override_prompt(workdir, dataset, sglang_server):
    argv = [str(TOKPRESS), "send", "--dataset", str(dataset),
            "--prompt-tokens", "32", "--num-requests", "1",
            "--endpoint", sglang_server.endpoint,
            "--request-extra", '{"prompt": [1, 2, 3]}']
    proc = subprocess.run(argv, cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode != 0
    assert "must not override prompt" in (proc.stdout + proc.stderr)


def test_old_config_section_is_rejected(workdir, dataset):
    config = workdir / "bad.toml"
    config.write_text('[bench]\nendpoint = "http://127.0.0.1:1"\n')
    proc = subprocess.run([str(TOKPRESS), "send", "--config", str(config),
                           "--dry-run"], cwd=str(workdir),
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "unknown TOML section [bench]" in (proc.stdout + proc.stderr)


# ------------------------------------------------- replay continuation ----
def _result_of(workdir: Path, label: str) -> Path:
    return sorted((workdir / "runs").glob("tokpress-%s-*.json" % label))[-1]


def test_record_ids_then_continuation_extends_the_prefix(workdir, dataset,
                                                         sglang_server):
    """Round 1 archives the engine's answer; round 2 sends dataset-prefix +
    exactly that answer, and the engine agrees on the length it received."""
    run_send(workdir, dataset, sglang_server, "--decode-tokens", "3",
             "--request-extra", '{"return_token_ids": true}')
    r1 = _result_of(workdir, "contract")
    d1 = json.loads(r1.read_text(encoding="utf-8"))
    assert all(len(s["output_ids"]) == 3 for s in d1["samples"])

    argv = [str(TOKPRESS), "send", "--dataset", str(dataset),
            "--prompt-tokens", "32", "--num-requests", "2",
            "--endpoint", sglang_server.endpoint, "--model", "mock",
            "--label", "cont", "--no-verify-dataset",
            "--continuation", str(r1), "--decode-tokens", "3"]
    proc = subprocess.run(argv, cwd=str(workdir), capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d2 = json.loads(_result_of(workdir, "cont").read_text(encoding="utf-8"))
    # the dataset stays the bookkeeping unit (32) while what went over the
    # wire is 32 + 3 replayed answer tokens
    assert d2["dataset"]["prompt_tokens"] == 32
    assert [s["prompt_tokens_target"] for s in d2["samples"]] == [35, 35]
    assert (d2["config"]["continuation"]
            == [str(r1)]), d2["config"]["continuation"]


def test_continuation_without_recorded_ids_dies(workdir, dataset,
                                                sglang_server):
    run_send(workdir, dataset, sglang_server)          # no return_token_ids
    r1 = _result_of(workdir, "contract")
    proc = subprocess.run(
        [str(TOKPRESS), "send", "--dataset", str(dataset),
         "--prompt-tokens", "32", "--num-requests", "1",
         "--endpoint", sglang_server.endpoint, "--model", "mock",
         "--label", "bad", "--no-verify-dataset",
         "--continuation", str(r1)],
        cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode != 0
    assert "no recorded output_ids" in (proc.stdout + proc.stderr)


def test_cumulative_id_streaming_folds_to_one_answer(workdir, dataset):
    """A server with incremental_streaming_output sends CUMULATIVE token_ids
    chunks; the fold must replace, not concatenate."""
    from tests.conftest import MockEngine
    server = MockEngine("sglang", extra_args=["--ids-cumulative"])
    try:
        run_send(workdir, dataset, server, "--decode-tokens", "4",
                 "--request-extra", '{"return_token_ids": true}')
        d = json.loads(_result_of(workdir, "contract").read_text(
            encoding="utf-8"))
        for i, s in enumerate(d["samples"]):
            assert s["output_ids"] == [900000 + j for j in range(4)]
    finally:
        server.stop()
