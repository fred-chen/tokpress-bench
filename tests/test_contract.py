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


def _tokpress_mod():
    # the shipped script has no .py suffix -> importlib needs an explicit
    # SourceFileLoader, spec_from_file_location alone returns None
    import importlib.util
    from importlib.machinery import SourceFileLoader
    loader = SourceFileLoader("tokpress_mod", str(TOKPRESS))
    spec = importlib.util.spec_from_loader("tokpress_mod", loader)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["tokpress_mod"] = mod   # dataclass machinery needs this
    loader.exec_module(mod)
    return mod


def _sample(mod, **kw):
    s_ = mod.Sample(index=0, dataset_row=0, target_prompt_tokens=1,
                    ids_sha256="")
    for k, v in kw.items():
        setattr(s_, k, v)
    return s_


def test_transport_gap_only_catches_never_sent_failures():
    mod = _tokpress_mod()
    gap = mod._transport_gap
    assert gap(_sample(mod, error="ConnectError: [Errno 8] nodename nor "
                                  "servname provided, or not known"))
    assert gap(_sample(mod, error="timeout: ConnectTimeout('')"))
    assert gap(_sample(mod, error="ConnectionRefusedError: [Errno 61] "
                                  "Connection refused"))
    assert not gap(_sample(mod, error="HTTP 500: engine exploded",
                           status=500))
    assert not gap(_sample(mod, error="timeout: ReadTimeout('')", chunks=12))
    assert not gap(_sample(mod, error="timeout: ReadTimeout('')"))
    assert not gap(_sample(mod, ok=True, error=None))


def test_downed_port_retries_then_reports(workdir, dataset):
    """A closed port is the deterministic shape of the DNS blip: every
    attempt is client-side. The run must retry (bounded), log it, carry the
    evidence in the sample, and STILL produce its report (rc 0)."""
    import socket
    sk = socket.socket()
    sk.bind(("127.0.0.1", 0))
    dead = sk.getsockname()[1]
    sk.close()
    argv = [str(TOKPRESS), "send", "--dataset", str(dataset),
            "--prompt-tokens", "32", "--num-requests", "1",
            "--endpoint", "http://127.0.0.1:%d" % dead, "--model", "mock",
            "--label", "gaptry", "--no-verify-dataset",
            "--transport-retries", "2"]
    proc = subprocess.run(argv, cwd=str(workdir), capture_output=True,
                          text=True)
    # a failed request still exits 1 (the send exit-code contract) -- the
    # point of the retry is that ONE blipped row no longer dooms the WAVE,
    # not that real failures are hidden
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "retry 2/2" in proc.stderr
    assert "retry 1/2" in proc.stderr
    files = sorted((workdir / "runs").glob("tokpress-gaptry-*.json"))
    doc = json.loads(files[-1].read_text())
    s0 = doc["samples"][0]
    assert s0["ok"] is False
    assert "ConnectError" in s0["error"]
    assert s0["extras"].get("transport_retries") == 2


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


def test_summary_carries_p75_and_per_request_rates(workdir, dataset,
                                                   sglang_server):
    """The four-block report feeds off the summary: P75 must be a first-class
    percentile and the per-request rate distributions must be in the JSON."""
    result = run_send(workdir, dataset, sglang_server,
                      "--request-extra",
                      '{"return_cached_tokens_details": true}')
    summ = result["summary"]
    for key in ("ttft_ms", "latency_ms"):
        assert "p75" in summ[key]
    assert summ["total_tokens_per_s"] > 0
    assert summ["request_total_tokens_per_s"]["n"] == 2
    assert summ["request_prefill_tokens_per_s"]["n"] == 2
    assert summ["cache_hit_rate"]["n"] == 2
    assert 0.0 <= summ["cache_hit_rate"]["mean"] <= 1.0
    for sample in result["samples"]:
        assert sample["prefill_tokens_per_s"] > 0
        assert sample["total_tokens_per_s"] > 0
        assert 0.0 <= sample["cache_hit_rate"] <= 1.0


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
             "--record-output-ids")          # a tokpress-only switch
    r1 = _result_of(workdir, "contract")
    d1 = json.loads(r1.read_text(encoding="utf-8"))
    assert all(len(s["output_ids"]) == 3 for s in d1["samples"])
    assert all(s["prefix2_tokens"] == 0 for s in d1["samples"])

    argv = [str(TOKPRESS), "send", "--dataset", str(dataset),
            "--prompt-tokens", "32", "--num-requests", "2",
            "--endpoint", sglang_server.endpoint, "--model", "mock",
            "--label", "cont", "--no-verify-dataset",
            "--prefix-ids", str(r1), "--decode-tokens", "3"]
    proc = subprocess.run(argv, cwd=str(workdir), capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d2 = json.loads(_result_of(workdir, "cont").read_text(encoding="utf-8"))
    # the dataset stays the bookkeeping unit (32) while what went over the
    # wire is 32 + 3 replayed answer tokens
    assert d2["dataset"]["prompt_tokens"] == 32
    assert [s["prompt_tokens_target"] for s in d2["samples"]] == [35, 35]
    assert [s["prefix2_tokens"] for s in d2["samples"]] == [3, 3]
    assert d2["config"]["prefix_ids"] == [str(r1)], \
        d2["config"]["prefix_ids"]


def test_result_file_without_recorded_ids_is_not_a_source(workdir, dataset,
                                                          sglang_server):
    run_send(workdir, dataset, sglang_server)          # no --record-output-ids
    r1 = _result_of(workdir, "contract")
    proc = subprocess.run(
        [str(TOKPRESS), "send", "--dataset", str(dataset),
         "--prompt-tokens", "32", "--num-requests", "1",
         "--endpoint", sglang_server.endpoint, "--model", "mock",
         "--label", "bad", "--no-verify-dataset",
         "--prefix-ids", str(r1)],
        cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode != 0
    assert "supplies no ids" in (proc.stdout + proc.stderr)


def test_stage2_from_plain_text_and_json_files(workdir, dataset,
                                               sglang_server):
    """Stage 2 is any ids file -- plain text (one prefix per line, line N =
    request N) or JSON {dataset_row: [ids]} -- not only send-result files."""
    text = workdir / "tails.ids"
    text.write_text("1 2 3\n4, 5\n", encoding="utf-8")
    proc = subprocess.run(
        [str(TOKPRESS), "send", "--dataset", str(dataset),
         "--prompt-tokens", "32", "--num-requests", "2",
         "--endpoint", sglang_server.endpoint, "--model", "mock",
         "--label", "txt", "--no-verify-dataset",
         "--prefix-ids", str(text)],
        cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d = json.loads(_result_of(workdir, "txt").read_text(encoding="utf-8"))
    assert [s["prompt_tokens_target"] for s in d["samples"]] == [35, 34]
    assert [s["prefix2_tokens"] for s in d["samples"]] == [3, 2]

    rows = workdir / "tails.json"
    rows.write_text(json.dumps({"0": [9], "1": [8, 8, 8]}), encoding="utf-8")
    proc = subprocess.run(
        [str(TOKPRESS), "send", "--dataset", str(dataset),
         "--prompt-tokens", "32", "--num-requests", "2",
         "--endpoint", sglang_server.endpoint, "--model", "mock",
         "--label", "jmap", "--no-verify-dataset",
         "--prefix-ids", str(rows)],
        cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    d = json.loads(_result_of(workdir, "jmap").read_text(encoding="utf-8"))
    assert [s["prompt_tokens_target"] for s in d["samples"]] == [33, 35]


def test_stage2_missing_row_dies(workdir, dataset, sglang_server):
    rows = workdir / "tails.json"
    rows.write_text(json.dumps({"0": [9]}), encoding="utf-8")
    proc = subprocess.run(
        [str(TOKPRESS), "send", "--dataset", str(dataset),
         "--prompt-tokens", "32", "--num-requests", "2",
         "--endpoint", sglang_server.endpoint, "--model", "mock",
         "--label", "hole", "--no-verify-dataset",
         "--prefix-ids", str(rows)],
        cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode != 0
    assert "no prefix ids for dataset row 1" in (proc.stdout + proc.stderr)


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


def _send(workdir: Path, dataset: Path, server, *extra):
    argv = [str(TOKPRESS), "send", "--dataset", str(dataset),
            "--prompt-tokens", "32", "--num-requests", "2",
            "--endpoint", server.endpoint, "--model", "mock",
            "--no-verify-dataset", *extra]
    proc = subprocess.run(argv, cwd=str(workdir), capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_named_ids_file_round_trip(workdir, dataset, sglang_server):
    """--record-output-ids=FILE lands the answers at a fixed path; the next
    round feeds that exact name back -- no timestamped result to hunt for."""
    run_send(workdir, dataset, sglang_server, "--decode-tokens", "3",
             "--record-output-ids=tails.json")
    tails = workdir / "tails.json"
    assert json.loads(tails.read_text(encoding="utf-8")) == {
        "0": [900000, 900001, 900002], "1": [900000, 900001, 900002]}
    d1 = json.loads(_result_of(workdir, "contract").read_text(
        encoding="utf-8"))
    assert (Path(d1["outputs"]["prefix_ids"]).resolve()
            == tails.resolve())

    _send(workdir, dataset, sglang_server, "--label", "t2",
          "--decode-tokens", "3", "--prefix-ids", str(tails))
    d2 = json.loads(_result_of(workdir, "t2").read_text(encoding="utf-8"))
    assert [s["prompt_tokens_target"] for s in d2["samples"]] == [35, 35]
    assert [s["prefix2_tokens"] for s in d2["samples"]] == [3, 3]


def test_named_ids_file_requires_engine_ids(workdir, dataset, vllm_server):
    """A vllm engine ignores return_token_ids: asking for a FILE must fail
    loudly instead of writing an empty map."""
    proc = subprocess.run(
        [str(TOKPRESS), "send", "--dataset", str(dataset),
         "--prompt-tokens", "32", "--num-requests", "1",
         "--endpoint", vllm_server.endpoint, "--model", "mock",
         "--label", "vllm", "--no-verify-dataset",
         "--record-output-ids=out.json"],
        cwd=str(workdir), capture_output=True, text=True)
    assert proc.returncode != 0
    assert "streamed no token ids" in (proc.stdout + proc.stderr)


def test_prefix_ids_shape_is_sniffed_from_content(workdir, dataset,
                                                  sglang_server):
    """JSON under a .ids name still loads -- shape comes from the bytes."""
    f = workdir / "tails.ids"
    f.write_text(json.dumps({"0": [1], "1": [2, 2]}), encoding="utf-8")
    _send(workdir, dataset, sglang_server, "--label", "sniff",
          "--prefix-ids", str(f))
    d = json.loads(_result_of(workdir, "sniff").read_text(encoding="utf-8"))
    assert [s["prompt_tokens_target"] for s in d["samples"]] == [33, 34]


def test_order_desc_echoes_and_keeps_row_order(workdir, dataset,
                                               sglang_server):
    _send(workdir, dataset, sglang_server, "--order", "desc",
          "--decode-tokens", "2", "--label", "orddesc")
    doc = json.loads(_result_of(workdir, "orddesc").read_text(
        encoding="utf-8"))
    assert doc["run"]["request_order"] == "desc"
    # dispatch order is reversed, the REPORT is not: rows stay ascending and
    # every prefix/stage mapping keeps addressing the same row
    rows = [s["dataset_row"] for s in doc["samples"]]
    assert rows == sorted(rows) and len(rows) == 2


def test_argv_forwards_record_ids_file_binding():
    from kvpress_pkg.contract import tokspress_argv
    base = {"dataset": "d.ids", "prompt_tokens": 8, "num_requests": 1}
    argv = tokspress_argv(dict(base, record_output_ids=True),
                          {"endpoint": "http://e"}, {})
    assert "--record-output-ids" in argv
    argv = tokspress_argv(dict(base, record_output_ids="state/tails.json"),
                          {"endpoint": "http://e"}, {})
    assert "--record-output-ids=state/tails.json" in argv
    argv = tokspress_argv(dict(base, order="desc"), {"endpoint": "http://e"},
                          {})
    assert argv[argv.index("--order") + 1] == "desc"
    assert "--order" not in tokspress_argv(base, {"endpoint": "http://e"},
                                           {})
