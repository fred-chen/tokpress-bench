# tokpress_bench

Deterministic token-id benchmarking and KV-cache control for SGLang / vLLM.

- **tokpress** — a sender that replays exact token-id prompts over an
  OpenAI-compatible endpoint (`/v1/completions`, or `/generate` for
  token-id-strict gateways), with per-request TTFT / TPOT / cache-tier
  attribution. See `README_tokpress.md`.
- **kvpress** — detect / run / analyze / control wrapper: engine detection,
  telemetry, control actions
  (`drop_cache|clear_storage|pause|resume|sleep|wake`), and
  `run --cache-layer host|storage` placement of a run's KV into the host or
  storage tier. See `README_kvpress.md` (中文) and `docs/ARCHITECTURE.md`.

## Quick start

```bash
./kvpress detect --endpoint http://host:8000
./kvpress run --config experiments/sglang-router.toml --cache-layer host --cache-verify
./run-tests.sh          # 240 tests, ~9s (falls back to serial without xdist)
```

## Layout

| path | what |
| --- | --- |
| `tokpress` | the sender (single-file CLI) |
| `kvpress` / `kvpress_pkg/` | engine wrapper and its library |
| `mock_engine_server.py` | stdlib mock of both engines for the test suite |
| `tests/` | 44 tests incl. PD-router stub end-to-end |
| `experiments/` | ready-to-use TOMLs (standalone, PD router, vLLM) |
| `datasets/` | generated `.ids` datasets — regenerate: `./tokpress dataset make` |

Datasets are not stored in git (hundreds of MB); regenerate with
`tokpress dataset make --tokenizer <hf> ...` or convert an existing file.
