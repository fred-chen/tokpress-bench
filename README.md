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

## What `detect` says about the cache tiers

`kvpress detect` sizes every tier in **tokens** (what a capacity sweep divides
by) and names the L3 backend, because "L3" means nothing without knowing what
it is (mooncake with SSD offload is effectively unbounded; a file backend is
bounded by the disk):

```
cache tiers:
  device  656,768 tok  [used 0, free 2,176]
  host    1,313,600 tok  [used 1,306,496, hicache_ratio 2.0, write_back]
  l3      mooncake  attached  no total reported (bounded by the backend's own config)
          enable_ssd_offload       True
          global_segment_size      16gb
          master_server_address    127.0.0.1:50051
          protocol                 tcp
          ssd_offload_path         /home/fred/mooncake_ssd_offload
  match   page_size 64, chunked_prefill_size 8192 (a prefix hit covers chunk*(ceil(aligned/chunk)-1) tok)
```

On an engine started without L2/L3 the same section says so instead of guessing:

```
  device  798,848 tok  [used 0, free 2,656]
  host    --  no L2 pool reported (enable_hierarchical_cache=false)
  l3      --  no storage backend attached
```

Notes: `--` means the engine publishes nothing, never zero.  HiCache storage
backends publish **no token total**, so `storage_total_tokens` stays `null` and
the backend's own config is echoed instead (credential-looking keys come back
as `<redacted>`).  The same block is machine-readable under `cache` in
`kvpress detect --json`, and `e2e/capacity_sweep.py` reads it (falling back to
raw `server_info` / `/metrics` for detections written before it existed).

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
