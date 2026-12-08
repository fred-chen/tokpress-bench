"""Shared fixtures: a tiny synthetic dataset and mock engine servers."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOKPRESS = ROOT / "tokpress"
MOCK = ROOT / "mock_engine_server.py"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def write_dataset(path: Path, rows: int = 8, row_len: int = 64,
                  seed: int = 7) -> Path:
    """Write a minimal tokpress.ids/1 dataset without a tokenizer."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    payload = rng.integers(1, 2_000_000, size=rows * row_len,
                           dtype=np.uint32).astype("<u4").tobytes()
    sha = hashlib.sha256(payload).hexdigest()
    meta: Dict[str, Any] = {
        "format": "tokpress.ids/1",
        "generator": "test-fixture",
        "rng": "PCG64",
        "dtype": "uint32",
        "endianness": "little",
        "row_count": rows,
        "row_len": row_len,
        "total_tokens": rows * row_len,
        "payload_bytes": len(payload),
        "dataset_sha256": sha,
        "seed": seed,
        "first_token_ids": [int(x) for x in rng.integers(
            1, 2_000_000, size=rows)],
        "first_tokens_unique": True,
        "tokenizer": {"name_or_path": "fixture", "class": "fixture"},
    }
    blob = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode()
    final = path.with_name("%s-%s.ids" % (path.name, sha[-8:]))
    final.parent.mkdir(parents=True, exist_ok=True)
    with open(final, "wb") as f:
        f.write(payload)
        f.write(blob)
        f.write(len(blob).to_bytes(4, "little"))
        f.write(b"TOKPRESS")
    return final


class MockEngine:
    def __init__(self, engine: str, extra_args=None) -> None:
        self.engine = engine
        self.port = free_port()
        argv = [sys.executable, "-B", str(MOCK), "--port", str(self.port),
                "--engine", engine, "--skip-tokenizer",
                "--model", "mock-%s" % engine]
        if extra_args:
            argv.extend(str(arg) for arg in extra_args)
        self.proc: subprocess.Popen = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), 0.2):
                    break
            except OSError:
                if self.proc.poll() is not None:
                    out = self.proc.stdout.read() if self.proc.stdout else ""
                    raise RuntimeError("mock server died:\n%s" % out)
                time.sleep(0.1)
        else:
            raise RuntimeError("mock server did not start")

    @property
    def endpoint(self) -> str:
        return "http://127.0.0.1:%d" % self.port

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@pytest.fixture(scope="session")
def sglang_server() -> Iterator[MockEngine]:
    server = MockEngine("sglang")
    yield server
    server.stop()


@pytest.fixture(scope="session")
def sglang_plain() -> Iterator[MockEngine]:
    """sglang dialect started WITHOUT an L3 storage backend (what the a100
    endpoint in use on 2026-12-09 looks like)."""
    server = MockEngine("sglang", extra_args=["--no-storage-backend"])
    yield server
    server.stop()


@pytest.fixture(scope="session")
def vllm_server() -> Iterator[MockEngine]:
    server = MockEngine("vllm")
    yield server
    server.stop()


@pytest.fixture(scope="module")
def small_sglang():
    server = MockEngine("sglang", ["--device-capacity", "128",
                                   "--host-capacity", "1000"])
    yield server
    server.stop()


@pytest.fixture(scope="module")
def small_vllm():
    server = MockEngine("vllm", ["--device-capacity", "128",
                                 "--host-capacity", "1000"])
    yield server
    server.stop()


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    return write_dataset(tmp_path / "ds", rows=8, row_len=64)


@pytest.fixture()
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    return tmp_path
