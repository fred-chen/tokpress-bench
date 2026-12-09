"""Unit tests for tokpress's output-id folding (Sample lives in the
single-file `tokpress` script; we exec just the dataclass).

Regression (20261210, live ai4090): a greedy row decoding ONE repeated token
produced single-token DELTA chunks whose prefix pattern fooled the old online
mode detection into "cumulative" -- the 700-token answer folded to 1 id and
the replay chain (correctly) died on it.  Both readings are now accumulated
and the engine's completion_tokens arbitrates."""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def Sample():
    src = (ROOT / "tokpress").read_text(encoding="utf-8")
    m = re.search(r"@dataclass\nclass Sample:.*?(?=\ndef _extract_delta_text)",
                  src, re.S)
    assert m, "Sample class block moved; update the extraction regex"
    ns: Dict[str, Any] = {"dataclass": dataclass, "field": field,
                          "Optional": Optional, "List": List, "Dict": Dict,
                          "Any": Any}
    exec(compile("import time\n" + m.group(0), "sample_cls", "exec"), ns)
    return ns["Sample"]


def mk(S, completion):
    s = S(index=0, dataset_row=0, target_prompt_tokens=1, ids_sha256="")
    s.completion_tokens = completion
    return s


def feed(S, chunks, completion):
    s = mk(S, completion)
    for c in chunks:
        s.record_choice_ids(c)
    s.finalize_output_ids()
    return s.output_ids


def test_repeat_loop_single_token_deltas(Sample):
    # the incident: identical single-token DELTA chunks, engine says 700
    got = feed(Sample, [[7] for _ in range(700)], 700)
    assert got == [7] * 700


def test_varied_deltas(Sample):
    got = feed(Sample, [[i] for i in range(700)], 700)
    assert got == list(range(700))


def test_repeat_loop_cumulative(Sample):
    # same content served cumulative (incremental_streaming_output): the
    # last chunk IS the answer
    got = feed(Sample, [[7] * k for k in range(1, 701)], 700)
    assert got == [7] * 700


def test_varied_cumulative(Sample):
    got = feed(Sample, [list(range(k)) for k in range(1, 701)], 700)
    assert got == list(range(700))


def test_multi_token_delta_chunks(Sample):
    got = feed(Sample, [[0, 1], [2, 3], [4, 5]], 6)
    assert got == [0, 1, 2, 3, 4, 5]


def test_generate_deltas_pass_through(Sample):
    s = mk(Sample, 3)
    for c in ([1], [1], [2]):
        s.record_delta_ids(c)          # /generate: documented deltas
    s.finalize_output_ids()            # no choice chunks -> no-op
    assert s.output_ids == [1, 1, 2]


def test_neither_candidate_matches_keeps_delta_reading(Sample):
    # truncated stream: appended=3 ids, last chunk=1, engine claims 5 --
    # keep the longer truth and let the downstream checker die loudly
    got = feed(Sample, [[1], [2], [3]], 5)
    assert got == [1, 2, 3]
