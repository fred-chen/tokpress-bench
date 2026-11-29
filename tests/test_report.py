"""Markdown tables must be column-aligned for terminal output."""

from kvpress_pkg.report import _display_width, _table


def test_alignment_with_cjk_and_long_cells():
    headers = ["指标", "before", "after"]
    rows = [
        ["sglang:prefill_effective_tokens_total",
         {"device_hit": 401280, "host_hit": 0, "storage_hit": 4032},
         {"device_hit": 405312, "host_hit": 0, "storage_hit": 4032}],
        ["TTFT p50 (ms)", 192.891, 150.0],
    ]
    table = _table(headers, rows)
    widths = {_display_width(line) for line in table.splitlines()}
    assert len(widths) == 1, "table rows are not aligned: %s" % widths


def test_pipe_is_escaped():
    table = _table(["a"], [["x|y"]])
    assert "x\\|y" in table
