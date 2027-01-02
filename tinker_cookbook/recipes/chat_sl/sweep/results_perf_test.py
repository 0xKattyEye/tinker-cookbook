"""Edge-case, boundary, and equivalence tests for sweep result tail reading."""

from __future__ import annotations

import json
from pathlib import Path

from tinker_cookbook.recipes.chat_sl.sweep.results import (
    _read_final_metrics,
    collect,
)


def test_read_final_metrics_single_line_and_no_trailing_newline(tmp_path: Path) -> None:
    p1 = tmp_path / "with_nl"
    p1.mkdir()
    (p1 / "metrics.jsonl").write_bytes(b'{"step": 1, "progress": 1.0}\n')
    assert _read_final_metrics(p1) == {"step": 1, "progress": 1.0}

    p2 = tmp_path / "no_nl"
    p2.mkdir()
    (p2 / "metrics.jsonl").write_bytes(b'{"step": 2, "progress": 0.5}')
    assert _read_final_metrics(p2) == {"step": 2, "progress": 0.5}


def test_read_final_metrics_trailing_blank_lines_and_crlf(tmp_path: Path) -> None:
    # > 16 KB of trailing whitespace/newlines forces multiple backward chunks
    run_dir = tmp_path / "trailing_ws"
    run_dir.mkdir()
    payload = b'{"step": 0}\r\n{"step": 99, "progress": 1.0}\r\n' + (b"   \t \r\n" * 2500)
    (run_dir / "metrics.jsonl").write_bytes(payload)
    assert _read_final_metrics(run_dir) == {"step": 99, "progress": 1.0}

    # Whitespace-only file returns {}
    ws_dir = tmp_path / "ws_only"
    ws_dir.mkdir()
    (ws_dir / "metrics.jsonl").write_bytes(b"   \n\t\r\n  ")
    assert _read_final_metrics(ws_dir) == {}


def test_read_final_metrics_very_long_line_exceeding_initial_chunk(tmp_path: Path) -> None:
    run_dir = tmp_path / "long_line"
    run_dir.mkdir()
    big_note = "x" * 25_000
    expected = {"step": 10, "progress": 1.0, "note": big_note}
    content = b'{"step": 0}\n' + json.dumps(expected).encode("utf-8") + b"\n"
    (run_dir / "metrics.jsonl").write_bytes(content)
    assert _read_final_metrics(run_dir) == expected


def test_read_final_metrics_multibyte_utf8_across_chunk_boundary(tmp_path: Path) -> None:
    run_dir = tmp_path / "utf8_boundary"
    run_dir.mkdir()
    # Construct a file where multi-byte UTF-8 sequences straddle the 8192-byte EOF window
    prefix = b'{"step": 0, "pad": "' + b"a" * 7500 + b'"}\n'
    last_obj = {"step": 1, "progress": 1.0, "note": "boundary-check-" + "é" * 400}
    last_bytes = (json.dumps(last_obj, ensure_ascii=False) + "\n").encode("utf-8")
    (run_dir / "metrics.jsonl").write_bytes(prefix + last_bytes)
    assert _read_final_metrics(run_dir) == last_obj


def test_read_final_metrics_malformed_json_and_invalid_utf8(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad_json"
    bad_json.mkdir()
    (bad_json / "metrics.jsonl").write_bytes(b'{"step": 0}\n{not valid json}\n')
    assert _read_final_metrics(bad_json) == {}

    bad_utf8 = tmp_path / "bad_utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "metrics.jsonl").write_bytes(b'{"step": 0}\n\xff\xfe\xfd\n')
    assert _read_final_metrics(bad_utf8) == {}


def test_collect_nested_config_keys_matches_reference(tmp_path: Path) -> None:
    for i in range(5):
        run_dir = tmp_path / f"run_{i}"
        run_dir.mkdir()
        cfg = {
            "learning_rate": 1e-4 * (i + 1),
            "dataset_builder": {"common_config": {"batch_size": 32 * (i + 1), "max_length": 2048}},
            "nested_list": [1, 2, 3],
        }
        (run_dir / "config.json").write_text(json.dumps(cfg))
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 0, "progress": 0.1})
            + "\n"
            + json.dumps({"step": 100, "progress": 1.0, "train_mean_nll": 1.5 - 0.1 * i})
            + "\n"
        )

    df = collect(
        tmp_path,
        config_keys=[
            "learning_rate",
            "dataset_builder.common_config.batch_size",
            "dataset_builder.missing.field",
            "nested_list",
        ],
    )
    assert len(df) == 5
    assert sorted(df["batch_size"].tolist()) == [32, 64, 96, 128, 160]
    assert bool(df["field"].isna().all())
    assert df["nested_list"].iloc[0] == [1, 2, 3]
