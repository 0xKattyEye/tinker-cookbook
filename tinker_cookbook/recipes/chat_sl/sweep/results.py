"""Result collection for completed sweep runs."""

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

_TAIL_INITIAL_CHUNK = 8192
_TAIL_MAX_CHUNK = 65536
_ASCII_WS_BYTES = b" \t\r\n\v\f"


def _read_final_metrics(run_dir: Path) -> dict[str, Any]:
    """Read the last non-empty line of metrics.jsonl to get final training metrics.

    Scans backward from EOF in binary chunks so runtime and memory are O(tail)
    rather than O(file size) on large multi-thousand-step training logs.
    """
    metrics_file = run_dir / "metrics.jsonl"
    last_line_bytes: bytes | None = None
    try:
        with open(metrics_file, "rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            if end == 0:
                return {}

            buf = b""
            chunk_size = _TAIL_INITIAL_CHUNK
            while True:
                start = max(0, end - chunk_size)
                f.seek(start)
                data = f.read(end - start)
                buf = data if not buf else data + buf

                if start == 0:
                    stripped = buf.rstrip(_ASCII_WS_BYTES)
                    if stripped:
                        nl = stripped.rfind(b"\n")
                        last_line_bytes = stripped[nl + 1 :] if nl != -1 else stripped
                    break

                stripped = buf.rstrip(_ASCII_WS_BYTES)
                if stripped:
                    nl = stripped.rfind(b"\n")
                    if nl != -1:
                        last_line_bytes = stripped[nl + 1 :]
                        break

                end = start
                if chunk_size < _TAIL_MAX_CHUNK:
                    chunk_size = min(_TAIL_MAX_CHUNK, chunk_size * 2)
    except FileNotFoundError:
        return {}

    if not last_line_bytes:
        return {}
    try:
        return json.loads(last_line_bytes.decode("utf-8").strip())
    except (json.JSONDecodeError, UnicodeDecodeError):
        logger.warning(f"Failed to parse last line of {metrics_file}")
        return {}


def _read_config(run_dir: Path) -> dict[str, Any]:
    """Read config.json from a run directory."""
    config_file = run_dir / "config.json"
    if not config_file.exists():
        return {}
    try:
        with open(config_file) as f:
            return json.load(f)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse {config_file}")
        return {}


def _extract_config_value(config: dict[str, Any], key: str) -> Any:
    """Extract a value from a config dict, supporting dot-separated paths.

    Example: ``_extract_config_value(config, "dataset_builder.common_config.batch_size")``
    """
    parts = key.split(".")
    current: Any = config
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def collect(
    sweep_dir: str | Path,
    *,
    config_keys: list[str] | None = None,
    require_complete: bool = True,
) -> pd.DataFrame:
    """Collect results from all completed runs in a sweep directory.

    Scans subdirectories for ``metrics.jsonl`` and ``config.json``. Returns a
    DataFrame with one row per completed run.

    Args:
        sweep_dir: Directory containing sweep run subdirectories.
        config_keys: Config fields to include as columns. Supports dot-separated
            paths for nested configs (e.g. ``"dataset_builder.common_config.batch_size"``).
            If ``None``, includes all top-level scalar config fields.
        require_complete: If True, skip runs where ``progress < 0.98``.

    Returns:
        pandas DataFrame with config columns, metric columns, and ``log_path``.
    """
    sweep_path = Path(sweep_dir)
    if not sweep_path.is_dir():
        raise FileNotFoundError(f"Sweep directory does not exist: {sweep_dir}")

    parsed_config_keys = (
        [(key.split(".")[-1], key.split(".")) for key in config_keys]
        if config_keys is not None
        else None
    )

    rows: list[dict[str, Any]] = []
    for run_dir in sorted(sweep_path.iterdir()):
        if not run_dir.is_dir():
            continue

        metrics = _read_final_metrics(run_dir)
        if not metrics:
            logger.warning(f"Skipping {run_dir.name}: no metrics.jsonl or empty")
            continue

        if require_complete:
            progress = metrics.get("progress", 0)
            if isinstance(progress, (int, float)) and progress < 0.98:
                logger.warning(f"Skipping {run_dir.name}: incomplete (progress={progress:.2f})")
                continue

        config = _read_config(run_dir)

        row: dict[str, Any] = {"log_path": str(run_dir)}

        # Extract config values
        if parsed_config_keys is not None:
            for col_name, parts in parsed_config_keys:
                current: Any = config
                for part in parts:
                    if isinstance(current, dict) and part in current:
                        current = current[part]
                    else:
                        current = None
                        break
                row[col_name] = current
        elif config:
            for key, value in config.items():
                if isinstance(value, (str, int, float, bool)):
                    row[key] = value

        # Add all scalar metrics (don't overwrite config values)
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and key not in row:
                row[key] = value

        rows.append(row)

    if not rows:
        logger.warning(f"No completed runs found in {sweep_dir}")
        return pd.DataFrame()

    return pd.DataFrame(rows)
