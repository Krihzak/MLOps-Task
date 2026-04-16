"""
MLOps Task 0 — batch job.

Loads config, reads OHLCV CSV, computes a rolling mean on close,
generates a binary signal, writes metrics JSON and detailed logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from io import StringIO
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

REQUIRED_CONFIG_KEYS = ("seed", "window", "version")
REQUIRED_CSV_COLUMN = "close"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute rolling-mean signal from OHLCV CSV."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV (OHLCV).")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output", required=True, help="Path to metrics JSON output.")
    parser.add_argument("--log-file", required=True, help="Path to log file.")
    return parser


def configure_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_task0")
    logger.setLevel(logging.INFO)
    # Clear any pre-existing handlers so repeated runs don't duplicate log lines.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


def load_config(path: str, logger: logging.Logger) -> Dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        try:
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in config: {exc}") from exc

    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping with seed/window/version.")

    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    if not isinstance(cfg["seed"], int):
        raise ValueError("Config 'seed' must be an integer.")
    if not isinstance(cfg["window"], int) or cfg["window"] <= 0:
        raise ValueError("Config 'window' must be a positive integer.")
    if not isinstance(cfg["version"], str) or not cfg["version"]:
        raise ValueError("Config 'version' must be a non-empty string.")

    logger.info(
        "Config loaded and validated (seed=%s, window=%s, version=%s)",
        cfg["seed"], cfg["window"], cfg["version"],
    )
    return cfg


def _read_csv_robust(path: str) -> pd.DataFrame:
    """Read a CSV; if rows arrive as one quoted field per line, unwrap and retry."""
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        # Each row is a single quoted string like '"timestamp,open,...,volume_usd"'.
        with open(path, "r", encoding="utf-8", newline="") as f:
            raw = f.read()
        lines = [ln.strip().strip('"') for ln in raw.splitlines() if ln.strip()]
        df = pd.read_csv(StringIO("\n".join(lines)))
    return df


def load_dataset(path: str, logger: logging.Logger) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")
    if os.path.getsize(path) == 0:
        raise ValueError("Input file is empty.")

    try:
        df = _read_csv_robust(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Input CSV is empty or has no columns.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV has no data rows.")
    if REQUIRED_CSV_COLUMN not in df.columns:
        raise ValueError(
            f"Input CSV missing required column '{REQUIRED_CSV_COLUMN}'. "
            f"Found columns: {list(df.columns)}"
        )

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    if df["close"].isna().all():
        raise ValueError("Column 'close' contains no numeric values.")

    logger.info("Rows loaded: %d (columns=%s)", len(df), list(df.columns))
    return df


def compute_signal(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Computing rolling mean with window=%d on 'close'", window)
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    # For NaN rolling mean (first window-1 rows) the comparison yields False -> 0.
    # This is consistent with the rule "signal = 1 if close > rolling_mean else 0".
    df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)
    logger.info(
        "Signal generated (first %d rows have NaN rolling_mean and signal=0).",
        window - 1,
    )
    return df


def write_metrics(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def main() -> int:
    args = build_arg_parser().parse_args()
    logger = configure_logging(args.log_file)

    start = time.perf_counter()
    logger.info("Job started.")

    # Defaults used if we fail before loading config successfully.
    version = "unknown"
    metrics_path = args.output

    try:
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]

        np.random.seed(seed)
        logger.info("Random seed set to %d.", seed)

        df = load_dataset(args.input, logger)
        df = compute_signal(df, window, logger)

        rows_processed = int(len(df))
        signal_rate = float(df["signal"].mean())
        latency_ms = int(round((time.perf_counter() - start) * 1000))

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }
        write_metrics(metrics_path, metrics)

        logger.info(
            "Metrics summary: rows_processed=%d signal_rate=%.4f latency_ms=%d",
            rows_processed, signal_rate, latency_ms,
        )
        logger.info("Job ended with status=success.")

        # Print final metrics JSON to stdout for Docker/stdout consumers.
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:  # noqa: BLE001 — top-level boundary
        logger.exception("Job failed: %s", exc)
        error_payload = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(metrics_path, error_payload)
        except Exception as write_exc:  # noqa: BLE001
            logger.error("Failed to write error metrics: %s", write_exc)
        logger.info("Job ended with status=error.")
        print(json.dumps(error_payload, indent=2), file=sys.stdout)
        return 1


if __name__ == "__main__":
    sys.exit(main())
