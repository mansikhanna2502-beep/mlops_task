"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Primetrade.ai - ML Engineering Internship Task 0
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler (errors only, keeps stdout clean for JSON)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.ERROR)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str):
        raise ValueError(f"'version' must be a string, got: {type(cfg['version'])}")

    logger.info(f"Config loaded — seed={cfg['seed']}, window={cfg['window']}, version={cfg['version']}")
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (0 rows)")

    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Columns present: {list(df.columns)}")

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null values")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_rolling_mean(series: pd.Series, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean. The first (window-1) rows will be NaN
    (min_periods=window). These rows are excluded from signal computation.
    """
    rolling = series.rolling(window=window, min_periods=window).mean()
    valid_count = rolling.notna().sum()
    logger.info(f"Rolling mean computed — window={window}, valid rows={valid_count}, NaN rows={rolling.isna().sum()}")
    return rolling


def compute_signal(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean else 0
    Rows where rolling_mean is NaN are excluded (signal also NaN for those rows).
    """
    # Only compute where rolling mean is defined
    signal = pd.Series(np.nan, index=close.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)
    logger.info(f"Signal generated — valid signal rows={valid_mask.sum()}")
    return signal


# ---------------------------------------------------------------------------
# Metrics writing
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Metrics written to {output_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_time = time.time()
    logger.info("=" * 60)
    logger.info("Job started")
    logger.info(f"Input:   {args.input}")
    logger.info(f"Config:  {args.config}")
    logger.info(f"Output:  {args.output}")
    logger.info(f"LogFile: {args.log_file}")
    logger.info("=" * 60)

    version = "v1"  # fallback before config is loaded

    try:
        # --- Step 1: Load & validate config ---
        logger.info("Step 1/4 — Loading config")
        cfg = load_config(args.config, logger)
        version = cfg["version"]

        # Set global seed for reproducibility
        np.random.seed(cfg["seed"])
        logger.info(f"Random seed set to {cfg['seed']}")

        # --- Step 2: Load & validate dataset ---
        logger.info("Step 2/4 — Loading dataset")
        df = load_dataset(args.input, logger)

        # --- Step 3: Compute rolling mean ---
        logger.info("Step 3/4 — Computing rolling mean")
        df["rolling_mean"] = compute_rolling_mean(df["close"], cfg["window"], logger)

        # --- Step 4: Generate signal ---
        logger.info("Step 4/4 — Generating binary signal")
        df["signal"] = compute_signal(df["close"], df["rolling_mean"], logger)

        # --- Metrics ---
        valid_signals = df["signal"].dropna()
        rows_processed = len(valid_signals)
        signal_rate    = float(round(valid_signals.mean(), 4))
        latency_ms     = int((time.time() - start_time) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           cfg["seed"],
            "status":         "success",
        }

        write_metrics(args.output, metrics, logger)

        logger.info(f"Metrics summary — rows_processed={rows_processed}, signal_rate={signal_rate}, latency_ms={latency_ms}ms")
        logger.info("Job completed successfully")
        logger.info("=" * 60)

        # Print final metrics to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.exception(f"Job failed: {exc}")
        logger.info("=" * 60)

        error_payload = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
            "latency_ms":    latency_ms,
        }

        # Always write metrics.json even on failure
        try:
            write_metrics(args.output, error_payload, logger)
        except Exception as write_exc:
            logger.error(f"Could not write error metrics: {write_exc}")

        print(json.dumps(error_payload, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
