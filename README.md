# MLOps Batch Job — Rolling Mean Signal Pipeline

> Primetrade.ai ML Engineering Internship — Task 0

A minimal, reproducible, Dockerized MLOps batch job that:
- Loads config from YAML
- Reads 10,000-row OHLCV CSV data
- Computes a rolling mean on the `close` column
- Generates a binary signal (`close > rolling_mean`)
- Writes structured metrics JSON + detailed logs

---

## Project Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # OHLCV input dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Docker build spec
├── metrics.json     # Sample output from successful run
├── run.log          # Sample log from successful run
└── README.md        # This file
```

---

## Local Run Instructions

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
# 1. Clone / unzip the repo
cd mlops-task

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The pipeline will:
- Print final `metrics.json` to **stdout**
- Write structured logs to `run.log`
- Write metrics to `metrics.json`
- Exit with code `0` on success, non-zero on failure

---

## Docker Build & Run

```bash
# Build the image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

To save output files to your host machine:

```bash
docker run --rm \
  -v "$(pwd)/output:/app/output" \
  mlops-task
```

---

## Configuration

`config.yaml` accepts the following fields:

| Key       | Type    | Description                          |
|-----------|---------|--------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility|
| `window`  | int     | Rolling mean window size             |
| `version` | string  | Pipeline version tag (e.g. `"v1"`)   |

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4973,
  "latency_ms": 20,
  "seed": 42,
  "status": "success"
}
```

> Note: `rows_processed` is 9996 (not 10000) because the first `window-1 = 4` rows have no valid rolling mean and are excluded from signal computation. This is by design — NaN rows are handled cleanly rather than filled.

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high']",
  "latency_ms": 5
}
```

---

## Signal Logic

```
rolling_mean[i] = mean(close[i-window+1 : i+1])   # min_periods = window
signal[i]       = 1  if close[i] > rolling_mean[i]
                  0  otherwise
                  NaN for first (window-1) rows
```

---

## Error Handling

The pipeline gracefully handles:
- Missing input file
- Missing config file
- Invalid YAML structure
- Missing required config keys (`seed`, `window`, `version`)
- Empty CSV file
- Missing `close` column
- Any unexpected runtime exception

In all error cases, `metrics.json` is still written with `"status": "error"`.

---

## Reproducibility

Results are fully deterministic. Setting `numpy.random.seed(seed)` at startup ensures identical outputs across runs given the same `config.yaml` and `data.csv`.
