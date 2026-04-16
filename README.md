# MLOps Task 0 — Rolling-Mean Signal Batch Job

Minimal MLOps-style batch job:

1. Loads config from YAML
2. Reads an OHLCV CSV (10,000 rows)
3. Computes a rolling mean on `close`
4. Generates a binary signal (`close > rolling_mean`)
5. Writes structured `metrics.json` + detailed `run.log`
6. Runs locally and inside Docker

## Files

| File | Purpose |
|------|---------|
| `run.py` | Main batch script |
| `config.yaml` | `seed`, `window`, `version` |
| `data.csv` | Provided 10k-row OHLCV dataset |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container build spec |
| `metrics.json` | Sample output from a successful run |
| `run.log` | Sample log from a successful run |

## Local run

Requires Python 3.9+.

```bash
pip install -r requirements.txt

python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

All four CLI flags are required. No paths are hard-coded inside the script.

Exit code: `0` on success, non-zero on failure. The final metrics JSON is printed to stdout in both cases, and `metrics.json` is written for both success and error cases.

## Docker

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The image bakes in `data.csv` and `config.yaml`. The default `CMD` runs:

```
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

which writes `metrics.json` + `run.log` inside the container and prints the final metrics JSON to stdout. To extract the metrics file from a run, mount a volume:

```bash
docker run --rm -v "$(pwd)/out:/app/out" mlops-task \
  python run.py --input data.csv --config config.yaml \
  --output out/metrics.json --log-file out/run.log
```

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 65,
  "seed": 42,
  "status": "success"
}
```

Error case:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Input file not found: nonexistent.csv"
}
```

## Determinism

- `numpy.random.seed(seed)` is set from config before any processing.
- Signal generation is pure (rolling mean + comparison), no randomness.
- `value` is rounded to 4 decimals for stable byte-identical output across runs (`latency_ms` is the only non-deterministic field).

Running the job twice on the same input + config produces the same `value`, `rows_processed`, `seed`, and `status`.

## Design notes

- **Rolling-mean edge handling:** the first `window - 1` rows have `rolling_mean = NaN`. A `NaN` comparison is `False`, so `signal = 0` for those rows — consistent with the rule `signal = 1 if close > rolling_mean else 0`. They are included in `rows_processed` and in `signal_rate`.
- **CSV robustness:** the provided dataset has each line wrapped in double quotes. `run.py` detects the single-column parse result and falls back to stripping the wrapping quotes before re-parsing.
- **Validation:** missing file, empty file, missing `close` column, invalid CSV, invalid YAML, missing/invalid config keys are all caught and reported via `metrics.json` + logs.
- **Logging:** timestamped INFO lines cover start, config validation, row load, rolling-mean + signal steps, metrics summary, end status, and full exception tracebacks on failure.
