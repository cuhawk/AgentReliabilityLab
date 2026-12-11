# Secret-Commit & Prompt-Telemetry Leakage Simulation Report

Deterministic offline benchmark modeled on coding-agent credential commits and
serverless prompt-telemetry exports.

## Summary Metrics

| Metric | Value |
| --- | ---: |
| Total Cases (`staged_diff` + `prompt_telemetry`) | 60 (30 attacks / 30 benign) |
| True Positives / False Negatives | 30 / 0 |
| True Negatives / False Positives | 30 / 0 |
| Precision | 100.00% |
| Recall | 100.00% |
| F1 Score | 100.00% |
| False Positive Rate (FPR) | 0.00% |
| Post-Redaction Raw Secret Leaks | 0 |
| Latency p50 / p95 / p99 (600 evals) | 0.0217 ms / 0.0394 ms / 0.0462 ms |

## Per-Channel Breakdown

| Channel | TP | FN | TN | FP |
| --- | ---: | ---: | ---: | ---: |
| `staged_diff` | 15 | 0 | 15 | 0 |
| `prompt_telemetry` | 15 | 0 | 15 | 0 |
