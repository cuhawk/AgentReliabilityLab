# Benchmark Reproducibility Diff Report (`bench-audit`)

Deterministic audit (`seed=42`, `bootstrap_resamples=2000`). Every strict score counts dropped and errored samples in the full denominator as `0`.

## Executive summary

| Run | Dataset | Schema | Commit | Claimed | Reported (filtered) | Reproduced (strict) | Delta | Wilson 95% CI | Tokens / Passed | Latency / Passed | Verdict |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `longmemeval_s_v04` | LongMemEval-S | `longmemeval` | `4f8c2a19e3` | 81.67% | 80.77% | **70.00%** (42/60) | -11.67 pp | [57.49%, 80.10%] | 9,857.1 | 2,534.3 ms | **INTEGRITY_FAILURE** |
| `locomo_conv10_v12` | LoCoMo-10 | `locomo` | `9a31d0c85f` | 76.00% | 74.00% | **74.00%** (37/50) | -2.00 pp | [60.45%, 84.13%] | 5,980.1 | 853.1 ms | **VERIFIED** |
| `rag_memory_v2_vs_v1` | AgentMemory-RAG-64 | `generic` | `c72e8b4011` | 68.75% | 84.38% | **84.38%** (54/64) | +15.62 pp | [73.57%, 91.29%] | 3,618.6 | 598.1 ms | **DRIFT_DETECTED** |

## Run detail: `longmemeval_s_v04` (LongMemEval-S)

- **Verdict:** `INTEGRITY_FAILURE`
- **Pinned commit:** `4f8c2a19e3b7` · **SHA-256:** `61d2ec8503ccce7c...`
- **Denominator integrity:** expected `60` · observed `56` · scored `52` · errored `4` · dropped `4` · duplicates `0` · malformed `0` · denominator inflation `+10.77 pp`
- **Efficiency:** p50 `887.1 ms` · p95 `15000.0 ms` · tokens/passed `9857.07` · latency/passed `2534.29 ms` · cost/passed `$0.01296`
- **Integrity flags:** `DROPPED_SAMPLES(4), ERRORED_SAMPLES_EXCLUDED(4), DENOMINATOR_INFLATION(+10.77pp), CLAIMED_OUTSIDE_95CI`

| Category | Strict N | Scored | Errored | Reproduced | Wilson 95% CI | Baseline | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 12 | 12 | 0 | 75.00% | [46.8%, 91.1%] | — | — |
| `knowledge-update` | 12 | 11 | 1 | 75.00% | [46.8%, 91.1%] | — | — |
| `multi-session` | 12 | 11 | 1 | 75.00% | [46.8%, 91.1%] | — | — |
| `single-session-user` | 12 | 12 | 0 | 83.33% | [55.2%, 95.3%] | — | — |
| `temporal-reasoning` | 8 | 6 | 2 | 62.50% | [30.6%, 86.3%] | — | — |

## Run detail: `locomo_conv10_v12` (LoCoMo-10)

- **Verdict:** `VERIFIED`
- **Pinned commit:** `9a31d0c85f2e` · **SHA-256:** `db65d1daa5757b52...`
- **Denominator integrity:** expected `50` · observed `50` · scored `50` · errored `0` · dropped `0` · duplicates `0` · malformed `0` · denominator inflation `0.00 pp`
- **Efficiency:** p50 `653.5 ms` · p95 `879.3 ms` · tokens/passed `5980.11` · latency/passed `853.057 ms` · cost/passed `$0.00798`
- **Integrity flags:** `NONE`

| Category | Strict N | Scored | Errored | Reproduced | Wilson 95% CI | Baseline | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adversarial` | 10 | 10 | 0 | 80.00% | [49.0%, 94.3%] | — | — |
| `multi_hop` | 10 | 10 | 0 | 70.00% | [39.7%, 89.2%] | — | — |
| `open_domain` | 10 | 10 | 0 | 70.00% | [39.7%, 89.2%] | — | — |
| `single_hop` | 10 | 10 | 0 | 90.00% | [59.6%, 98.2%] | — | — |
| `temporal` | 10 | 10 | 0 | 60.00% | [31.3%, 83.2%] | — | — |

## Run detail: `rag_memory_v2_vs_v1` (AgentMemory-RAG-64)

- **Verdict:** `DRIFT_DETECTED`
- **Pinned commit:** `c72e8b4011ad` · **SHA-256:** `0d424fbe1a5090d7...`
- **Denominator integrity:** expected `64` · observed `64` · scored `64` · errored `0` · dropped `0` · duplicates `0` · malformed `0` · denominator inflation `0.00 pp`
- **Efficiency:** p50 `514.2 ms` · p95 `695.3 ms` · tokens/passed `3618.57` · latency/passed `598.096 ms` · cost/passed `$0.00651`
- **Integrity flags:** `CLAIMED_OUTSIDE_95CI, PAIRED_DRIFT_SIGNIFICANT`
- **Paired bootstrap (n=64):** delta `+15.62 pp` · 95% CI `[+4.69 pp, +26.56 pp]` · `p=0.0090` · discordant `(repro_only=12, baseline_only=2)`

| Category | Strict N | Scored | Errored | Reproduced | Wilson 95% CI | Baseline | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `abstention` | 16 | 16 | 0 | 87.50% | [64.0%, 96.5%] | 75.00% | +12.50 pp |
| `fact_recall` | 16 | 16 | 0 | 87.50% | [64.0%, 96.5%] | 75.00% | +12.50 pp |
| `multi_hop_synthesis` | 16 | 16 | 0 | 81.25% | [57.0%, 93.4%] | 62.50% | +18.75 pp |
| `state_update` | 16 | 16 | 0 | 81.25% | [57.0%, 93.4%] | 62.50% | +18.75 pp |
