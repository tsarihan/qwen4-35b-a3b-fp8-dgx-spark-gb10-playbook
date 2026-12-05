# Results

All measured on one DGX Spark (GB10), `Qwen/Qwen4-35B-A3B-FP8`, recipe commit `76bb567`.

| file | test | lane | date |
|---|---|---|---|
| `sweep-ladder.json` | concurrency 1/2/4/5, 512 out tokens, unique prompts, temp 0 | 262K, parallel 5 | 2026-12-04 |
| `decode-single-stream.json` | one stream, 2,048 tokens (all thinking), short prompt | 262K, parallel 5 | 2026-12-04 |
| `niah-5needle.json` | 5 needles at 10/30/50/70/90% depth, 4K–245K | 262K, parallel 5 | 2026-12-04 |
| `needle-1m.json`, `needle-1m.log` | 2 needles (3%, 96%), 1,043,900-token prompt, cold then cached | 1M, parallel 1 (`scripts/serve-1m.sh`) | 2026-12-04 |

`scripts/qwen4_tests.py` writes `<test>-<TAG>.json`; files here were renamed for readability.
