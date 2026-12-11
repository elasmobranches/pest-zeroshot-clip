# `results/`

Recorded zero-shot classification outputs from `zeroshot.py` using `openai/clip-vit-base-patch32` with 57 life-stage prompts (`2025-06-21`, overall accuracy **906 / 1,591 = 56.9%**, mean confidence **0.325**).

## Files

| File | Description |
|---|---|
| `detailed_results.json` | Full per-image predictions, top-1 prompts, and confidence scores |
| `individual_results.csv` | Tabular per-image predictions (1,591 rows) |
| `summary_statistics.csv` | Per-class image counts, accuracy (%), and mean confidence |
| `results_summary.txt` | Plain-text summary report |

See the root [`README.md`](../README.md) for visual charts and the sorted per-class breakdown.
