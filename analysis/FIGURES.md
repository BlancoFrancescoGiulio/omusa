# Figure inputs

Run `extract_results.py` before `plot_figures.py`. Generated vector PDFs are written under `outputs/paper_data/figures/`.

| Figure | Input / interpretation |
|---|---|
| `response_sweep.pdf` | `metrics.csv`: deadline misses and completion rates of the categorical latency/deadline sweep |
| `cross_cost.pdf` | `metrics.csv`: cross-cost policy tests |
| `coherence_common.pdf` | `common_completion.csv`: duration/stall comparisons on commonly completed circuits |
| `pipeline.pdf` | Schematic of circuit arrivals, partitioning, policy decisions and execution |

Missing cases remain missing; the plotting script does not impute absent results. Baseline labels marked with an asterisk indicate adaptations to the common simulator. All generated plots are vector PDF and can be regenerated from the included source.
