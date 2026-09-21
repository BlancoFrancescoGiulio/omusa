# Milestone 4 — Separately trained OMUSA partitioners

Reduced-budget assessment: 10 core + 10 joint PPO updates per model; 64 final circuits in eight matched arrival streams. One training seed. These results assess this training budget and do not establish convergence or general superiority.

All entries use independently trained OMUSA core/joint policies; no other scheduler is evaluated.

| Partitioner | Mesh | ns/qubit-hop | Mean / median / max partition ms | Pipeline p95 ms | Service success | Normalized latency | Transfers |
|---|---|---:|---:|---:|---:|---:|---:|
| OMUSA | 3x3 | 100 | 1.597 / 0.980 / 25.184 | 5.233 | 0.625 | 4.509 | 388 |
| OMUSA | 3x3 | 5000 | 1.597 / 0.980 / 25.184 | 5.233 | 0.516 | 6.127 | 2 |
| WBCP | 3x3 | 100 | 12.779 / 1.770 / 579.628 | 23.531 | 0.594 | 4.618 | 557 |
| WBCP | 3x3 | 5000 | 12.779 / 1.770 / 579.628 | 23.531 | 0.344 | 6.608 | 44 |
| METIS | 3x3 | 100 | 2.011 / 1.167 / 35.259 | 6.053 | 0.703 | 3.895 | 319 |
| METIS | 3x3 | 5000 | 2.011 / 1.167 / 35.259 | 6.053 | 0.531 | 5.179 | 13 |
| CONTIGUOUS | 3x3 | 100 | 0.345 / 0.233 / 5.954 | 3.369 | 0.484 | 6.617 | 761 |
| CONTIGUOUS | 3x3 | 5000 | 0.345 / 0.233 / 5.954 | 3.369 | 0.375 | 6.440 | 2 |

Timing is uncached CPU wall time; simulation excludes that CPU delay. All methods use the same original gate corpus, original ideal latency, deadline law and arrival seeds. Timing samples are reused across hardware/cost points. Inspect learning.json and matched final batch results before drawing conclusions. A COMPLETE file marks completion of the entire configured protocol.
