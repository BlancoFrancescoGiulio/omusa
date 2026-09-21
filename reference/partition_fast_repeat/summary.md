# Milestone 4 — Separately trained OMUSA partitioners

Reduced-budget assessment: 10 core + 10 joint PPO updates per model; 64 final circuits in eight matched arrival streams. One training seed. These results assess this training budget and do not establish convergence or general superiority.

All entries use independently trained OMUSA core/joint policies; no other scheduler is evaluated.

| Partitioner | Mesh | ns/qubit-hop | Mean / median / max partition ms | Pipeline p95 ms | Service success | Normalized latency | Transfers |
|---|---|---:|---:|---:|---:|---:|---:|
| OMUSA | 3x3 | 100 | 1.789 / 1.010 / 25.791 | 7.927 | 0.625 | 4.509 | 388 |
| OMUSA | 3x3 | 5000 | 1.789 / 1.010 / 25.791 | 7.927 | 0.516 | 6.127 | 2 |
| WBCP | 3x3 | 100 | 12.799 / 1.639 / 581.889 | 23.263 | 0.594 | 4.618 | 557 |
| WBCP | 3x3 | 5000 | 12.799 / 1.639 / 581.889 | 23.263 | 0.344 | 6.608 | 44 |
| METIS | 3x3 | 100 | 2.019 / 1.178 / 35.522 | 6.042 | 0.703 | 3.895 | 319 |
| METIS | 3x3 | 5000 | 2.019 / 1.178 / 35.522 | 6.042 | 0.531 | 5.179 | 13 |
| CONTIGUOUS | 3x3 | 100 | 0.372 / 0.250 / 6.492 | 3.456 | 0.484 | 6.617 | 761 |
| CONTIGUOUS | 3x3 | 5000 | 0.372 / 0.250 / 6.492 | 3.456 | 0.375 | 6.440 | 2 |

Timing is uncached CPU wall time; simulation excludes that CPU delay. All methods use the same original gate corpus, original ideal latency, deadline law and arrival seeds. Timing samples are reused across hardware/cost points. Inspect learning.json and matched final batch results before drawing conclusions. A COMPLETE file marks completion of the entire configured protocol.
