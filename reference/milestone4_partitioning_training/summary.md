# Milestone 4 — Separately trained OMUSA partitioners

All entries use independently trained OMUSA core/joint policies; no other scheduler is evaluated.

| Partitioner | Mesh | ns/qubit-hop | Mean / median / max partition ms | Pipeline p95 ms | Service success | Normalized latency | Transfers |
|---|---|---:|---:|---:|---:|---:|---:|
| OMUSA | 3x3 | 100 | 1.180 / 0.863 / 607.170 | 3.872 | 0.791 | 5.264 | 3040 |
| OMUSA | 3x3 | 5000 | 1.180 / 0.863 / 607.170 | 3.872 | 0.711 | 6.088 | 62 |
| OMUSA | 6x6 | 100 | 1.059 / 0.815 / 760.074 | 3.897 | 0.827 | 5.257 | 14021 |

Timing is uncached CPU wall time; simulation excludes that CPU delay. All methods use the same original gate corpus, original ideal latency, deadline law and arrival seeds. Timing samples are reused across hardware/cost points. Inspect learning.json and matched final batch results before drawing conclusions. A COMPLETE file marks completion of the entire configured protocol.
