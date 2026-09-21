# Milestone 4 — Separately trained OMUSA partitioners

Separate OMUSA core/joint policies are trained for each partitioner, hardware/cost point and seed. No other scheduler is evaluated.

Budget: 30 core + 30 joint PPO updates; training seeds [6001, 6002, 6003]; 32 matched final arrival streams per case.

| Partitioner | Mesh | ns/qubit-hop | Seed | Mean / median / max partition ms | Pipeline p95 ms | Service success | Normalized latency | Transfers | Selected core / joint update |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OMUSA | 3x3 | 100 | 6001 | 1.228 / 0.928 / 108.511 | 4.611 | 0.723 | 4.657 | 1422 | 30 / 30 |
| OMUSA | 3x3 | 100 | 6002 | 1.228 / 0.928 / 108.511 | 4.611 | 0.738 | 4.967 | 270 | 20 / 30 |
| OMUSA | 3x3 | 100 | 6003 | 1.228 / 0.928 / 108.511 | 4.611 | 0.762 | 4.747 | 543 | 0 / 30 |
| OMUSA | 3x3 | 5000 | 6001 | 1.228 / 0.928 / 108.511 | 4.611 | 0.527 | 6.829 | 11 | 0 / 0 |
| OMUSA | 3x3 | 5000 | 6002 | 1.228 / 0.928 / 108.511 | 4.611 | 0.461 | 7.091 | 14 | 0 / 0 |
| OMUSA | 3x3 | 5000 | 6003 | 1.228 / 0.928 / 108.511 | 4.611 | 0.523 | 7.017 | 8 | 10 / 10 |
| WBCP | 3x3 | 100 | 6001 | 3.046 / 1.716 / 27.328 | 17.180 | 0.711 | 5.067 | 293 | 20 / 30 |
| WBCP | 3x3 | 100 | 6002 | 3.046 / 1.716 / 27.328 | 17.180 | 0.715 | 4.663 | 1903 | 0 / 10 |
| WBCP | 3x3 | 100 | 6003 | 3.046 / 1.716 / 27.328 | 17.180 | 0.551 | 5.600 | 1435 | 30 / 0 |
| WBCP | 3x3 | 5000 | 6001 | 3.046 / 1.716 / 27.328 | 17.180 | 0.598 | 5.784 | 42 | 0 / 0 |
| WBCP | 3x3 | 5000 | 6002 | 3.046 / 1.716 / 27.328 | 17.180 | 0.535 | 5.803 | 93 | 30 / 0 |
| WBCP | 3x3 | 5000 | 6003 | 3.046 / 1.716 / 27.328 | 17.180 | 0.434 | 6.775 | 140 | 30 / 20 |
| METIS | 3x3 | 100 | 6001 | 1.399 / 1.184 / 9.200 | 5.832 | 0.730 | 4.641 | 505 | 30 / 30 |
| METIS | 3x3 | 100 | 6002 | 1.399 / 1.184 / 9.200 | 5.832 | 0.766 | 4.450 | 620 | 0 / 20 |
| METIS | 3x3 | 100 | 6003 | 1.399 / 1.184 / 9.200 | 5.832 | 0.770 | 4.434 | 584 | 20 / 20 |
| METIS | 3x3 | 5000 | 6001 | 1.399 / 1.184 / 9.200 | 5.832 | 0.629 | 5.843 | 29 | 0 / 0 |
| METIS | 3x3 | 5000 | 6002 | 1.399 / 1.184 / 9.200 | 5.832 | 0.637 | 5.336 | 57 | 20 / 0 |
| METIS | 3x3 | 5000 | 6003 | 1.399 / 1.184 / 9.200 | 5.832 | 0.605 | 5.765 | 38 | 30 / 30 |
| CONTIGUOUS | 3x3 | 100 | 6001 | 0.256 / 0.235 / 1.318 | 3.054 | 0.738 | 5.459 | 1653 | 30 / 10 |
| CONTIGUOUS | 3x3 | 100 | 6002 | 0.256 / 0.235 / 1.318 | 3.054 | 0.758 | 5.242 | 1433 | 0 / 20 |
| CONTIGUOUS | 3x3 | 100 | 6003 | 0.256 / 0.235 / 1.318 | 3.054 | 0.648 | 6.193 | 2681 | 0 / 10 |
| CONTIGUOUS | 3x3 | 5000 | 6001 | 0.256 / 0.235 / 1.318 | 3.054 | 0.266 | 6.306 | 5 | 30 / 0 |
| CONTIGUOUS | 3x3 | 5000 | 6002 | 0.256 / 0.235 / 1.318 | 3.054 | 0.320 | 7.536 | 3 | 30 / 20 |
| CONTIGUOUS | 3x3 | 5000 | 6003 | 0.256 / 0.235 / 1.318 | 3.054 | 0.188 | 6.359 | 5 | 20 / 10 |

## Matched differences versus OMUSA streaming

Positive values favor the alternative. Service-success differences are percentage points. Each comparison appears only after all requested seeds finish for both methods.

| Alternative | Mesh | ns/qubit-hop | Metric | Mean difference | Exploratory 95% interval |
|---|---|---:|---|---:|---:|
| WBCP | 3x3 | 100 | service_success_ratio | -8.203 | [-19.932, 0.781] |
| WBCP | 3x3 | 100 | reward | -0.204 | [-0.461, -0.002] |
| METIS | 3x3 | 100 | service_success_ratio | 1.432 | [-0.651, 4.036] |
| METIS | 3x3 | 100 | reward | 0.045 | [-0.009, 0.108] |
| CONTIGUOUS | 3x3 | 100 | service_success_ratio | -2.604 | [-10.293, 3.516] |
| CONTIGUOUS | 3x3 | 100 | reward | -0.061 | [-0.273, 0.090] |
| WBCP | 3x3 | 5000 | service_success_ratio | 1.823 | [-8.203, 10.420] |
| WBCP | 3x3 | 5000 | reward | 0.070 | [-0.171, 0.266] |
| METIS | 3x3 | 5000 | service_success_ratio | 11.979 | [6.510, 17.188] |
| METIS | 3x3 | 5000 | reward | 0.313 | [0.169, 0.462] |
| CONTIGUOUS | 3x3 | 5000 | service_success_ratio | -24.609 | [-35.286, -14.320] |
| CONTIGUOUS | 3x3 | 5000 | reward | -0.594 | [-0.842, -0.356] |

Intervals resample matched training seeds and whole arrival streams; the same test corpus is reused across seeds, not counted as additional unique circuits. Three training seeds provide limited uncertainty resolution. An interval containing zero does not establish equivalence. This budget does not establish convergence or best-achievable performance.

Timing is uncached CPU wall time; simulation excludes that CPU delay. All methods use the same original gate corpus, original ideal latency, deadline law and arrival seeds. Timing samples are reused across training seeds and hardware/cost points, not independent timing replications. Inspect learning.json and selected updates before drawing conclusions. A COMPLETE file marks completion of the entire configured protocol.
