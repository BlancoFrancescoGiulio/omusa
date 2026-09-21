# Experimental protocols

## Common scheduler sweep

| Setting | Value |
|---|---|
| Meshes | 3×3, 4×4, 6×6, 8×8 |
| Transfer costs | 100, 500, 1,000, 5,000 ns per qubit-hop |
| Physical capacity | 32 qubits/core; communication qubits reserved per neighboring link |
| Scheduling period | 20,000 ns |
| Core / joint PPO updates | 300 / 300 |
| Workloads × stochastic replicas per update | 4 × 4 |
| Learning rate / PPO epochs / minibatch / clip / entropy | 0.0003 / 4 / 512 / 0.2 / 0.01 |
| Training RNG | 6001 |
| Circuit seeds: training / validation / diagnostic / final | 61001 / 71001 / 81001 / 91001 |
| Validation / final arrival seed | 71002 / 91002, plus stream offset |
| Validation selection | Highest validation reward; never final-test reward |

The workload scales by cores / 9. Training jobs per workload are 8, 15, 32 and 57; final jobs per stream are 32, 57, 128 and 228, respectively. Each full evaluation uses 32 independent arrival streams. The training population has 2,000 circuits; the largest mesh requires 456 validation and 7,296 final-test circuits, plus 512 reserved diagnostic circuits. Fingerprints enforce disjoint splits.

All transfer costs of a mesh use matched circuits and arrival seeds. Tests include initial/untrained policies, heuristic baselines and cross-cost model swaps. Some archived runs predate later baseline additions; consult evaluation filenames and `coverage.csv` rather than assuming every baseline is present everywhere. There is one training seed per scheduler sweep configuration.

## Objectives and units

The categorical sweep's `latency` objective uses the resolved latency/deadline settings in `configs/experiments/omusa_categorical.yaml`. The paper export calls this experiment `response`; that historical label refers to this sweep, not to the separate `response_time` training objective accepted by the trainer.

For the coherence objective, let D be execution finish minus first start, I the circuit ideal latency bounded below by 1 ns, S the sum of idle gaps of all participating logical qubits, and Q their count. With A = S / max(Q, 1), the completion reward is:

```text
(1 - stall_weight) * I / max(D, I) - stall_weight * A / (I + A)
```

The default stall weight is 0.5. Idle gaps are computed from unions of each logical qubit's actual execution intervals. Queueing before first use and time after final use do not count. Transfers are time without computation and contribute through the gap. S has units qubit·ns; A has units ns averaged over participating qubits. In reported field names, `qubit_stall_time_ns` represents S and `mean_qubit_stall_ns` represents A.

The completion reward excludes arrival time and deadline slack. Deadlines still govern drops, and dropped jobs retain their penalty. Completed-only aggregates must therefore be read with offered-job completion and miss rates. A zero completed-only aggregate when no jobs complete is an implementation convention, not evidence of zero physical delay.

## Partitioning protocols

Each partitioner is prepared on the same original circuits, then receives its own core and joint policy training. Original ideal latency and matched arrival streams keep deadline conditions independent of the selected partitions. The common SubJob cap is nine distinct qubits. Final-corpus partition timing uses three repetitions and deterministic-signature checks.

| Profile | Partitioners | Meshes | Costs | Updates per stage | Seeds | Final circuits / streams |
|---|---|---|---|---:|---|---|
| Fast | OMUSA, WBCP, METIS, CONTIGUOUS | 3×3 | 100, 5000 | 10 | 6001 | 64 / 8 |
| Assessment | Same four | 3×3 | 100, 5000 | 30 | 6001–6003 | 256 / 32 |
| Full | Above plus LDG, HEAVY_EDGE | 3×3, 6×6 | 100, 5000 | 300 | 6001 | 1024 / 32 and 4096 / 32 |

The full run's stored evidence is incomplete. The complete fast and assessment profiles are useful independent experiments with their own budgets; they must not be relabeled as completed full training.

The current trainer permits the initial policy to remain the best checkpoint if validation does not improve, and validates the final update even when it is not divisible by ten. Some older stored runs predate this selection correction. Their weights and results are retained as recorded. `selection.json`, where available, identifies the chosen update; selecting update zero is valid and should be reported.

## Statistical interpretation

Scheduler comparisons resample complete arrival streams for percentile bootstrap intervals, preserving within-stream dependence. They do not estimate uncertainty across independent policy training seeds. The partition assessment includes three training seeds and matched stream comparisons. Refer to the included comparison tables for the reported interval construction; do not treat repeated timing samples as training replicas.

Python partition and materialization times are host measurements. They are not injected into quantum execution timestamps. The separate serial-worker estimates expose preprocessing overhead under arrivals, without claiming that the simulated scheduler is a hardware-real-time controller.
