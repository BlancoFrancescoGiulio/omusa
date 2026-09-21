# Implementation guide

## Online scheduling loop

1. A circuit arrives with an arrival time and deadline. The workload generator or a saved trace provides its gate DAG.
2. A partitioner converts the DAG into ordinary SubJobs with qubit identities, execution estimates and dependency edges.
3. At each scheduling period, the environment identifies ready SubJobs and constructs policy features and feasible-core masks.
4. The categorical policy selects a core and, in joint mode, a priority. The environment enforces capacity, predecessor completion, retained-qubit ownership and communication-link availability.
5. Executions and transfers advance the simulated clock. Completions and drops produce metrics and rewards; the next decision uses the updated state.

The policy is trained offline. Its execution-time decisions do not have access to future arrivals. This is a software simulation of an online scheduler, not an implementation of a quantum-device control stack.

## Code map

| Component | File | Responsibility |
|---|---|---|
| Simulator | `src/omusa/environment_quantum.py` | Queue, dispatch, execution, retention, admission, deadlines and accounting |
| Circuit structures | `src/omusa/job.py` | Job and SubJob state |
| Circuit pipeline | `src/omusa/quantum_circuit.py` | Gate DAGs, partition materialization and circuit populations |
| Circuit generation | `src/omusa/qgen_adapter.py` | Deterministic, bounded Q-gen construction |
| Mesh | `src/omusa/mesh_topology.py` | Routes, hop costs and link contention |
| Categorical policy | `src/omusa/categorical.py` | Feasible-action distributions, placement/priority actor–critics and PPO |
| Training | `scripts/train_omusa_categorical.py` | Sampled workloads, paired rollouts, validation and checkpoints |
| Evaluation | `scripts/evaluate_omusa_categorical.py` | Matched policy comparisons and stream bootstrap |
| Coherence accounting | `src/omusa/coherence.py` | Per-qubit interval unions, idle gaps and duration/stall reward |
| Partitioning | `src/omusa/partitioners/` | Gate-DAG and windowed partition methods |
| Partition assessment | `src/omusa/partitioning_assessment.py` | Fingerprints, feasibility, timing and overhead estimates |
| Replayable workloads | `src/omusa/workload_trace.py` | Trace serialization and deterministic replay |

The categorical training script exposes `make_config`, `episode` and `evaluate`. `scripts/evaluate_pretrained.py` is a complete example of constructing the simulator, loading a state dictionary and evaluating a held-out workload. It uses the saved configuration and populations to preserve experimental conditions. For a new application, supply circuit DAGs through the trace/pipeline APIs, with the same timing and qubit-identity conventions.

## Baseline and partitioner boundaries

The baselines run in the same simulator with common capacity, traffic and deadline constraints. They are implementation-level adaptations; their results should not be interpreted as reproductions of every assumption of the source papers.

| Method | Implemented scope |
|---|---|
| EDF, SJF, FCFS, random | Ready-queue ordering and placement through the common simulator |
| LocalityGuide, BootstrapGuide | Handcrafted placement references, excluded from categorical PPO optimization |
| OS-DQC variants | Ordering and placement adaptations in `osdqc.py` |
| CloudQC | Network-aware placement bridge in `cloudqc_bridge.py` |
| Kaur | Ordering/static-allocation adaptations in `kaur.py` and `partitioners/kaur_skewed.py` |
| DEHAINI_SA_FAST | Bounded online simulated annealing in `dehaini_sa.py`; availability varies across archived sweep cases |
| OMUSA partitioner | Streaming density/affinity heuristic with dependency-safe merging; inspired by streaming partitioning, not FENNEL's exact objective |
| CONTIGUOUS | Topological next-fit packing under a distinct-qubit cap |
| LDG | Predecessor affinity and occupancy penalty adapted to distinct-qubit capacity, with a cycle guard |
| HEAVY_EDGE | Bounded acyclic heavy-edge coarsening, without a full multilevel refinement pipeline |
| METIS | Native external METIS on a weighted gate graph, followed by capacity/acyclic fragmentation |
| WBCP | Windowed qubit allocation with history-weighted proposals and cut-plus-migration acceptance, followed by the common SubJob adapter |

WBCP uses 128-two-qubit-gate windows and bounded exact-cardinality improving swaps. Nonlocal two-qubit gates remain atomic ordinary SubJob operations in the adapter. Remote-gate execution, ILP network embedding and optimal-window search from the referenced allocation formulation are not implemented. Gate-level dynamic-control semantics and calibrated quantum noise are outside this simulator's scope.

## DATE policy

The DATE experiments use `CategoricalActorCritic` in `categorical.py`. Its core-placement actor and optional priority actor are feed-forward networks with two hidden layers and tanh activations. PPO trains these networks; candidate masks prevent invalid choices. The included checkpoints all use this architecture.

`simulation.py` provides the heuristic actions used for comparisons. `guided_exploration.py` contains the handcrafted guide baselines used during evaluation; these guides do not provide training losses in the DATE protocol.

The four experiment entry points are the two scheduler sweeps, `run_partitioning_assessment.py` and `run_partitioning_fast.py`. The fast entry point selects the shorter budget of the same partitioning implementation.
