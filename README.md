<div align="center">

# OMUSA
### Online scheduling for multi-core quantum computers

**Code, trained models and results for DATE 2027**

[Get started](#get-started) · [Run the experiments](#run-the-experiments) · [Browse the results](#browse-the-results) · [Code guide](docs/IMPLEMENTATION.md)

</div>

OMUSA decides **which ready subcircuit runs next and on which quantum core**. It makes these decisions as circuits arrive, while respecting circuit dependencies, available qubits and communication delays.

The scheduler uses small feed-forward networks trained with PPO. Training happens offline; scheduling happens online. You can run the included trained models without training them again.

[![OMUSA: incoming circuits are partitioned, ready subcircuits are scheduled, and unfinished work returns to the queue.](assets/omusa-framework.png)](omusa_framework.pdf)

<p align="center"><a href="omusa_framework.pdf">Open the framework figure as a PDF</a></p>

## Get started

You need **Linux, Python 3.10 and a CPU**. No GPU or quantum hardware is required. The files take about 1 GB; leave extra space for Python packages and new results.

Run these commands from this directory:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-tested.txt
python -m pip install -e '.[partitioning,test]'
```

Keep the source folder in place after installation. The scripts read its configuration files and circuit generators.

### Try a trained scheduler

```bash
python scripts/evaluate_pretrained.py --out outputs/first-run.json
```

This runs the trained 3×3 scheduler on 32 held-out circuits. It prints the completion rate, deadline-miss rate and latency. The JSON file also contains each circuit's result. **`archived_outcomes_match: true`** means these outcomes match the saved experiment.

Add `--full` to evaluate all 1,024 circuits in this case. Use a new output filename each time.

<details>
<summary><strong>Try the coherence objective or a different partitioner</strong></summary>

```bash
python scripts/evaluate_pretrained.py --experiment coherence \
  --cost 5000 --out outputs/coherence.json

python scripts/evaluate_pretrained.py --experiment partition-fast \
  --partitioner METIS --full --out outputs/partition-metis.json
```

Use `--help` to see the mesh, cost and training-seed options.

</details>

### Check the installation

```bash
python scripts/verify_artifact.py
python -m pytest -q
```

The first command checks the downloaded files. The second tests scheduling, training, partitioning and export behavior. See [test results](docs/TESTING.md).

## Run the experiments

| Experiment | Command |
|---|---|
| Latency and deadline sweep | `python scripts/run_omusa_categorical_sweep.py --out outputs/categorical --resume` |
| Execution time and qubit idle-time sweep | `python scripts/run_omusa_coherence_sweep.py --out outputs/coherence --resume` |
| Fast partitioning comparison | `python scripts/run_partitioning_fast.py --out outputs/partition-fast --resume` |
| Partitioning comparison with three training seeds | `python scripts/run_partitioning_assessment.py --assessment --out outputs/partition-assessment --resume` |
| Full partitioning training | `python scripts/run_partitioning_assessment.py --out outputs/partition-full --resume` |

These commands train new models. **Start with the pretrained example above.** Full sweeps take substantially longer. The fast partitioning comparison uses 10 training updates per stage; the full protocol uses 300. [Experiment settings](docs/PROTOCOLS.md) lists the workloads, seeds and budgets.

Use `--dry-run` to preview either scheduler sweep, or `--plan-only` for partitioning. `--resume` continues a run with the same code and settings. Keep new results under `outputs/`; keep `reference/` unchanged.

For a small training-and-evaluation check:

```bash
python scripts/run_partitioning_assessment.py --smoke \
  --meshes 3x3 --costs 100 --partitioners OMUSA WBCP METIS CONTIGUOUS \
  --out outputs/partition-smoke --resume
```

## Browse the results

**Rebuild the paper's tables and figures without training:**

```bash
python analysis/extract_results.py
python analysis/plot_figures.py
```

Find the new tables in `outputs/paper_data/` and the figures in `outputs/paper_data/figures/`.

| Folder | What's inside |
|---|---|
| [paper_data/](paper_data/) | The paper's saved tables and figures |
| [reference/](reference/) | Trained models, circuit workloads and detailed results |
| [src/omusa/](src/omusa/) | Scheduler, feed-forward policies, simulator and partitioners |
| [tests/](tests/) | Executable checks |

The categorical sweep, fast partitioning runs and three-seed assessment are complete. The archived coherence sweep and full partitioning run are **partial**. [Results and coverage](docs/RESULTS.md) explains exactly what is included.

Read latency together with completion and deadline misses: a scheduler that drops difficult circuits can appear faster. Qubit idle time is a scheduling measure, not a physical fidelity estimate.

---

[Implementation](docs/IMPLEMENTATION.md) · [Experiment settings](docs/PROTOCOLS.md) · [Test results](docs/TESTING.md) · [Anonymous distribution](docs/DISTRIBUTION.md)

MIT licensed. See [LICENSE](LICENSE) and the [Q-gen license](qgen/LICENSE.txt).
