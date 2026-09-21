# Tests run on this version

Tested on Linux with Python 3.10.12 and the packages in `requirements-tested.txt`.

| Check | Result |
|---|---|
| Experiment and distribution suite, before the disk-space fix | **160 passed** |
| Export tests after the disk-space fix | **5 passed**, including refusal before copying and cleanup after disk exhaustion |
| Included model files | All **302** loaded as feed-forward policies |
| Pretrained categorical scheduler | All 1,024 circuit outcomes matched the saved run |
| Pretrained coherence scheduler, 5,000 ns transfer cost | All 1,024 circuit outcomes matched the saved run |
| Pretrained fast-partitioning METIS model | All 64 circuit outcomes matched the saved run |
| Categorical sweep | Population checks, one update in each training stage, and final comparisons completed |
| Coherence sweep | Population checks, one update in each training stage, and final comparisons completed |
| Partitioning assessment | All 25 stages of a six-partitioner, one-mesh, one-cost smoke run completed; resume verified and skipped them |
| Fast partitioning | All 29 stages completed, using the full fast profile: eight cases and 10 updates per training stage; resume verified and skipped them |
| Paper analysis | 400 evaluations, 1,128 paired comparisons and 32 partition runs regenerated; all nine CSV tables matched the saved paper tables after normalizing input paths |
| Figures | Four paper figures regenerated; the README preview was rendered from the supplied framework PDF |
| Installation and export | Editable installation passed; archive and clean-folder exports passed the distribution tests |

The tests cover dependencies, qubit capacity and retention, communication costs, rewards, policy updates, partition validity, checkpoint selection and safe exports. Tests specific to the removed actor and diagnostic path were removed with that code. The DATE policy and experiment tests remain.

Run the tests yourself:

```bash
python -m pytest -q
```

The small scheduler sweeps used included circuit populations. The partitioning runs generated their own circuits. Full 300-update training was not repeated. Upstream Qiskit deprecation warnings and a host CUDA-driver warning appeared during CPU tests; no tests failed.
