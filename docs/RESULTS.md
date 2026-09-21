# Results, coverage and provenance

The artifact preserves available scientific outcomes, including unfavorable comparisons and incomplete configurations. No scores, rewards, circuit schedules or learning histories were edited to improve reported performance.

## Where to look

- `reference/<experiment>/summary.csv`: recorded experiment-wide metrics, where available.
- `<mesh>/<cost>ns/{core,joint}/best.pth`: selected categorical policy weights; `initial.pth` is the corresponding initialization.
- `{core,joint}/learning.json[.gz]`: training and validation curves.
- `<mesh>/<cost>ns/evaluation/*_evaluation.json.gz`: policy metrics, per-circuit outcomes and decision records. Small files remain plain JSON.
- `populations/*.pkl`: fixed circuit workloads; partition experiments organize these by method and split.
- `<method>/<mesh>/<cost>ns/[seed_<seed>/]test/`: partition evaluation details, summaries and replay traces.
- `reference/partition_assessment/comparisons.csv`: comparisons across matched streams and training replicas.
- `reference/index.json`: historical stage states and checkpoint/evaluation inventory.

The categorical archive also includes supplemental evaluation records in auxiliary directories. The paper extraction uses the canonical `<mesh>/<cost>ns/evaluation/` paths. The coherence archive has partial policy records for unfinished configurations; final comparisons require their summary and are omitted by the extractor until that summary exists.

## Historical export versus regeneration

`paper_data/` preserves the CSVs that were already exported for the manuscript. These represent the manuscript's saved analysis snapshot. `analysis/extract_results.py` recomputes tables from the archived raw records included here and writes them to `outputs/paper_data/`, with a new input-hash provenance file. By default it selects exactly the case/policy combinations named in the manuscript snapshot; this uses the raw records to recompute values, not to copy the exported numbers. `--scope available` instead includes later completed cases and writes a separate `outputs/available_data/` directory. Distributed input paths and population-file hashes differ after namespace migration.

The extractor uses the categorical and coherence archives plus `partition_assessment` and `partition_fast_repeat`, matching the manuscript analysis script. The first fast run and incomplete full partitioning run are supplied as additional evidence and are not silently substituted into these tables.

## Transformations

Selected state dictionaries (`best.pth`, `initial.pth`) retain their original bytes. Circuit objects were loaded and reserialized using the anonymous package namespace; attributes and circuit values are preserved. Text metadata was made portable by removing local absolute paths and project-specific naming. Large JSON files were compressed losslessly. `reference/provenance.json` records each original and distributed SHA-256 plus the transformation used.

Embedded hashes in historical metadata describe the original run. They may differ for migrated population files or anonymized text; the explicit distributed-file hashes in `reference/provenance.json` and `MANIFEST.json` identify this release. Historical source snapshots, source-control history, logs, duplicate job/counterexample exports, optimizer resumes and unrelated experiments are excluded. Complete evaluation JSON records retain the scientific detail represented by the duplicate exports.

New reproduction runs create new populations/configuration hashes and source snapshots. Use `outputs/` and a new run name. Do not point a sweep's `--resume` at `reference/`.

## Available experiment coverage

| Saved experiment | Status |
|---|---|
| Categorical sweep | All 49 stages complete |
| Coherence sweep | 47 complete; two unfinished |
| Full partitioning training | 11 complete; interrupted before the remaining stages |
| Fast partitioning comparison | All 29 stages complete |
| Three-seed partitioning assessment | All 77 stages complete |
| Repeated fast partitioning comparison | All 29 stages complete |

These are the stored experiment states. A historical `running` label does not mean a process is running in this release. See `reference/index.json` for the saved state of each experiment. Some reference folder names retain their original experiment identifiers; the public scripts use the names in the README.
