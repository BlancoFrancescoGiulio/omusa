import json

from omusa.metrics_quantum import _offered_workload_metrics


def test_offered_load_uses_all_trace_jobs_and_fixed_arrival_span(tmp_path):
    trace = {
        "max_subjobs_per_job": 1,
        "jobs": [
            {
                "arrival_time": 0,
                "subjob_specs": [
                    {
                        "estimated_exec_time": 10,
                        "qubits_used": [0, 1],
                        "qubit_lifetimes": {"0": [0, 10], "1": [2, 8]},
                    }
                ],
            },
            {
                "arrival_time": 10,
                "subjob_specs": [
                    {"estimated_exec_time": 5, "qubits_used": [0]},
                    {"estimated_exec_time": 5, "qubits_used": [1]},
                ],
            },
        ],
    }
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))

    metrics = _offered_workload_metrics(path, 8, 4)

    # 10 + 6 lifetime-ns plus 2 * 5 fallback-ns.
    assert metrics["offered_execution_qubit_time"] == 26.0
    assert metrics["offered_load"] == 26.0 / 80.0
    assert metrics["offered_load_one_core_equivalent"] == 26.0 / 40.0
    assert metrics["max_subjobs_per_job_observed"] == 2
    assert metrics["subjob_limit_violation_jobs"] == 1
