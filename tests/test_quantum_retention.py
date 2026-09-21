from omusa.environment_quantum import Environment
from omusa.job import SubJob


def _subjob(**overrides):
    kwargs = {
        "job_instance_id": 7,
        "job_id": 0,
        "subjob_id": 0,
        "num_qubits_used": 16,
        "qubits_used": list(range(16)),
    }
    kwargs.update(overrides)
    return SubJob(**kwargs)


def test_retention_contains_only_qubits_on_outgoing_edges():
    sj = _subjob(
        shared_qubits_out={4: 2, 9: 1},
        transferred_qubits_out={4: [3, 8], 9: [12]},
    )

    retained = Environment._retained_qubits_for_successors(sj)

    assert retained == {(7, 3), (7, 8), (7, 12)}
    assert len(retained) == sum(sj.shared_qubits_out.values()) == 3


def test_each_successor_releases_only_its_transferred_qubits():
    sj = _subjob(
        shared_qubits_out={4: 2, 9: 1},
        transferred_qubits_out={4: [3, 8], 9: [12]},
    )
    retained = Environment._retained_qubits_for_successors(sj)

    retained -= Environment._transferred_qubits_for_child(sj, 4)

    assert retained == {(7, 12)}


def test_old_specs_with_only_edge_weights_retain_disjoint_subsets():
    sj = _subjob(shared_qubits_out={4: 2, 9: 1})

    retained = Environment._retained_qubits_for_successors(sj)

    assert retained == {(7, 0), (7, 1), (7, 2)}
    assert len(retained) == 3
