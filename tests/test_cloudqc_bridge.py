from types import SimpleNamespace

import numpy as np

from omusa.cloudqc_bridge import CloudQCSchedulingBridge
from omusa.job import SubJob


def _subjob(job_id):
    return SubJob(
        job_instance_id=job_id,
        job_id=job_id,
        subjob_id=0,
        num_qubits_used=2,
        qubits_used=[0, 1],
        estimated_exec_time=100,
        arrival_time=float(job_id),
        absolute_deadline=1000,
    )


def test_cloudqc_does_not_invent_serial_load_for_independent_qubit_reuse():
    env = SimpleNamespace(
        rq=[_subjob(0), _subjob(1), _subjob(2)],
        num_qcores=3,
        imminents={0, 1, 2},
        current_time=0.0,
        qcore_busy_until=[0.0, 0.0, 0.0],
        qcore_retained=[{}, {}, {}],
        effective_capacities=[4, 4, 4],
        mesh=None,
        teledata_cost=10,
    )

    action = CloudQCSchedulingBridge(SimpleNamespace()).build_action(env)

    # All cores really are tied. Keeping the tie is stronger than pretending
    # each planned task serially occupies an entire core.
    assert np.argmax(action[:, 1:], axis=1).tolist() == [0, 0, 0]
