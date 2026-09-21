"""
OMUSA Quantum — Job and SubJob data structures.

In OMUSA Quantum:
- A Job represents a quantum circuit instance.
- A SubJob represents a clustered circuit partition (subgraph) extracted from the circuit DAG.
- Hardware is a homogeneous multi-core quantum processor (Q-cores).
- Inter-core communication is modeled as teledata transfer cost.
- There is no external quantum memory (DRAM equivalent).
"""


class Job:
    """Represents a quantum circuit instance to be scheduled.

    In classical OMUSA this was a DNN model instance with per-layer latencies.
    Now it is a quantum circuit described by a DAG of subgraphs (SubJobs).
    """

    def __init__(
        self,
        job_id,
        num_logical_qubits,
        circuit_depth,
        min_latency,
        num_subjobs,
        dag_edges=None,
    ):
        self.job_id = job_id
        self.num_logical_qubits = num_logical_qubits
        self.circuit_depth = circuit_depth
        self.min_latency = min_latency
        self.num_subjobs = num_subjobs
        self.dag_edges = dag_edges if dag_edges is not None else []

    # Legacy compatibility alias used in reward computations
    @property
    def num_layers(self):
        return self.num_subjobs

    def __str__(self):
        return (
            f"Job(job_id={self.job_id}, qubits={self.num_logical_qubits}, "
            f"depth={self.circuit_depth}, min_latency={self.min_latency:.1f}, "
            f"num_subjobs={self.num_subjobs})"
        )


class SubJob:
    """Represents a clustered circuit partition (subgraph) scheduled on a Q-core.

    In classical OMUSA this was a single DNN layer mapped to an accelerator.
    Now it is a cluster of quantum gates mapped to a single Q-core.
    """

    def __init__(
        self,
        job_instance_id,
        job_id,
        subjob_id,
        topological_rank=0.0,
        num_qubits_used=1,
        qubits_used=None,
        estimated_exec_time=1.0,
        comm_edges_out=0,
        relative_deadline=1e6,
        absolute_deadline=1e6,
        arrival_time=0,
        dependencies=None,
        children=None,
        is_last=False,
        start_time=None,
        finish_time=None,
        qcore_id=None,
        retained_until=None,
        owner=0,
        target_slasr=1,
        is_hrt=False,
        shared_qubits_out=None,
        transferred_qubits_out=None,
        qubit_lifetimes=None,
        # --- Whole-Circuit Allocation (WCA) fields ---
        wca_assigned=False,
        wca_pred_sjids=None,
        wca_succ_sjids=None,
        wca_sqo_sjid=None,
        # --- Whole-Circuit Allocation v2 fields ---
        is_wca2_circuit=False,
        wca2_num_logical_qubits=0,
        wca2_selected_cores=None,
        wca2_qubit_allocation=None,
        wca2_internal_assignments=None,
    ):
        self.job_instance_id = job_instance_id
        self.job_id = job_id
        self.subjob_id = subjob_id
        self.topological_rank = topological_rank
        self.num_qubits_used = num_qubits_used
        self.qubits_used = qubits_used if qubits_used is not None else []
        self.estimated_exec_time = estimated_exec_time
        self.comm_edges_out = comm_edges_out
        self.relative_deadline = relative_deadline
        self.absolute_deadline = absolute_deadline
        self.arrival_time = arrival_time
        self.dependencies = dependencies if dependencies is not None else []
        self.children = children if children is not None else []
        self.is_last = is_last
        self.start_time = start_time
        self.finish_time = finish_time
        self.qcore_id = qcore_id
        self.retained_until = retained_until
        self.owner = owner
        self.target_slasr = target_slasr
        # shared_qubits_out: {rq_idx_of_child: num_shared_qubits}
        # Tracks how many qubits flow to each direct successor.
        self.shared_qubits_out = (
            shared_qubits_out if shared_qubits_out is not None else {}
        )
        # transferred_qubits_out: {rq_idx_of_child: [logical_qubit_indices]}
        # Identifies the exact subset that must remain allocated for each edge.
        self.transferred_qubits_out = (
            transferred_qubits_out if transferred_qubits_out is not None else {}
        )
        # qubit_lifetimes maps logical qubit -> (relative_first_use,
        # relative_release). Missing entries are treated conservatively as
        # occupying the whole SubJob execution interval.
        self.qubit_lifetimes = qubit_lifetimes if qubit_lifetimes is not None else {}
        self.is_hrt = is_hrt
        # WCA fields: stable DAG info (subjob_ids, not rq_idx) for bulk execution.
        # Set at arrival; survive deepcopy; never need rq-index remapping.
        self.wca_assigned = wca_assigned  # True once core is reserved in WCA mode
        self.wca_pred_sjids = wca_pred_sjids or []  # predecessor subjob_ids (stable)
        self.wca_succ_sjids = wca_succ_sjids or []  # successor subjob_ids (stable)
        self.wca_sqo_sjid = wca_sqo_sjid or {}  # {succ_sjid: n_shared_qubits}
        self.is_wca2_circuit = is_wca2_circuit
        self.wca2_num_logical_qubits = wca2_num_logical_qubits
        self.wca2_selected_cores = wca2_selected_cores or []
        self.wca2_qubit_allocation = wca2_qubit_allocation or {}
        self.wca2_internal_assignments = wca2_internal_assignments or {}

    # --- Legacy compatibility aliases ---

    @property
    def layer_id(self):
        """Legacy alias: layer_id -> subjob_id."""
        return self.subjob_id

    @layer_id.setter
    def layer_id(self, value):
        self.subjob_id = value

    @property
    def sa_id(self):
        """Legacy alias: sa_id -> qcore_id."""
        return self.qcore_id

    @sa_id.setter
    def sa_id(self, value):
        self.qcore_id = value

    def __str__(self):
        return (
            f"SubJob(inst={self.job_instance_id}, job={self.job_id}, "
            f"sj={self.subjob_id}, qubits={self.num_qubits_used}, "
            f"exec_t={self.estimated_exec_time:.1f}, "
            f"rank={self.topological_rank:.2f}, "
            f"qcore={self.qcore_id})"
        )
