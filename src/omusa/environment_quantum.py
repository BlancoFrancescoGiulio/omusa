"""
OMUSA Quantum — Scheduling Environment.

This module implements the quantum scheduling environment for OMUSA Quantum.
It replaces the classical multi-accelerator / DRAM-bandwidth environment with
a homogeneous multi-Q-core quantum processor model.

Key differences from classical OMUSA environment:
- Hardware: homogeneous Q-cores with finite qubit capacity (no heterogeneous SAs)
- No DRAM bandwidth simulation — replaced by inter-core teledata cost
- SubJobs have DAG dependencies (not just linear chains)
- Q-cores can run multiple SubJobs in parallel if total qubits fit
- Qubit stall/retention modeled when finished SubJobs wait for successors

The API is preserved: step(), reset(), encode_state(), new_jobs_arrival()
so that the existing RL training pipeline works with minimal changes.
"""

from copy import deepcopy
from collections import defaultdict
import math

import numpy as np

from omusa.job import Job, SubJob
from omusa.deadline_policy import relative_deadline as compute_relative_deadline
from omusa.quantum_circuit import QuantumCircuitGenerator
from omusa.mesh_topology import MeshTopology
from omusa.workload_trace import load_workload_trace, materialize_trace_job

MAX_RQ_SIZE = 192  # 400 #400 #192


class Environment:
    """Quantum scheduling environment for OMUSA Quantum."""

    def __init__(
        self,
        config,
        seed=None,
        # Legacy kwargs accepted for compatibility but ignored:
        bandwidth=None,
        use_sa_assignement_heuristic=False,
        training_mode=False,
    ):
        self.next_job_instance_id = 0
        self.training_mode = training_mode

        # === Q-core hardware model ===
        self.num_qcores = config.num_qcores
        self.qcore_capacity = config.qcore_capacity  # physical qubits per core
        self.max_logical_qubits = getattr(config, "max_logical_qubits", 50)
        self.generator_max_logical_qubits = getattr(
            config, "generator_max_logical_qubits", self.max_logical_qubits
        )
        self.teledata_cost = getattr(
            config, "teledata_cost", 5_000
        )  # ns per qubit per hop
        self.deferred_orphan_teledata_enabled = bool(
            getattr(config, "deferred_orphan_teledata_enabled", False)
        )

        # Inter-core transfer failure model (set from config, activated via set_teledata_failure_mode)
        self._teledata_success_prob = getattr(config, "teledata_success_prob", 0.3)

        # Legacy alias so old code referencing num_sas still works
        self.num_sas = self.num_qcores

        # === 2D Mesh Topology ===
        mesh_rows = getattr(config, "mesh_rows", 0)
        mesh_cols = getattr(config, "mesh_cols", 0)
        if mesh_rows > 0 and mesh_cols > 0:
            self.mesh = MeshTopology(
                rows=mesh_rows,
                cols=mesh_cols,
                comm_qubits_per_link=getattr(config, "comm_qubits_per_link", 1),
                teledata_cost_per_qubit=self.teledata_cost,
                routing_algorithm=getattr(config, "routing_algorithm", "xy"),
                contention_policy=getattr(
                    config, "contention_policy", "scheduling_order"
                ),
            )
            assert (
                self.mesh.num_cores == self.num_qcores
            ), f"mesh_rows×mesh_cols={self.mesh.num_cores} != num_qcores={self.num_qcores}"
            # Pre-compute per-core effective capacity (after comm qubit reservation)
            self.effective_capacities = [
                self.mesh.effective_capacity(c, self.qcore_capacity)
                for c in range(self.num_qcores)
            ]
        else:
            # Flat topology fallback (no mesh — legacy behaviour)
            self.mesh = None
            self.effective_capacities = [self.qcore_capacity] * self.num_qcores

        # === Whole-Circuit Allocation mode ===
        self.whole_circuit_allocation = getattr(
            config, "whole_circuit_allocation", False
        )
        self.whole_circuit_allocation_version = int(
            getattr(config, "whole_circuit_allocation_version", 2)
        )
        if self.whole_circuit_allocation_version not in (1, 2):
            raise ValueError("whole_circuit_allocation_version must be 1 or 2")
        self.wca2_enabled = (
            self.whole_circuit_allocation and self.whole_circuit_allocation_version == 2
        )
        self.reject_nominal_oversize_in_wca = bool(
            getattr(config, "reject_nominal_oversize_in_wca", False)
        )

        # === Circuit generation ===
        max_subjob_q = getattr(config, "max_subjob_qubits", self.qcore_capacity)
        # In WCA mode, use a lower cap to produce more, smaller subjobs and
        # encourage intra-circuit parallelism across cores.
        if self.whole_circuit_allocation and not self.wca2_enabled:
            wca_cap = getattr(
                config, "wca_max_subjob_qubits", max(1, max_subjob_q // 2)
            )
            max_subjob_q = min(max_subjob_q, wca_cap)
        # Clamp to minimum effective capacity so every SubJob can fit on any core
        min_eff_cap = min(self.effective_capacities)
        max_subjob_q = min(max_subjob_q, min_eff_cap)
        self.circuit_gen = QuantumCircuitGenerator(
            num_qcores=self.num_qcores,
            qcore_capacity=self.qcore_capacity,
            max_logical_qubits=self.generator_max_logical_qubits,
            max_circuit_depth=getattr(config, "max_circuit_depth", 10),
            min_circuit_depth=getattr(config, "min_circuit_depth", 3),
            min_qubits=getattr(config, "min_qubits", 4),
            max_subjobs=getattr(config, "max_subjobs_per_job", 20),
            max_subjob_qubits=max_subjob_q,
            exec_time_base=getattr(config, "exec_time_base", 500_000),
            exec_time_var=getattr(config, "exec_time_var", 200_000),
            teledata_cost=self.teledata_cost,
            pool_size=getattr(config, "circuit_pool_size", 0),
            store_pool_visuals=not training_mode,
            family=getattr(config, "circuit_family", None),
            generator_backend=getattr(config, "circuit_generator_backend", "native"),
            qgen_root=getattr(config, "qgen_root", None),
            pool_cache_path=getattr(config, "circuit_pool_cache_path", None),
            pool_seed=getattr(config, "circuit_pool_seed", 20_260_901),
            subjob_limit_policy=getattr(config, "subjob_limit_policy", "report"),
            rng=np.random.default_rng(seed=seed),
            partitioner=getattr(config, "partitioner", "OMUSA"),
            partition_capacities=self.effective_capacities,
            target_partition_sizes=getattr(config, "target_partition_sizes", None),
            partition_seed=getattr(
                config, "partition_seed", getattr(config, "kaur_partition_seed", 0)
            ),
        )
        if (
            self.circuit_gen.spatial_partitioner is not None
            and self.whole_circuit_allocation
        ):
            raise ValueError(
                "Static partitioning requires the ordinary SubJob execution path"
            )

        # === Scheduling parameters ===
        self.qos_factor = getattr(config, "qos_factor", 3.0)
        self.jobs_per_arrival = getattr(config, "jobs_per_arrival", 1)
        self.alpha = getattr(config, "alpha", 5)
        arrival_rate_multiplier = getattr(config, "arrival_rate_multiplier", 1.0)
        self.scale = getattr(config, "dscale", 40_000_000) / max(
            arrival_rate_multiplier, 0.01
        )
        self.scheduling_period = getattr(config, "scheduling_period", 5_000_000)
        self.min_deadline_period_factor = getattr(
            config, "min_deadline_period_factor", 2.1
        )
        self.deadline_policy = getattr(config, "deadline_policy", "legacy_floor")
        self.deadline_period_scale = float(
            getattr(config, "deadline_period_scale", 1.0)
        )
        self.deadline_min_periods = float(
            getattr(config, "deadline_min_periods", self.min_deadline_period_factor)
        )
        self.training_deadline_factor = getattr(
            config, "training_deadline_factor", None
        )

        # Two independent RNG streams derived from the same seed:
        #   self.rng       — arrival process (Pareto inter-arrivals, tenant assignment)
        #   self._mesh_rng — mesh failure model (geometric retransmissions)
        # Keeping them separate ensures that the arrival-time stream is not
        # contaminated by mesh transfer calls, which differ between OMUSA and WCA.
        _sq = np.random.SeedSequence(seed)
        self.rng, self._mesh_rng = [np.random.default_rng(s) for s in _sq.spawn(2)]
        self._state_identity_seed = int(seed or 0)
        self._state_identity_epoch = 0
        self.distribution = self.rng.pareto

        # === Reward parameters ===
        self.reward_mode = getattr(config, "reward_mode", "deadline")
        self._response_time_reward_scale_ns = float(
            getattr(config, "response_time_reward_scale_ns", 20000.0)
        )
        self.response_timeout_ns = float(getattr(config, "response_timeout_ns", 0.0))
        if self.reward_mode == "response_time" and (
            not math.isfinite(self.response_timeout_ns) or self.response_timeout_ns < 0
        ):
            raise ValueError("response_timeout_ns must be nonnegative and finite")
        if self.reward_mode == "response_time" and (
            not math.isfinite(self._response_time_reward_scale_ns)
            or self._response_time_reward_scale_ns <= 0
        ):
            raise ValueError(
                "response_time_reward_scale_ns must be positive and finite"
            )
        self.hrt_miss_penalty = getattr(config, "hrt_miss_penalty", -2.0)
        # Multi-component reward weights (latency mode)
        self._reward_w_latency = getattr(config, "reward_w_latency", 0.40)
        self._reward_w_deadline = getattr(config, "reward_w_deadline", 0.40)
        self._reward_w_stall = getattr(config, "reward_w_stall", 0.20)
        # Online-scheduling studies should include queueing delay.  This is
        # opt-in so established reuse milestones retain their exact metric.
        self._latency_reward_uses_response_time = bool(
            getattr(config, "latency_reward_uses_response_time", False)
        )
        self._reward_latency_log_cap = getattr(config, "reward_latency_log_cap", 6.0)
        self._reward_stall_saturation = getattr(config, "reward_stall_saturation", 0.20)
        self._dropped_job_penalty = float(getattr(config, "dropped_job_penalty", -2.0))
        self._rejected_job_penalty = float(
            getattr(config, "rejected_job_penalty", -0.25)
        )

        # === State encoding ===
        self.next_state_mode = getattr(config, "next_state_mode", "nonewjobs")
        self.prepend_sa_remaining_time = getattr(
            config, "prepend_sa_remaining_time", False
        )
        self.normalize_reward = getattr(config, "normalize_reward", False)
        self.state_encoding_version = int(getattr(config, "state_encoding_version", 1))
        if self.state_encoding_version not in (1, 2, 3, 4, 5, 6):
            raise ValueError("state_encoding_version must be 1, 2, 3, 4, 5 or 6")
        self.max_subjobs_per_job = getattr(config, "max_subjobs_per_job", 20)
        self.randomize_qubit_feature_positions = bool(
            getattr(config, "randomize_qubit_feature_positions", False)
        )
        self.normalize_job_width_by_capacity = bool(
            getattr(config, "normalize_job_width_by_capacity", False)
        )
        self.max_rq_size = int(getattr(config, "max_ready_queue_size", MAX_RQ_SIZE))
        self.max_active_jobs = int(getattr(config, "max_active_jobs", 64))
        self.drop_incomplete_jobs_after_deadline = bool(
            getattr(config, "drop_incomplete_jobs_after_deadline", False)
        )

        self.sort_attr = "absolute_deadline"

        # For heuristic algorithms sim
        self.use_sa_assignement_heuristic = use_sa_assignement_heuristic

        # === Tenant / fairness (preserved from OMUSA) ===
        self.num_tenants = getattr(config, "num_tenants", 0)
        self.arrived_jobs_per_tenant = [0] * self.num_tenants
        self.deadline_hits_per_tenant = [0] * self.num_tenants
        self.enable_balancing_reward = getattr(config, "enable_balancing_reward", False)
        self.balancing_factor_degree = getattr(config, "balancing_factor_degree", 1)

        self.tenant_jobs = []
        if self.num_tenants > 0 and hasattr(config, "tenant_workloads"):
            tot = sum(w[0] for w in config.tenant_workloads)
            for i, w in enumerate(config.tenant_workloads):
                num = (
                    int(np.floor((w[0] / tot) * self.num_tenants))
                    if i != (len(config.tenant_workloads) - 1)
                    else (self.num_tenants - len(self.tenant_jobs))
                )
                self.tenant_jobs.extend(num * [w[1]])
        self.tenant_targets = []
        if tenant_targets := getattr(config, "tenant_targets", None):
            tot = sum(t[0] for t in tenant_targets)
            for i, t in enumerate(tenant_targets):
                num = (
                    int(np.floor((t[0] / tot) * self.num_tenants))
                    if i != (len(tenant_targets) - 1)
                    else (self.num_tenants - len(self.tenant_targets))
                )
                self.tenant_targets.extend(num * [t[1]])
        self.tenant_qos = []
        if tenant_qos := getattr(config, "tenant_qos", None):
            tot = sum(q[0] for q in tenant_qos)
            for i, q in enumerate(tenant_qos):
                num = (
                    int(np.floor((q[0] / tot) * self.num_tenants))
                    if i != (len(tenant_qos) - 1)
                    else (self.num_tenants - len(self.tenant_qos))
                )
                self.tenant_qos.extend(num * [q[1]])
            self.rng.shuffle(self.tenant_qos)

        # === HRT configuration (preserved from OMUSA, simplified for quantum) ===
        self.hrt = getattr(config, "hrt", False)
        self.hrt_flag_provided_to_the_network = getattr(
            config, "hrt_flag_provided_to_the_network", False
        )
        self.hrt_customers = getattr(config, "hrt_customers", [])
        self.hrt_step_mode = getattr(config, "hrt_step_mode", "all")
        self.hrt_geom_p = getattr(config, "hrt_geom_p", 0.6)
        self.hrt_geom_kmax = getattr(config, "hrt_geom_kmax", 5)
        self.hrt_next_arrival = {}
        self.hrt_wcet_win = 0
        self.hrt_rl_win = 0

        # === Precompute statistics for state standardization ===
        self._init_standardization_stats(config)

        # episode_reset_env_state flag
        self.episode_reset_env_state = getattr(config, "episode_reset_env_state", True)

        # Optional deterministic trace replay for controlled experiments.
        self._trace = None
        self._trace_events = []
        self._trace_cursor = 0
        trace_path = getattr(config, "workload_trace_path", None)
        if trace_path:
            self._trace = load_workload_trace(trace_path)
            self._trace_events = list(self._trace.get("jobs", []))
            self._trace_cursor = 0

    # ------------------------------------------------------------------
    #  Standardization statistics
    # ------------------------------------------------------------------

    def _init_standardization_stats(self, config):
        """Precompute means and stds for state feature standardization.

        We sample a batch of random circuits to estimate feature statistics.
        """
        N_SAMPLES = int(getattr(config, "standardization_num_samples", 200))
        if N_SAMPLES <= 0:
            self.exec_time_mean = 1.0
            self.exec_time_std = 1.0
            self.comm_pressure_mean = 0.0
            self.comm_pressure_std = 1.0
            self.rank_mean = 0.0
            self.rank_std = 1.0
            self.deadline_mean = 1.0
            self.deadline_std = 1.0
            return

        exec_times = []
        comm_pressures = []
        ranks = []

        for _ in range(N_SAMPLES):
            _, specs = self.circuit_gen.generate_circuit()
            for s in specs:
                exec_times.append(s["estimated_exec_time"])
                comm_pressures.append(s["comm_edges_out"])
                ranks.append(s["topological_rank"])

        self.exec_time_mean = float(np.mean(exec_times))
        self.exec_time_std = float(np.std(exec_times)) + 1e-8
        self.comm_pressure_mean = float(np.mean(comm_pressures))
        self.comm_pressure_std = float(np.std(comm_pressures)) + 1e-8
        self.rank_mean = float(np.mean(ranks))
        self.rank_std = float(np.std(ranks)) + 1e-8

        # Deadline statistics (estimated from qos_factor * critical path)
        crit_paths = []
        for _ in range(N_SAMPLES):
            job, _ = self.circuit_gen.generate_circuit()
            crit_paths.append(job.min_latency * self.qos_factor)
        self.deadline_mean = float(np.mean(crit_paths))
        self.deadline_std = float(np.std(crit_paths)) + 1e-8

    # ------------------------------------------------------------------
    #  Teledata failure mode
    # ------------------------------------------------------------------

    def set_teledata_failure_mode(self, active: bool):
        """Enable or disable the inter-core transfer failure model.

        When active, each hop of a multi-hop qubit transfer is subject to
        geometric retransmissions: the hop takes n × nominal_time ns where
        n ~ Geometric(teledata_success_prob).  The rng is shared with the
        environment so results are reproducible given a fixed seed.

        Should be called once after environment construction, before any
        episode is run.  Has no effect if no mesh topology is configured.
        """
        if self.mesh is not None:
            self.mesh.set_failure_mode(
                enabled=active,
                success_prob=self._teledata_success_prob,
                rng=self._mesh_rng,
            )
            status = "ENABLED" if active else "disabled"
            print(
                f"  Teledata failure model: {status}"
                f"  (p_success={self._teledata_success_prob:.2f},"
                f" E[attempts]={1/self._teledata_success_prob:.2f}x per hop)"
            )

    # ------------------------------------------------------------------
    #  Reset
    # ------------------------------------------------------------------

    def reset(self, clear=True, hrt_only=False, no_new_jobs=False):
        """Reset environment to initial state."""
        if clear:
            # Aggregate latest finish per Q-core. Actual overlap feasibility is
            # handled by per-qubit temporal reservations inside step().
            self.qcore_busy_until = [0.0] * self.num_qcores
            # Qubit occupancy per Q-core over time (simplified: track current occupancy)
            self.qcore_qubit_occupancy = [0] * self.num_qcores

            self.current_time = 0.0
            self.last_arrival_time = 0.0

            self.deadline_hits_be = 0
            self.deadline_hits_hrt = 0
            self.deadline_misses_be = 0
            self.deadline_misses_hrt = 0
            self.total_arrived_jobs_be = 0
            self.total_arrived_jobs_hrt = 0
            self.total_rejected_jobs = 0
            self.rejected_nominal_oversize = 0
            self.offered_nominal_oversize = 0

            self.imminents_lengths = []
            self.executed_sjs = 0

            self.arrived_jobs_per_tenant = [0] * self.num_tenants
            self.deadline_hits_per_tenant = [0] * self.num_tenants

            self.rq = []
            self.imminents = set()
            self._state_identity_epoch += 1
            self._state_identity_salt = (
                self._state_identity_seed
                + self._state_identity_epoch * 0x9E3779B97F4A7C15
            ) & 0x7FFFFFFFFFFFFFFF

            # Schedule recording for visualization
            self.schedule_history = []
            self._schedule_history_keys = set()  # (job_instance_id, subjob_id)
            self._schedule_history_index = (
                {}
            )  # (job_instance_id, subjob_id) -> list index

            # Track generated Job metadata for each active job instance
            self._active_jobs = {}  # job_instance_id -> Job

            # Per-job DAG info for graph export (persists across steps)
            # job_instance_id -> list of subjob spec dicts
            self._job_subjob_specs = {}
            self._static_partition_cores = {}

            # Per-job raw Qiskit circuits for diagram export
            # job_instance_id -> QuantumCircuit (or None)
            self._job_qiskit_circuits = {}

            # Reset mesh link states
            if self.mesh is not None:
                self.mesh.reset()

            # Persistent qubit retention across scheduling steps.
            # Per Q-core dict: {rq_id -> set_of_retained_qubit_indices}.
            # Survives across step() calls; released when successors execute.
            self.qcore_retained = [dict() for _ in range(self.num_qcores)]
            # Mapping from (job_instance_id, subjob_id) -> rq_id used as
            # retention key, so we can look up retention by identity.
            self._retention_identity = {}  # (job_inst_id, sj_id) -> retention_key

            # Orphan retentions: when a parent SubJob is completed and
            # removed from rq but a child is still deferred, the dependency
            # link is lost.  We save the parent retention info keyed by the
            # child's stable id so the child can release it when scheduled.
            # { (child_job_inst, child_sj_id) :
            #       [ (parent_ret_key, parent_qcore_id, transferred_qubits) ] }
            self._orphan_retentions = {}

            # Per-job latency tracking (for latency-based evaluation)
            # Stores measured real/ideal latency for each completed job.
            self._completed_job_latencies = (
                []
            )  # list of (real, ideal, arch_ideal) tuples

            # WCA (Whole-Circuit Allocation) pending assignments.
            # Maps job_instance_id -> {subjob_id: assigned_core}.
            # Filled as the RL assigns cores to each subjob; bulk execution
            # is triggered once all subjobs of a circuit are assigned.
            self._wca_pending = {}

            # Per-job unified stats for reward computation
            self._job_stats = {}  # job_instance_id -> dict of stats
            self._job_clusters_done = (
                {}
            )  # job_instance_id -> count of completed clusters
            self._job_failed = (
                set()
            )  # job_instance_ids that lost a cluster (can never complete)

            if self._trace is not None:
                self._trace_cursor = 0

            if not no_new_jobs:
                self.new_jobs_arrival()
        else:
            self.deadline_hits_be = 0
            self.deadline_hits_hrt = 0
            self.deadline_misses_be = 0
            self.deadline_misses_hrt = 0
            self.total_arrived_jobs_be = 0
            self.total_arrived_jobs_hrt = 0
            self.total_rejected_jobs = 0
            self.rejected_nominal_oversize = 0
            self.offered_nominal_oversize = 0
            self.executed_sjs = 0

            self._completed_job_latencies = []
            self._job_stats = {}
            self._job_clusters_done = {}
            self._job_failed = set()

            for j in range(len(self.rq)):
                self.rq[j].absolute_deadline -= self.current_time
                self.rq[j].arrival_time -= self.current_time

            self.qcore_busy_until = [
                max(0, b - self.current_time) for b in self.qcore_busy_until
            ]
            self.last_arrival_time -= self.current_time
            self.current_time = 0.0

            if self.total_arrived_jobs_be + self.total_arrived_jobs_hrt == 0:
                self.new_jobs_arrival()

        # Legacy aliases for compatibility
        self.sa_busy_until = self.qcore_busy_until

        # encode_state() is ordered by deadline, while step() indexes actions
        # directly into rq. Keep the very first state of each episode aligned
        # exactly like all subsequent states (which are sorted at step end).
        self.sort_ready_queue()

        return self.encode_state()

    # ------------------------------------------------------------------
    #  Job arrival
    # ------------------------------------------------------------------

    def new_jobs_arrival(self, hrt_only=False, hrt_all_periods=False):
        """Generate new quantum circuit job arrivals."""
        if self._trace is not None:
            self._new_jobs_arrival_from_trace(hrt_only=hrt_only)
            return

        if not hrt_only:
            if self.scheduling_period > 0:
                while (
                    self.last_arrival_time > self.current_time - self.scheduling_period
                    and self.last_arrival_time <= self.current_time
                ):
                    # Draw tenant ids unconditionally so the arrival-rng stream
                    # advances at the same rate regardless of rq fullness.
                    tenant_ids = [
                        (
                            int(self.rng.integers(0, self.num_tenants))
                            if self.num_tenants > 0
                            else None
                        )
                        for _ in range(self.jobs_per_arrival)
                    ]
                    for tenant_id in tenant_ids:
                        self._process_quantum_job_arrival(
                            self.last_arrival_time, tenant_id=tenant_id
                        )
                    timeskip = self.distribution(self.alpha) * self.scale
                    self.last_arrival_time += timeskip
            else:
                tenant_ids = [
                    (
                        int(self.rng.integers(0, self.num_tenants))
                        if self.num_tenants > 0
                        else None
                    )
                    for _ in range(self.jobs_per_arrival)
                ]
                for tenant_id in tenant_ids:
                    self._process_quantum_job_arrival(
                        self.current_time, tenant_id=tenant_id
                    )

    def _new_jobs_arrival_from_trace(self, hrt_only=False):
        """Replay deterministic workload events up to current_time."""
        while self._trace_cursor < len(self._trace_events):
            event = self._trace_events[self._trace_cursor]
            arrival_time = float(event.get("arrival_time", 0.0))
            if arrival_time > self.current_time:
                break
            self._trace_cursor += 1
            if hrt_only and not event.get("is_hrt", False):
                continue
            self._process_trace_job_arrival(event)

    def trace_exhausted(self):
        return self._trace is not None and self._trace_cursor >= len(self._trace_events)

    def _active_job_ids(self):
        """Return active circuit instances, independent of queue granularity."""
        return {
            sj.job_instance_id
            for sj in self.rq
            if getattr(sj, "job_instance_id", None) is not None
        }

    def _can_admit_job(self):
        return len(self._active_job_ids()) < self.max_active_jobs

    def _process_quantum_job_arrival(self, arrival_time, tenant_id=None, is_hrt=False):
        """Generate every offered circuit, then apply circuit-level admission."""
        if not self._can_admit_job():
            discard = getattr(self.circuit_gen, "discard_circuit", None)
            if discard is not None:
                discard()
            else:
                self.circuit_gen.generate_circuit()
            self.total_rejected_jobs += 1
            return False
        generated_job = self.circuit_gen.generate_circuit()
        arrival_kwargs = {
            "tenant_id": tenant_id,
            "generated_job": generated_job,
        }
        if is_hrt:
            arrival_kwargs["is_hrt"] = True
        return self._new_quantum_job_arrival(arrival_time, **arrival_kwargs)

    def _process_trace_job_arrival(self, event):
        """Admit one pre-generated trace job, preserving its metadata."""
        if not self._can_admit_job():
            self.total_rejected_jobs += 1
            return False

        if self.circuit_gen.spatial_partitioner is not None:
            from omusa.partitioners.static_subjobs import materialize_static_trace

            generated_job = materialize_static_trace(
                event, self.circuit_gen.spatial_partitioner
            )
        else:
            generated_job = materialize_trace_job(event)
        return self._new_quantum_job_arrival(
            float(event.get("arrival_time", 0.0)),
            tenant_id=event.get("tenant_id"),
            is_hrt=bool(event.get("is_hrt", False)),
            generated_job=generated_job,
            relative_deadline=event.get("relative_deadline"),
            absolute_deadline=event.get("deadline"),
            trace_seed=event.get("seed"),
        )

    def _new_quantum_job_arrival(
        self,
        arrival_time,
        tenant_id=None,
        is_hrt=False,
        generated_job=None,
        relative_deadline=None,
        absolute_deadline=None,
        trace_seed=None,
    ):
        """Generate a single quantum circuit job and add its SubJobs to the ready queue."""
        if generated_job is None:
            generated_job = self.circuit_gen.generate_circuit()
        job, subjob_specs = generated_job

        nominal_oversize = job.num_logical_qubits > max(self.effective_capacities)
        if nominal_oversize:
            self.offered_nominal_oversize += 1

        reject_oversize = bool(
            getattr(
                self,
                "whole_circuit_allocation",
                False,
            )
            and getattr(
                self,
                "reject_nominal_oversize_in_wca",
                False,
            )
        )
        if reject_oversize and job.num_logical_qubits > sum(self.effective_capacities):
            self.total_rejected_jobs += 1
            self.rejected_nominal_oversize += 1
            return False

        # Determine deadline
        slasrt = 1
        if tenant_id is not None and len(self.tenant_targets) > 0:
            slasrt = self.tenant_targets[tenant_id]
        qosf = self.qos_factor
        if tenant_id is not None and len(self.tenant_qos) > 0:
            qosf = self.tenant_qos[tenant_id]
        if self.training_deadline_factor is not None:
            qosf = float(self.training_deadline_factor)
        if tenant_id is not None:
            self.arrived_jobs_per_tenant[tenant_id] += 1

        if relative_deadline is None:
            relative_deadline = compute_relative_deadline(
                job.min_latency,
                qosf,
                self.scheduling_period,
                self,
            )
        relative_deadline = float(relative_deadline)
        if absolute_deadline is None:
            absolute_deadline = arrival_time + relative_deadline
        absolute_deadline = float(absolute_deadline)

        job_instance_id = self.next_job_instance_id
        self.next_job_instance_id += 1

        # Store job metadata
        self._active_jobs[job_instance_id] = job

        # Store subjob specs for graph export (DAG structure, qubits, etc.)
        self._job_subjob_specs[job_instance_id] = subjob_specs

        # Store raw Qiskit circuit for diagram export (may be None for trivial)
        self._job_qiskit_circuits[job_instance_id] = getattr(
            self.circuit_gen, "last_qiskit_circuit", None
        )

        # Initialize per-job stats for unified reward computation
        arch_ideal = self._compute_arch_ideal_latency(subjob_specs)
        self._job_stats[job_instance_id] = {
            "arrival_time": arrival_time,
            "deadline": absolute_deadline,
            "relative_deadline": relative_deadline,
            "deadline_factor": float(qosf),
            "deadline_policy": str(self.deadline_policy),
            "ideal_latency": job.min_latency,
            "arch_ideal_latency": arch_ideal,
            "start_time": None,
            "finish_time": None,
            "num_clusters": len(subjob_specs),
            "queue_wait_time": 0.0,
            "stall_time": 0.0,
            "intercore_comm_time": 0.0,
            "cross_core_count": 0,
            "cross_core_qubits": 0,
            "completed": False,
            "owner": tenant_id,
            "target_slasr": slasrt,
            "is_hrt": is_hrt,
            "nominal_logical_width": job.num_logical_qubits,
            "nominal_oversize": nominal_oversize,
            "circuit_family": (subjob_specs[0].get("family") if subjob_specs else None),
            "trace_seed": trace_seed,
        }
        self._job_clusters_done[job_instance_id] = 0

        if getattr(self, "wca2_enabled", False):
            # WCA2 exposes one scheduling entity per circuit. The generated
            # SubJob DAG remains private metadata used only to estimate the
            # circuit execution and inter-core communication cost.
            circuit_entity = SubJob(
                job_instance_id=job_instance_id,
                job_id=job.job_id,
                subjob_id=0,
                topological_rank=0.0,
                num_qubits_used=job.num_logical_qubits,
                qubits_used=list(range(job.num_logical_qubits)),
                estimated_exec_time=max(1, job.min_latency),
                comm_edges_out=sum(
                    len(spec.get("successors", [])) for spec in subjob_specs
                ),
                relative_deadline=relative_deadline,
                absolute_deadline=absolute_deadline,
                arrival_time=arrival_time,
                dependencies=[],
                children=[],
                is_last=True,
                owner=tenant_id,
                target_slasr=slasrt,
                is_hrt=is_hrt,
                is_wca2_circuit=True,
                wca2_num_logical_qubits=job.num_logical_qubits,
            )
            self.rq.append(circuit_entity)
            self.imminents.add(len(self.rq) - 1)
            self._job_stats[job_instance_id]["num_clusters"] = 1
            self.total_arrived_jobs_be += 1
            return True

        # Map subjob_id -> rq index for wiring dependencies
        subjob_id_to_rq_idx = {}
        base_rq_idx = len(self.rq)

        for spec in subjob_specs:
            rq_idx = base_rq_idx + spec["subjob_id"]
            subjob_id_to_rq_idx[spec["subjob_id"]] = rq_idx

        if self.whole_circuit_allocation:
            # ── WCA mode ────────────────────────────────────────────────────────
            # WCA v1 keeps the OMUSA-visible SubJob DAG and actor decision
            # surface. Stable wca_* fields survive rq remapping and are used
            # only for gang execution once a ready SubJob triggers the circuit.
            for spec in subjob_specs:
                rq_idx = subjob_id_to_rq_idx[spec["subjob_id"]]
                raw_sqo = spec.get("shared_qubits_out", {})
                deps = [subjob_id_to_rq_idx[p] for p in spec["predecessors"]]
                children = [subjob_id_to_rq_idx[s] for s in spec["successors"]]

                sj = SubJob(
                    job_instance_id=job_instance_id,
                    job_id=job.job_id,
                    subjob_id=spec["subjob_id"],
                    topological_rank=spec["topological_rank"],
                    num_qubits_used=spec["num_qubits_used"],
                    qubits_used=spec.get("qubits_used", []),
                    estimated_exec_time=spec["estimated_exec_time"],
                    qubit_lifetimes=spec.get("qubit_lifetimes", {}),
                    comm_edges_out=spec["comm_edges_out"],
                    relative_deadline=relative_deadline,
                    absolute_deadline=absolute_deadline,
                    arrival_time=arrival_time,
                    dependencies=deps,
                    children=children,
                    is_last=spec["is_last"],
                    owner=tenant_id,
                    target_slasr=slasrt,
                    is_hrt=is_hrt,
                    shared_qubits_out={},  # not used in WCA (wca_sqo_sjid instead)
                    transferred_qubits_out={},
                    # stable DAG info (subjob_id-keyed, survives rq remapping)
                    wca_pred_sjids=list(spec["predecessors"]),
                    wca_succ_sjids=list(spec["successors"]),
                    wca_sqo_sjid=dict(raw_sqo),  # succ_sjid -> n_shared_qubits
                )
                self.rq.append(sj)
                if not deps:
                    self.imminents.add(rq_idx)

            self._wca_pending[job_instance_id] = {}

        else:
            # ── OMUSA mode (original behaviour, unchanged) ───────────────────
            for spec in subjob_specs:
                rq_idx = subjob_id_to_rq_idx[spec["subjob_id"]]
                deps = [subjob_id_to_rq_idx[p] for p in spec["predecessors"]]
                children = [subjob_id_to_rq_idx[s] for s in spec["successors"]]

                raw_sqo = spec.get("shared_qubits_out", {})
                sqo_rq = {
                    subjob_id_to_rq_idx[sid]: cnt
                    for sid, cnt in raw_sqo.items()
                    if sid in subjob_id_to_rq_idx
                }
                raw_tqo = spec.get("transferred_qubits_out", {})
                tqo_rq = {
                    subjob_id_to_rq_idx[sid]: list(qubits)
                    for sid, qubits in raw_tqo.items()
                    if sid in subjob_id_to_rq_idx
                }

                sj = SubJob(
                    job_instance_id=job_instance_id,
                    job_id=job.job_id,
                    subjob_id=spec["subjob_id"],
                    topological_rank=spec["topological_rank"],
                    num_qubits_used=spec["num_qubits_used"],
                    qubits_used=spec.get("qubits_used", []),
                    estimated_exec_time=spec["estimated_exec_time"],
                    qubit_lifetimes=spec.get("qubit_lifetimes", {}),
                    comm_edges_out=spec["comm_edges_out"],
                    relative_deadline=relative_deadline,
                    absolute_deadline=absolute_deadline,
                    arrival_time=arrival_time,
                    dependencies=deps,
                    children=children,
                    is_last=spec["is_last"],
                    owner=tenant_id,
                    target_slasr=slasrt,
                    is_hrt=is_hrt,
                    shared_qubits_out=sqo_rq,
                    transferred_qubits_out=tqo_rq,
                )
                if "static_partition_id" in spec:
                    sj.static_partition_id = spec["static_partition_id"]
                    sj.remote_source_partition = spec.get("remote_source_partition")
                self.rq.append(sj)

                if not deps:
                    self.imminents.add(rq_idx)

        self.total_arrived_jobs_be += 1
        return True

    def _expired_unstarted_job_ids(self):
        """Jobs may be dropped at admission time only until their first start."""
        if getattr(self, "reward_mode", None) == "response_time":
            return self._expired_response_time_job_ids()
        expired = set()
        for jid in self._active_job_ids():
            stats = self._job_stats.get(jid)
            if (
                stats is not None
                and stats.get("start_time") is None
                and self.current_time >= stats["deadline"]
            ):
                expired.add(jid)
        return expired

    def _expired_droppable_job_ids(self):
        """Return jobs that should be removed from rq after missing deadline.

        By default, preserve the historical behavior and drop only jobs that
        have not started yet.  For constrained single-core experiments, a job
        can start, retain all capacity, and then become impossible to finish;
        in that case dropping incomplete jobs after deadline prevents permanent
        retention deadlocks from polluting the training signal.
        """
        if getattr(self, "reward_mode", None) == "response_time":
            return self._expired_response_time_job_ids()
        if not self.drop_incomplete_jobs_after_deadline:
            return self._expired_unstarted_job_ids()

        expired = set()
        for jid in self._active_job_ids():
            stats = self._job_stats.get(jid)
            if (
                stats is not None
                and not stats.get("completed", False)
                and self.current_time >= stats["deadline"]
                and not self._job_completes_by_current_time(jid, stats)
            ):
                expired.add(jid)
        return expired

    def _expired_response_time_job_ids(self):
        """Censor stalled jobs only at the explicit arrival-relative timeout.

        Deadlines have no effect here. Completions at/before the timeout still
        count at their exact finish time, even when a period ends later.
        """
        if not self.response_timeout_ns:
            return set()
        expired = set()
        for jid in self._active_job_ids():
            stats = self._job_stats.get(jid)
            if stats is None or stats.get("completed"):
                continue
            limit = stats["arrival_time"] + self.response_timeout_ns
            if self.current_time >= limit and not (
                self._job_completes_by_current_time(jid, stats)
                and stats["finish_time"] <= limit
            ):
                expired.add(jid)
        return expired

    def _job_completes_by_current_time(self, jid, stats=None):
        """Return whether all clusters of *jid* finish by this step boundary.

        Completion accounting happens after the clock advances to the end of
        the scheduling period.  A job whose exact deadline lies inside that
        period must not be dropped merely because the period boundary is past
        its deadline: if all of its clusters have already finished by the
        boundary, the normal completion reward will compare the actual final
        finish time with the exact deadline and count either a hit or a miss.
        """
        if stats is None:
            stats = self._job_stats.get(jid)
        if stats is None:
            return False

        num_clusters = int(stats.get("num_clusters", 0))
        if num_clusters <= 0:
            return False

        completed_clusters = self._job_clusters_done.get(jid, 0)
        completed_clusters += sum(
            1
            for sj in self.rq
            if sj.job_instance_id == jid
            and sj.start_time is not None
            and sj.finish_time is not None
            and sj.finish_time <= self.current_time
        )
        return completed_clusters >= num_clusters

    def _mark_job_failed_once(self, jid, step_dropped_jobs):
        """Mark one missed job once and update aggregate miss counters."""
        if jid in self._job_failed:
            return
        self._job_failed.add(jid)
        step_dropped_jobs.add(jid)
        stats = self._job_stats.get(jid)
        if stats is not None and getattr(self, "reward_mode", None) == "response_time":
            stats["response_timed_out"] = True
        if stats and stats.get("is_hrt"):
            self.deadline_misses_hrt += 1
        elif stats:
            self.deadline_misses_be += 1

    def _release_job_retention(self, jid, release_time):
        """Release all retained/orphan qubits owned by a failed job."""
        for qcore_id in range(self.num_qcores):
            for ret_key in list(self.qcore_retained[qcore_id]):
                if ret_key[0] == jid:
                    del self.qcore_retained[qcore_id][ret_key]
                    self._close_retention_phase_by_key(ret_key, release_time, 0)

        for child_key, entries in list(self._orphan_retentions.items()):
            kept = []
            for p_ret_key, p_qcore, transferred in entries:
                if child_key[0] == jid or p_ret_key[0] == jid:
                    if p_ret_key in self.qcore_retained[p_qcore]:
                        del self.qcore_retained[p_qcore][p_ret_key]
                    self._close_retention_phase_by_key(p_ret_key, release_time, 0)
                else:
                    kept.append((p_ret_key, p_qcore, transferred))
            if kept:
                self._orphan_retentions[child_key] = kept
            else:
                del self._orphan_retentions[child_key]

    # ------------------------------------------------------------------
    #  Step (main scheduling step)
    # ------------------------------------------------------------------

    def step(self, action):
        """Execute one scheduling step.

        Args:
            action: numpy array of shape [N, 1 + num_qcores] where N = len(rq).
                    action[i, 0] = priority (lower = more urgent)
                    action[i, 1:1+num_qcores] = per-Q-core assignment scores

        Returns:
            actor_next_state, rb_next_state, reward, done, hrt_feasible, energy
        """
        hrt_feasible = True

        if self.prepend_sa_remaining_time:
            action = action[1:]

        # Advance time
        scheduling_window_start = self.current_time
        if self.scheduling_period > 0:
            self.current_time += self.scheduling_period
        else:
            timeskip = self.distribution(self.alpha) * self.scale
            self.current_time += timeskip

        reward = 0.0
        energy = 0.0  # no energy model in quantum v1

        if getattr(self, "wca2_enabled", False):
            return self._step_wca2(
                action,
                scheduling_window_start=scheduling_window_start,
                timeskip=timeskip if self.scheduling_period <= 0 else None,
            )

        step_completed_jobs = []  # job_instance_ids that complete this step

        if len(self.rq) > 0:
            qcore_busy_temp = self.qcore_busy_until.copy()

            action_with_index = np.column_stack((action, np.arange(action.shape[0])))
            mapped = np.zeros(action.shape[0], dtype=bool)
            deferred = set()  # SubJobs that could not be placed on any core

            # Per-core temporal reservations. Executions and retention occupy
            # qubit sets over intervals, allowing independent SubJobs to overlap
            # when their union fits the effective core capacity.
            core_reservations = [[] for _ in range(self.num_qcores)]
            # Policy lookahead caches use these conservative per-core tokens.
            # Increment whenever a committed decision changes a reservation.
            self._capacity_revisions = [0 for _ in range(self.num_qcores)]
            # Additions only make a placement equally or less feasible. This
            # second token changes solely when capacity can improve.
            self._capacity_relaxation_revisions = [0 for _ in range(self.num_qcores)]
            rq_by_key = {self._retention_key(sj): sj for sj in self.rq}

            for running_sj in self.rq:
                if (
                    running_sj.qcore_id is not None
                    and running_sj.start_time is not None
                    and running_sj.finish_time > scheduling_window_start
                ):
                    core_reservations[running_sj.qcore_id].extend(
                        self._execution_reservations(running_sj, running_sj.start_time)
                    )

            for qcore_id, retained_by_parent in enumerate(self.qcore_retained):
                for ret_key, retained_qubits in retained_by_parent.items():
                    parent = rq_by_key.get(ret_key)
                    retention_start = scheduling_window_start
                    if parent is not None and parent.finish_time is not None:
                        retention_start = parent.finish_time
                    core_reservations[qcore_id].append(
                        {
                            "start": retention_start,
                            "end": math.inf,
                            "qubits": set(retained_qubits),
                            "kind": "retention",
                            "key": ret_key,
                        }
                    )

            def _release_retention_reservation(
                qcore_id, ret_key, released_qubits, release_time
            ):
                """End one parent's retention subset at *release_time*."""
                reservations = core_reservations[qcore_id]
                for reservation in reversed(reservations):
                    if (
                        reservation["kind"] == "retention"
                        and reservation["key"] == ret_key
                        and math.isinf(reservation["end"])
                    ):
                        old_qubits = reservation["qubits"]
                        actually_released = old_qubits & released_qubits
                        if not actually_released:
                            return
                        reservation["end"] = max(reservation["start"], release_time)
                        remaining = old_qubits - actually_released
                        if remaining:
                            reservations.append(
                                {
                                    "start": max(reservation["start"], release_time),
                                    "end": math.inf,
                                    "qubits": remaining,
                                    "kind": "retention",
                                    "key": ret_key,
                                }
                            )
                        self._capacity_revisions[qcore_id] += 1
                        self._capacity_relaxation_revisions[qcore_id] += 1
                        return

            def _earliest_start_on_core(
                qcore_id, sj, earliest_start, latest_start=None
            ):
                if getattr(sj, "static_partition_id", None) is not None:
                    from omusa.partitioners.static_runtime import static_capacity_start

                    return static_capacity_start(
                        self, sj, qcore_id, core_reservations, earliest_start
                    )
                start = self._earliest_capacity_start(
                    earliest_start=earliest_start,
                    duration=sj.estimated_exec_time,
                    candidate_qubits=self._tagged_qubits(sj),
                    candidate_profile=self._relative_execution_profile(sj),
                    reservations=core_reservations[qcore_id],
                    capacity=self.effective_capacities[qcore_id],
                    latest_start=(
                        self.current_time if latest_start is None else latest_start
                    ),
                )
                if start is not None and start <= self.current_time:
                    return start
                return None

            # ── Helper: pick best feasible Q-core ──
            def _pick_qcore(sj, core_scores, earliest_start):
                """Try cores in descending score order; return first with
                a capacity-feasible interval, or ``(None, None)``."""
                ranked_cores = list(np.argsort(-core_scores))  # descending
                for q in ranked_cores:
                    start = _earliest_start_on_core(q, sj, earliest_start)
                    if start is not None:
                        return q, start
                return None, None

            # ── Schedule dependency-ready SubJobs ──
            di = 0
            while self.imminents:
                self.imminents_lengths.append(len(self.imminents))
                osdqc = getattr(self, "osdqc_policy", None)
                kaur = getattr(self, "kaur_policy", None)
                categorical = getattr(self, "categorical_core_policy", None)
                if getattr(
                    getattr(categorical, "model", None), "learn_priority", False
                ):
                    index = categorical.select_subjob(self, scheduling_window_start)
                    if index is None:
                        break
                    decision = action_with_index[index]
                elif kaur is not None:
                    prediction = kaur.select(
                        self, core_reservations, scheduling_window_start, action
                    )
                    if prediction is None:
                        break
                    decision = action_with_index[prediction.rq_index]
                elif osdqc is not None:
                    prediction = osdqc.select(
                        self, core_reservations, scheduling_window_start
                    )
                    if prediction is None:
                        break
                    decision = action_with_index[prediction.rq_index]
                else:
                    imminents_actions = action_with_index[list(self.imminents)]
                    decision = imminents_actions[imminents_actions[:, 0].argmin()]

                rq_sj_id = int(decision[-1])
                sj = self.rq[rq_sj_id]
                core_scores = decision[1 : 1 + self.num_qcores]

                dependency_ready = max(
                    (
                        self.rq[d].finish_time
                        for d in sj.dependencies
                        if self.rq[d].finish_time is not None
                    ),
                    default=scheduling_window_start,
                )
                earliest_start = max(
                    scheduling_window_start, sj.arrival_time, dependency_ready
                )

                static_homes = None
                if getattr(sj, "static_partition_id", None) is not None:
                    static_homes = (
                        prediction.homes
                        if kaur is not None
                        and getattr(prediction, "homes", None) is not None
                        else None
                    )
                    if static_homes is None:
                        from omusa.partitioners.static_runtime import (
                            choose_partition_cores,
                        )

                        static_homes = choose_partition_cores(
                            self, sj, action, core_reservations, earliest_start
                        )
                    assigned_qcore = (
                        static_homes[sj.static_partition_id]
                        if static_homes is not None
                        else None
                    )
                elif osdqc is not None or kaur is not None:
                    assigned_qcore = prediction.core
                elif self.whole_circuit_allocation:
                    assigned_qcore = int(np.argmax(core_scores))
                elif self.use_sa_assignement_heuristic:
                    assigned_qcore, _ = self._heuristic_qcore_assignment(
                        sj, core_reservations, earliest_start
                    )
                elif getattr(self, "categorical_core_policy", None) is not None:
                    # A categorical action is selected after earlier placements
                    # have updated reservations. Do not silently substitute a
                    # different core: the action in the policy gradient must be
                    # the action executed by the simulator.
                    from omusa.osdqc import predict_assignment

                    starts = []
                    for q in range(self.num_qcores):
                        candidate = predict_assignment(
                            self,
                            rq_sj_id,
                            q,
                            core_reservations,
                            scheduling_window_start,
                            self.current_time,
                        )
                        starts.append(
                            None
                            if candidate is None
                            else candidate.finish - sj.estimated_exec_time
                        )
                    assigned_qcore = self.categorical_core_policy.select_core(
                        self, rq_sj_id, core_reservations, earliest_start, starts
                    )
                    if assigned_qcore is not None and (
                        not 0 <= assigned_qcore < self.num_qcores
                        or starts[assigned_qcore] is None
                    ):
                        raise ValueError(
                            "Categorical policy selected an infeasible core"
                        )
                else:
                    assigned_qcore, _ = _pick_qcore(sj, core_scores, earliest_start)

                # ── Defer if no core can accommodate ──
                if assigned_qcore is None:
                    deferred.add(rq_sj_id)
                    self.imminents.remove(rq_sj_id)
                    continue

                if self.whole_circuit_allocation:
                    # ── WCA v1: a ready SubJob triggers gang allocation for
                    # the whole circuit using the actor rows of all its SubJobs.
                    jid = sj.job_instance_id
                    assignments = self._wca_assignments_from_action(jid, action)
                    if not assignments:
                        deferred.add(rq_sj_id)
                        self.imminents.remove(rq_sj_id)
                        continue
                    scheduled = self._wca_execute_job(
                        jid, assignments, qcore_busy_temp, trigger_time=earliest_start
                    )
                    job_indices = [
                        idx
                        for idx, candidate in enumerate(self.rq)
                        if candidate.job_instance_id == jid
                    ]
                    if not scheduled:
                        deferred.update(job_indices)
                    for idx in job_indices:
                        if idx < len(mapped):
                            mapped[idx] = scheduled
                        self.imminents.discard(idx)

                else:
                    # ── OMUSA: execute the subjob immediately ────────────────
                    exec_time = sj.estimated_exec_time
                    sj_key = self._retention_key(sj)
                    orphan_entries = list(self._orphan_retentions.get(sj_key, []))
                    account_orphan_teledata = bool(
                        orphan_entries
                        and getattr(self, "deferred_orphan_teledata_enabled", False)
                    )
                    orphan_cross_edges = 0
                    orphan_cross_qubits = 0
                    orphan_comm_sum = 0.0
                    orphan_comm_delay = 0.0

                    # === Teledata cost (multi-hop via mesh, with contention) ===
                    teledata_finish = 0.0
                    mesh_snapshot = None
                    if self.mesh is not None:
                        rng_state = None
                        if (
                            self.mesh.teledata_failure_enabled
                            and self.mesh.rng is not None
                        ):
                            rng_state = deepcopy(self.mesh.rng.bit_generator.state)
                        mesh_snapshot = (
                            self.mesh._link_busy_until.copy(),
                            len(self.mesh.transfer_history),
                            rng_state,
                        )
                    if static_homes is not None:
                        from omusa.partitioners.static_runtime import (
                            static_transfer_finish,
                        )

                        earliest_start = static_transfer_finish(
                            self, sj, static_homes, earliest_start
                        )
                    elif sj.dependencies:
                        for dep_idx in sj.dependencies:
                            dep_sj = self.rq[dep_idx]
                            if (
                                dep_sj.qcore_id is not None
                                and dep_sj.qcore_id != assigned_qcore
                            ):
                                n_qubits = dep_sj.shared_qubits_out.get(rq_sj_id, 1)
                                if self.mesh is not None:
                                    route = self.mesh.compute_route(
                                        dep_sj.qcore_id, assigned_qcore
                                    )
                                    record = not self.training_mode
                                    xfer_fin, _ = self.mesh.schedule_transfer(
                                        route,
                                        n_qubits,
                                        earliest_start=dep_sj.finish_time,
                                        src_core=dep_sj.qcore_id,
                                        dst_core=assigned_qcore,
                                        job_instance_id=sj.job_instance_id,
                                        subjob_id=sj.subjob_id,
                                        record=record,
                                    )
                                    teledata_finish = max(teledata_finish, xfer_fin)
                                else:
                                    teledata_finish = max(
                                        teledata_finish,
                                        dep_sj.finish_time
                                        + self.teledata_cost * n_qubits,
                                    )
                        earliest_start = max(earliest_start, teledata_finish)
                    elif account_orphan_teledata:
                        for _, parent_qcore, transferred in orphan_entries:
                            if parent_qcore == assigned_qcore:
                                continue
                            n_qubits = max(len(transferred), 1)
                            if self.mesh is not None:
                                route = self.mesh.compute_route(
                                    parent_qcore, assigned_qcore
                                )
                                xfer_fin, _ = self.mesh.schedule_transfer(
                                    route,
                                    n_qubits,
                                    earliest_start=earliest_start,
                                    src_core=parent_qcore,
                                    dst_core=assigned_qcore,
                                    job_instance_id=sj.job_instance_id,
                                    subjob_id=sj.subjob_id,
                                    record=not self.training_mode,
                                )
                                hops = self.mesh.hop_count(parent_qcore, assigned_qcore)
                                delay = (
                                    hops
                                    * math.ceil(
                                        n_qubits / self.mesh.comm_qubits_per_link
                                    )
                                    * self.teledata_cost
                                )
                            else:
                                delay = self.teledata_cost * n_qubits
                                xfer_fin = earliest_start + delay
                            teledata_finish = max(teledata_finish, xfer_fin)
                            orphan_comm_delay = max(orphan_comm_delay, delay)
                            orphan_comm_sum += delay
                            orphan_cross_edges += 1
                            orphan_cross_qubits += n_qubits
                        earliest_start = max(earliest_start, teledata_finish)

                    if osdqc is not None or kaur is not None:
                        # Both policy bridges just computed this exact capacity
                        # start against the same reservations. Repeating the
                        # interval sweep here is expensive and cannot change
                        # before this single-threaded commit.
                        start_time = float(prediction.finish - sj.estimated_exec_time)
                    else:
                        start_time = _earliest_start_on_core(
                            assigned_qcore,
                            sj,
                            earliest_start,
                            latest_start=(
                                self.current_time + self.scheduling_period
                                if account_orphan_teledata
                                else None
                            ),
                        )
                    if start_time is None:
                        if mesh_snapshot is not None:
                            link_state, history_size, rng_state = mesh_snapshot
                            self.mesh._link_busy_until = link_state
                            del self.mesh.transfer_history[history_size:]
                            if rng_state is not None:
                                self.mesh.rng.bit_generator.state = rng_state
                        deferred.add(rq_sj_id)
                        self.imminents.remove(rq_sj_id)
                        continue

                    if static_homes is not None:
                        from omusa.partitioners.static_runtime import (
                            commit_partition_cores,
                        )

                        commit_partition_cores(self, sj, static_homes)

                    # === Release retained qubits from predecessors ===
                    for dep_idx in sj.dependencies:
                        dep_sj = self.rq[dep_idx]
                        dep_key = self._retention_key(dep_sj)
                        if (
                            dep_sj.qcore_id is not None
                            and dep_key in self.qcore_retained[dep_sj.qcore_id]
                        ):
                            old_retained = self.qcore_retained[dep_sj.qcore_id][dep_key]
                            transferred = self._transferred_qubits_for_child(
                                dep_sj, rq_sj_id
                            )
                            _release_retention_reservation(
                                dep_sj.qcore_id, dep_key, transferred, start_time
                            )
                            new_retained = old_retained - transferred
                            if new_retained:
                                self.qcore_retained[dep_sj.qcore_id][
                                    dep_key
                                ] = new_retained
                                self._close_retention_phase(
                                    dep_sj, start_time, len(new_retained)
                                )
                            else:
                                del self.qcore_retained[dep_sj.qcore_id][dep_key]
                                self._close_retention_phase(dep_sj, start_time, 0)
                            qcore_busy_temp[dep_sj.qcore_id] = max(
                                qcore_busy_temp[dep_sj.qcore_id], start_time
                            )

                    # === Release orphan retentions from completed parents ===
                    if sj_key in self._orphan_retentions:
                        for (
                            p_ret_key,
                            p_qcore,
                            transferred,
                        ) in self._orphan_retentions.pop(sj_key):
                            remaining = 0
                            _release_retention_reservation(
                                p_qcore, p_ret_key, transferred, start_time
                            )
                            if p_ret_key in self.qcore_retained[p_qcore]:
                                old_ret = self.qcore_retained[p_qcore][p_ret_key]
                                new_ret = old_ret - transferred
                                if new_ret:
                                    self.qcore_retained[p_qcore][p_ret_key] = new_ret
                                    remaining = len(new_ret)
                                else:
                                    del self.qcore_retained[p_qcore][p_ret_key]
                            self._close_retention_phase_by_key(
                                p_ret_key, start_time, remaining
                            )
                            qcore_busy_temp[p_qcore] = max(
                                qcore_busy_temp[p_qcore], start_time
                            )

                    self.rq[rq_sj_id].start_time = start_time
                    self.rq[rq_sj_id].finish_time = start_time + exec_time
                    self.rq[rq_sj_id].qcore_id = assigned_qcore
                    core_reservations[assigned_qcore].extend(
                        self._execution_reservations(sj, start_time)
                    )
                    self._capacity_revisions[assigned_qcore] += 1

                    # === Accumulate per-job stats ===
                    teledata_total = 0.0
                    if static_homes is not None:
                        from omusa.partitioners.static_runtime import (
                            static_communication_delay,
                        )

                        teledata_total = static_communication_delay(
                            self, sj, static_homes
                        )
                    elif sj.dependencies:
                        for dep_idx in sj.dependencies:
                            dep_sj = self.rq[dep_idx]
                            if (
                                dep_sj.qcore_id is not None
                                and dep_sj.qcore_id != assigned_qcore
                            ):
                                n_qubits = dep_sj.shared_qubits_out.get(rq_sj_id, 1)
                                if self.mesh is not None:
                                    hops = self.mesh.hop_count(
                                        dep_sj.qcore_id, assigned_qcore
                                    )
                                    x = self.mesh.comm_qubits_per_link
                                    td = (
                                        hops
                                        * math.ceil(n_qubits / x)
                                        * self.teledata_cost
                                    )
                                else:
                                    td = self.teledata_cost * n_qubits
                                teledata_total = max(teledata_total, td)
                    self._update_cluster_stats(
                        sj,
                        rq_sj_id,
                        assigned_qcore,
                        start_time,
                        exec_time,
                        max(teledata_total, orphan_comm_delay),
                    )
                    if orphan_cross_edges:
                        stats = self._job_stats.get(sj.job_instance_id)
                        if stats is not None:
                            stats["cross_core_count"] += orphan_cross_edges
                            stats["cross_core_qubits"] += orphan_cross_qubits
                            stats["intercore_comm_time"] += orphan_comm_sum

                    qcore_busy_temp[assigned_qcore] = max(
                        qcore_busy_temp[assigned_qcore],
                        self.rq[rq_sj_id].finish_time,
                    )

                    # === Record in schedule history ===
                    if not self.training_mode:
                        history_key = (sj.job_instance_id, sj.subjob_id)
                        already_recorded = history_key in self._schedule_history_keys
                        retained_count = len(self._retained_qubits_for_successors(sj))
                        if not already_recorded:
                            self._schedule_history_keys.add(history_key)
                            idx = len(self.schedule_history)
                            self.schedule_history.append(
                                {
                                    "job_instance_id": sj.job_instance_id,
                                    "job_id": sj.job_id,
                                    "subjob_id": sj.subjob_id,
                                    "qcore_id": assigned_qcore,
                                    "start_time": start_time,
                                    "finish_time": start_time + exec_time,
                                    "num_qubits_used": sj.num_qubits_used,
                                    "qubits_used": list(sj.qubits_used),
                                    "qubit_lifetimes": dict(sj.qubit_lifetimes),
                                    "absolute_deadline": sj.absolute_deadline,
                                    "is_last": sj.is_last,
                                    "has_children": bool(sj.children),
                                    "retained_until": None,
                                    "num_retained_qubits": retained_count,
                                    "retention_phases": [],
                                    **(
                                        {
                                            "static_partition_id": sj.static_partition_id,
                                            "remote_source_partition": sj.remote_source_partition,
                                        }
                                        if static_homes is not None
                                        else {}
                                    ),
                                }
                            )
                            self._schedule_history_index[history_key] = idx
                        else:
                            idx = self._schedule_history_index.get(history_key)
                            if idx is not None:
                                rec = self.schedule_history[idx]
                                rec["qcore_id"] = assigned_qcore
                                rec["start_time"] = start_time
                                rec["finish_time"] = start_time + exec_time
                                rec["num_retained_qubits"] = retained_count
                                rec["qubit_lifetimes"] = dict(sj.qubit_lifetimes)
                                rec["retention_phases"] = []

                    # === Qubit retention ===
                    if sj.children:
                        ret_key = self._retention_key(sj)
                        retained_qubits = self._retained_qubits_for_successors(sj)
                        if retained_qubits:
                            self.qcore_retained[assigned_qcore][
                                ret_key
                            ] = retained_qubits
                            core_reservations[assigned_qcore].append(
                                {
                                    "start": start_time + exec_time,
                                    "end": math.inf,
                                    "qubits": retained_qubits,
                                    "kind": "retention",
                                    "key": ret_key,
                                }
                            )
                            self._capacity_revisions[assigned_qcore] += 1
                            self.rq[rq_sj_id].retained_until = None
                            self._open_retention_phase(
                                sj, start_time + exec_time, len(retained_qubits)
                            )

                    mapped[rq_sj_id] = True
                    self.imminents.remove(rq_sj_id)
                    # Activate children whose deps are all mapped
                    self.imminents.update(
                        [
                            c
                            for c in sj.children
                            if c < len(mapped)
                            and c not in deferred
                            and mapped[self.rq[c].dependencies].all()
                        ]
                    )

                di += 1

            # === Process completions (no reward logic here — reward computed centrally) ===
            # The list is rebuilt below, but SubJob objects are intentionally
            # reused. A deep copy duplicated the whole DAG every scheduling
            # period without providing snapshot semantics used by OMUSA.
            expired_jobs = self._expired_droppable_job_ids()
            step_dropped_jobs = set()
            released_dropped_jobs = set()
            self.old_rq = list(self.rq)
            self.rq.clear()

            dependencies_conversion_table = {}

            for rq_sj_id, sj in enumerate(self.old_rq):
                jid = sj.job_instance_id
                if jid in expired_jobs:
                    self._mark_job_failed_once(jid, step_dropped_jobs)
                    if jid not in released_dropped_jobs:
                        self._release_job_retention(jid, self.current_time)
                        released_dropped_jobs.add(jid)
                    continue

                # ── Deferred: not yet scheduled ──
                if sj.start_time is None:
                    if sj.job_instance_id not in expired_jobs:
                        # Deadline still valid — always keep
                        self.rq.append(sj)
                        dependencies_conversion_table[rq_sj_id] = len(self.rq) - 1
                    else:
                        # Deadline expired — drop.  Mark job as failed (will
                        # never complete) and release orphan retentions.
                        self._mark_job_failed_once(jid, step_dropped_jobs)
                        child_key = self._retention_key(sj)
                        if child_key in self._orphan_retentions:
                            for p_ret_key, p_qcore, _ in self._orphan_retentions.pop(
                                child_key
                            ):
                                remaining = 0
                                if p_ret_key in self.qcore_retained[p_qcore]:
                                    del self.qcore_retained[p_qcore][p_ret_key]
                                self._close_retention_phase_by_key(
                                    p_ret_key, self.current_time, remaining
                                )
                    continue

                # ── Long-tail: started but NOT yet finished ──
                # The subjob is still running on its core.  Keep it in rq
                # so that children see the dependency and the scheduler
                # knows the core is occupied.
                if (
                    sj.start_time <= self.current_time
                    and sj.finish_time > self.current_time
                ):
                    self.qcore_busy_until[sj.qcore_id] = max(
                        self.qcore_busy_until[sj.qcore_id], sj.finish_time
                    )
                    self.rq.append(sj)
                    dependencies_conversion_table[rq_sj_id] = len(self.rq) - 1
                    continue

                # ── Not-yet-started: scheduled but start_time > current_time ──
                # The scheduling loop assigned a future start, but the
                # period ended before execution began.  Reset to deferred
                # so the subjob can be rescheduled in the next period.
                if sj.start_time > self.current_time:
                    if self.whole_circuit_allocation and sj.wca_assigned:
                        if sj.qcore_id is not None:
                            self.qcore_busy_until[sj.qcore_id] = max(
                                self.qcore_busy_until[sj.qcore_id],
                                sj.finish_time,
                            )
                        self.rq.append(sj)
                        dependencies_conversion_table[rq_sj_id] = len(self.rq) - 1
                        continue

                    ret_key = self._retention_key(sj)
                    if (
                        sj.qcore_id is not None
                        and ret_key in self.qcore_retained[sj.qcore_id]
                    ):
                        del self.qcore_retained[sj.qcore_id][ret_key]
                        self._close_retention_phase(sj, self.current_time, 0)
                    # Allow re-recording in schedule_history on next scheduling
                    history_key = (sj.job_instance_id, sj.subjob_id)
                    self._schedule_history_keys.discard(history_key)
                    sj.start_time = None
                    sj.finish_time = None
                    sj.qcore_id = None
                    # WCA: if a circuit's bulk schedule landed in the future and
                    # all its subjobs were reset, allow the whole circuit to be
                    # re-assigned in the next step.
                    if self.whole_circuit_allocation and sj.wca_assigned:
                        jid = sj.job_instance_id
                        sj.wca_assigned = False
                        self._wca_pending.pop(jid, None)
                    self.rq.append(sj)
                    dependencies_conversion_table[rq_sj_id] = len(self.rq) - 1
                    continue

                # ── Fully completed: started AND finished by current_time ──
                if sj.start_time <= self.current_time:
                    self.qcore_busy_until[sj.qcore_id] = max(
                        self.qcore_busy_until[sj.qcore_id], sj.finish_time
                    )
                    self.executed_sjs += 1

                    # Count completed cluster for this job
                    jid = sj.job_instance_id
                    self._job_clusters_done[jid] = (
                        self._job_clusters_done.get(jid, 0) + 1
                    )
                    stats = self._job_stats.get(jid)

                    if stats is not None and getattr(self, "reward_mode", None) in (
                        "coherence",
                        "deadline_misses",
                        "response_time",
                    ):
                        from omusa.coherence import record_execution

                        record_execution(
                            stats, sj, self._relative_execution_profile(sj)
                        )

                    # Check if ALL clusters of this job are now done
                    if (
                        stats
                        and not stats["completed"]
                        and self._job_clusters_done[jid] >= stats["num_clusters"]
                    ):
                        stats["completed"] = True
                        step_completed_jobs.append(jid)

                    # Release retention for completed SubJobs whose children
                    # have ALL been executed (no more qubits to hold).
                    ret_key = self._retention_key(sj)
                    if (
                        sj.qcore_id is not None
                        and ret_key in self.qcore_retained[sj.qcore_id]
                    ):
                        all_children_done = all(
                            self.old_rq[c].finish_time is not None
                            and self.old_rq[c].finish_time <= self.current_time
                            for c in sj.children
                            if c < len(self.old_rq)
                        )
                        if all_children_done:
                            del self.qcore_retained[sj.qcore_id][ret_key]
                            self._close_retention_phase(sj, self.current_time, 0)
                        else:
                            for c in sj.children:
                                if c < len(self.old_rq):
                                    child_sj = self.old_rq[c]
                                    child_finished = (
                                        child_sj.finish_time is not None
                                        and child_sj.finish_time <= self.current_time
                                    )
                                    if not child_finished:
                                        child_key = self._retention_key(child_sj)
                                        transferred = (
                                            self._transferred_qubits_for_child(sj, c)
                                        )
                                        self._orphan_retentions.setdefault(
                                            child_key, []
                                        ).append((ret_key, sj.qcore_id, transferred))

                    # HRT feasibility check
                    if sj.is_hrt and sj.finish_time > sj.absolute_deadline:
                        hrt_feasible = False

            # === Compute unified reward ===
            reward = self._compute_reward(
                step_completed_jobs
            ) + self._compute_dropped_job_penalty(step_dropped_jobs)

            # In training mode, release metadata for completed jobs
            # to prevent within-episode memory growth.
            if self.training_mode:
                for jid in set(step_completed_jobs) | step_dropped_jobs:
                    self._active_jobs.pop(jid, None)
                    self._job_subjob_specs.pop(jid, None)
                    self._job_qiskit_circuits.pop(jid, None)
                    self._job_clusters_done.pop(jid, None)
                    # Keep _job_stats around until end for final summary

            # Clear imminents and rebuild
            self.imminents.clear()

            for rq_sj_id in range(len(self.rq)):
                self.rq[rq_sj_id].dependencies = [
                    dependencies_conversion_table[d]
                    for d in self.rq[rq_sj_id].dependencies
                    if d in dependencies_conversion_table
                ]
                # Only add to imminents if not already executing (long-tail).
                # In WCA mode, also exclude subjobs that have already been
                # assigned a core (wca_assigned=True) so they are not
                # re-offered to the RL before bulk execution fires.
                wca_already_assigned = (
                    self.whole_circuit_allocation and self.rq[rq_sj_id].wca_assigned
                )
                if (
                    len(self.rq[rq_sj_id].dependencies) == 0
                    and self.rq[rq_sj_id].start_time is None
                    and not wca_already_assigned
                ):
                    self.imminents.add(rq_sj_id)
                self.rq[rq_sj_id].children = [
                    dependencies_conversion_table[d]
                    for d in self.rq[rq_sj_id].children
                    if d in dependencies_conversion_table
                ]
                # Remap shared_qubits_out keys to new rq indices
                self.rq[rq_sj_id].shared_qubits_out = {
                    dependencies_conversion_table[k]: v
                    for k, v in self.rq[rq_sj_id].shared_qubits_out.items()
                    if k in dependencies_conversion_table
                }
                self.rq[rq_sj_id].transferred_qubits_out = {
                    dependencies_conversion_table[k]: v
                    for k, v in self.rq[rq_sj_id].transferred_qubits_out.items()
                    if k in dependencies_conversion_table
                }

        # ── Zombie retention cleanup ──
        # After completions, some retention entries may linger on a Q-core
        # whose parent left rq and whose children have all been handled
        # (orphan entries popped).  These "zombie" retentions permanently
        # waste capacity.  Force-release them.
        rq_ret_keys = {(sj.job_instance_id, sj.subjob_id) for sj in self.rq}
        orphan_parent_keys = set()
        for child_entries in self._orphan_retentions.values():
            for p_ret_key, p_qc, _ in child_entries:
                orphan_parent_keys.add((p_ret_key, p_qc))
        for qc in range(self.num_qcores):
            zombie_keys = [
                rk
                for rk in self.qcore_retained[qc]
                if rk not in rq_ret_keys and (rk, qc) not in orphan_parent_keys
            ]
            for rk in zombie_keys:
                del self.qcore_retained[qc][rk]
                self._close_retention_phase_by_key(rk, self.current_time, 0)

        # Advance Q-core timelines
        for q in range(self.num_qcores):
            self.qcore_busy_until[q] = max(self.qcore_busy_until[q], self.current_time)
        self.sa_busy_until = self.qcore_busy_until  # legacy alias

        # === Generate next state ===
        if self.next_state_mode == "standard":
            reward += self._new_jobs_arrival_with_penalty()
            rb_next_state = self.encode_state()
            actor_next_state = rb_next_state
        elif self.next_state_mode == "nonewjobs":
            rb_next_state = self.encode_state()
            reward += self._new_jobs_arrival_with_penalty()
            actor_next_state = self.encode_state()
        else:
            rb_next_state = self.encode_state()
            reward += self._new_jobs_arrival_with_penalty()
            actor_next_state = self.encode_state()

        if self.normalize_reward and self.scheduling_period <= 0:
            reward = reward * (self.scale / (self.alpha - 1)) / timeskip

        done = len(self.rq) == 0

        if self.imminents:
            assert max(self.imminents) < len(
                self.rq
            ), f"Stale imminents index: max={max(self.imminents)}, len(rq)={len(self.rq)}"

        self.sort_ready_queue()

        return actor_next_state, rb_next_state, reward, done, hrt_feasible, energy

    # ------------------------------------------------------------------
    #  Unified reward computation
    # ------------------------------------------------------------------

    def _update_cluster_stats(
        self, sj, rq_sj_id, assigned_qcore, start_time, exec_time, teledata_delay
    ):
        """Accumulate per-job stats when a cluster is placed on a core."""
        jid = sj.job_instance_id
        stats = self._job_stats.get(jid)
        if stats is None:
            return

        s = start_time
        f = start_time + exec_time

        # Track first start / last finish
        if stats["start_time"] is None or s < stats["start_time"]:
            stats["start_time"] = s
        if stats["finish_time"] is None or f > stats["finish_time"]:
            stats["finish_time"] = f

        # Queue wait: time from "ready" to actual start
        if sj.dependencies:
            dep_finish_max = max(
                (
                    self.rq[d].finish_time
                    for d in sj.dependencies
                    if self.rq[d].finish_time is not None
                ),
                default=stats["arrival_time"],
            )
            ready_time = dep_finish_max + teledata_delay
        else:
            ready_time = stats["arrival_time"]
        cluster_queue_wait = max(0.0, s - ready_time)
        stats["queue_wait_time"] += cluster_queue_wait

        # Stall: for each parent→child edge, harmful post-execution idle
        cluster_stall = 0.0
        for dep_idx in sj.dependencies:
            dep_sj = self.rq[dep_idx]
            if dep_sj.finish_time is not None:
                gap = max(0.0, s - dep_sj.finish_time)
                cluster_stall += gap
        stats["stall_time"] += cluster_stall

        if getattr(sj, "static_partition_id", None) is not None:
            from omusa.partitioners.static_runtime import static_communication_stats

            static_communication_stats(self, sj, stats)
            return

        # Intercore comm: teledata cost accounting for multi-hop routing
        cluster_comm = 0.0
        for dep_idx in sj.dependencies:
            dep_sj = self.rq[dep_idx]
            if dep_sj.qcore_id is not None and dep_sj.qcore_id != assigned_qcore:
                n_qubits = dep_sj.shared_qubits_out.get(rq_sj_id, 1)
                if self.mesh is not None:
                    hops = self.mesh.hop_count(dep_sj.qcore_id, assigned_qcore)
                    x = self.mesh.comm_qubits_per_link
                    cluster_comm += hops * math.ceil(n_qubits / x) * self.teledata_cost
                else:
                    cluster_comm += self.teledata_cost * n_qubits
                stats["cross_core_count"] += 1
                stats["cross_core_qubits"] += n_qubits
        stats["intercore_comm_time"] += cluster_comm

    def _compute_reward(self, completed_jids):
        """Sum of per-job completion rewards for this step.

        Reward design (bounded, no step penalty):
        - Latency mode:  reward = 2·(ideal/actual) − 1  ∈ (−1, +1]
        - Deadline mode:  met → [+0.5, +1.0],  missed → [−1.0, −0.5]

        With ~5 jobs completing per step, per-step reward is in ~[−5, +5].
        Over a 200-step episode, total ∈ ~[−1000, +1000].
        """
        total = 0.0
        for jid in completed_jids:
            total += self._compute_completion_reward(jid)
        return total

    def _compute_dropped_job_penalty(self, dropped_jids):
        """Penalize actor-caused deadline drops once per circuit."""
        if getattr(self, "reward_mode", None) == "response_time":
            return (
                -len(dropped_jids)
                * self.response_timeout_ns
                / self._response_time_reward_scale_ns
            )
        total = 0.0
        for jid in dropped_jids:
            total += self._dropped_job_penalty
            stats = self._job_stats.get(jid)
            if stats is not None and stats.get("is_hrt", False):
                total += self.hrt_miss_penalty
        return total

    def _compute_rejected_job_penalty(self, rejected_count):
        """Penalize admission rejections caused by persistent backlog."""
        return float(rejected_count) * getattr(self, "_rejected_job_penalty", -0.25)

    def _new_jobs_arrival_with_penalty(self):
        rejected_before = getattr(self, "total_rejected_jobs", 0)
        self.new_jobs_arrival()
        rejected_after = getattr(self, "total_rejected_jobs", rejected_before)
        return self._compute_rejected_job_penalty(rejected_after - rejected_before)

    def _compute_completion_reward(self, jid):
        """Compute reward when job *jid* completes.  Dispatches by mode."""
        stats = self._job_stats.get(jid)
        if stats is None:
            return 0.0

        eps = 1.0  # 1 ns epsilon

        if self.reward_mode in ("coherence", "deadline_misses", "response_time"):
            from omusa.coherence import execution_metrics, reward_components

            executions = stats.pop("_coherence_executions", None)
            if executions:
                stats.update(execution_metrics(list(executions.values())))
            stats.update(reward_components(stats))

        # Record latency for evaluation metrics
        real_latency = self._actual_job_latency(stats)
        ideal_latency = stats["ideal_latency"]
        arch_ideal_latency = stats.get("arch_ideal_latency", ideal_latency)
        self._completed_job_latencies.append(
            (real_latency, ideal_latency, arch_ideal_latency)
        )

        if self.reward_mode in ("deadline", "deadline_misses"):
            reward = self._compute_deadline_reward(stats, eps)
        elif self.reward_mode == "response_time":
            self._compute_deadline_reward(stats, eps)  # Diagnostics only.
            # One fixed scale for every job, mesh and communication cost.
            # Mean reward is exactly minus mean response time divided by scale.
            reward = (
                -(stats["finish_time"] - stats["arrival_time"])
                / self._response_time_reward_scale_ns
            )
        elif self.reward_mode == "coherence":
            # Maintain deadline diagnostics, but do not include deadline slack
            # or arrival-relative latency in this completion objective.
            self._compute_deadline_reward(stats, eps)
            reward = (
                self._reward_w_latency * stats["execution_reward_component"]
                + self._reward_w_stall * stats["stall_reward_component"]
            )
        else:
            reward = self._compute_latency_reward(stats, eps)

        return reward

    def _actual_job_latency(self, stats):
        """Return execution latency, or response time for online scheduling."""
        if stats["finish_time"] is None:
            return 0.0
        if getattr(self, "_latency_reward_uses_response_time", False) and getattr(
            self, "reward_mode", None
        ) not in ("coherence", "deadline_misses"):
            return max(
                float(stats["finish_time"]) - float(stats["arrival_time"]),
                0.0,
            )
        if stats["start_time"] is None:
            return 0.0
        return max(
            float(stats["finish_time"]) - float(stats["start_time"]),
            0.0,
        )

    def _compute_deadline_reward(self, stats, eps):
        """Deadline mode — bounded reward ∈ [−1, +1].

        Met:    reward = +0.5 + 0.5 · slack_fraction   → [+0.5, +1.0]
        Missed: reward = −0.5 − 0.5 · min(lateness, 1) → [−1.0, −0.5]

        The ±0.5 discontinuity at the deadline gives a clear signal.
        In deadline_misses mode, return only 0 for a hit or -1 for a miss;
        slack, lateness, tenant balancing and HRT weighting do not contribute.
        """
        finish = stats["finish_time"]
        deadline = stats["deadline"]
        arrival = stats["arrival_time"]
        window = max(deadline - arrival, eps)
        owner = stats["owner"]
        is_hrt = stats.get("is_hrt", False)

        if finish <= deadline:
            if is_hrt:
                self.deadline_hits_hrt += 1
            else:
                self.deadline_hits_be += 1
            if owner is not None:
                self.deadline_hits_per_tenant[owner] += 1
            if self.reward_mode == "deadline_misses":
                return 0.0
            slack = (deadline - finish) / window
            reward = 0.5 + 0.5 * slack
        else:
            if is_hrt:
                self.deadline_misses_hrt += 1
            else:
                self.deadline_misses_be += 1
            if self.reward_mode == "deadline_misses":
                return -1.0
            lateness = min((finish - deadline) / window, 1.0)
            reward = -0.5 - 0.5 * lateness
            if is_hrt:
                reward += self.hrt_miss_penalty

        # Tenant balancing
        if owner is not None and self.enable_balancing_reward:
            target = stats["target_slasr"]
            actual = self.deadline_hits_per_tenant[owner] / max(
                self.arrived_jobs_per_tenant[owner], 1e-8
            )
            reward -= abs(target - actual) * 0.1

        return reward

    def _compute_latency_reward(self, stats, eps):
        """Latency mode — multi-component bounded reward.

        Three components, each bounded, combined with configurable weights:

        1. **Latency efficiency** (log-scale for gradient across 1×–64× range):
           r_lat = 1 − 2·min(log₂(actual/ideal) / cap, 1)
           ratio=1 → +1, ratio=8 → 0, ratio=64 → −1.
           Implicitly penalises cross-core teledata (increases actual latency).

        2. **Deadline compliance** (asymmetric: mild bonus, harsh penalty):
           Met:    r_dl = 0.5 · min(slack / relative_deadline, 1)  ∈ [0, +0.5]
           Missed: r_dl = −2 − min(lateness / relative_deadline, 1) ∈ [−3, −2]
           A single miss costs as much as ~25 perfect hits.

        3. **Inter-subjob stall** (gap between parent finish → child start):
           r_stall = −min(stall_per_cluster / (period · saturation), 1) ∈ [−1, 0]
           Encourages the scheduler to keep dependent subjobs pipelined tightly.

        Default weights: 0.40 latency + 0.40 deadline + 0.20 stall.
        Per-job reward range: approx [−1.6, +0.6].
        """
        actual_lat = self._actual_job_latency(stats)
        ideal = max(stats["ideal_latency"], eps)
        finish = stats["finish_time"]
        deadline = stats["deadline"]
        relative_dl = max(stats["relative_deadline"], eps)
        owner = stats["owner"]
        is_hrt = stats.get("is_hrt", False)

        # --- Component 1: Latency efficiency (log-scale) ---
        if actual_lat <= 0:
            r_latency = 1.0
        else:
            ratio = max(actual_lat / ideal, 1.0)
            log_ratio = math.log2(ratio)
            cap = self._reward_latency_log_cap
            r_latency = 1.0 - 2.0 * min(log_ratio / cap, 1.0)

        # --- Component 2: Deadline compliance (asymmetric) ---
        if finish <= deadline:
            if is_hrt:
                self.deadline_hits_hrt += 1
            else:
                self.deadline_hits_be += 1
            if owner is not None:
                self.deadline_hits_per_tenant[owner] += 1
            slack_frac = (deadline - finish) / relative_dl
            r_deadline = 0.5 * min(slack_frac, 1.0)
        else:
            if is_hrt:
                self.deadline_misses_hrt += 1
            else:
                self.deadline_misses_be += 1
            lateness_frac = min((finish - deadline) / relative_dl, 1.0)
            r_deadline = -2.0 - lateness_frac
            if is_hrt:
                r_deadline += self.hrt_miss_penalty

        # --- Component 3: Inter-subjob stall ---
        num_clusters = max(stats["num_clusters"], 1)
        stall_per_cluster = stats["stall_time"] / num_clusters
        stall_norm = stall_per_cluster / self.scheduling_period
        sat = self._reward_stall_saturation
        r_stall = -min(stall_norm / sat, 1.0)

        # --- Weighted combination ---
        w_lat = self._reward_w_latency
        w_dl = self._reward_w_deadline
        w_st = self._reward_w_stall
        reward = w_lat * r_latency + w_dl * r_deadline + w_st * r_stall

        return reward

    # ------------------------------------------------------------------
    #  Latency evaluation metrics
    # ------------------------------------------------------------------

    def latency_metrics(self):
        """Compute aggregate latency-based evaluation metrics.

        Returns a dict with:
          - num_completed_jobs: number of jobs with recorded latency
          - avg_real_latency: mean real end-to-end latency (ns)
          - avg_ideal_latency: mean ideal/critical-path latency (ns, no arch overhead)
          - avg_arch_ideal_latency: mean best-achievable latency on our mesh (ns)
          - avg_latency_ratio: mean(real / ideal) across jobs
          - avg_arch_latency_ratio: mean(real / arch_ideal) across jobs
          - avg_latency_overhead: mean((real - ideal) / ideal) across jobs
          - avg_arch_latency_overhead: mean((real - arch_ideal) / arch_ideal) across jobs
          - total_real_latency: sum of all real latencies
          - total_ideal_latency: sum of all ideal latencies
          - total_arch_ideal_latency: sum of all arch_ideal latencies
          - per_job: list of per-job (real, ideal, arch_ideal, ratio, arch_ratio) tuples
        """
        n = len(self._completed_job_latencies)
        if n == 0:
            return {
                "num_completed_jobs": 0,
                "avg_real_latency": 0.0,
                "avg_ideal_latency": 0.0,
                "avg_arch_ideal_latency": 0.0,
                "avg_latency_ratio": 0.0,
                "avg_arch_latency_ratio": 0.0,
                "avg_latency_overhead": 0.0,
                "avg_arch_latency_overhead": 0.0,
                "total_real_latency": 0.0,
                "total_ideal_latency": 0.0,
                "total_arch_ideal_latency": 0.0,
                "per_job": [],
            }

        ratios = []
        arch_ratios = []
        overheads = []
        arch_overheads = []
        total_real = 0.0
        total_ideal = 0.0
        total_arch_ideal = 0.0
        per_job = []

        for entry in self._completed_job_latencies:
            real, ideal = entry[0], entry[1]
            arch_ideal = entry[2] if len(entry) > 2 else ideal
            total_real += real
            total_ideal += ideal
            total_arch_ideal += arch_ideal
            ratio = real / ideal if ideal > 0 else float("inf")
            arch_ratio = real / arch_ideal if arch_ideal > 0 else float("inf")
            overhead = (real - ideal) / ideal if ideal > 0 else float("inf")
            arch_overhead = (
                (real - arch_ideal) / arch_ideal if arch_ideal > 0 else float("inf")
            )
            ratios.append(ratio)
            arch_ratios.append(arch_ratio)
            overheads.append(overhead)
            arch_overheads.append(arch_overhead)
            per_job.append((real, ideal, arch_ideal, ratio, arch_ratio))

        return {
            "num_completed_jobs": n,
            "avg_real_latency": total_real / n,
            "avg_ideal_latency": total_ideal / n,
            "avg_arch_ideal_latency": total_arch_ideal / n,
            "avg_latency_ratio": sum(ratios) / n,
            "avg_arch_latency_ratio": sum(arch_ratios) / n,
            "avg_latency_overhead": sum(overheads) / n,
            "avg_arch_latency_overhead": sum(arch_overheads) / n,
            "total_real_latency": total_real,
            "total_ideal_latency": total_ideal,
            "total_arch_ideal_latency": total_arch_ideal,
            "per_job": per_job,
        }

    def job_statistics(self):
        """Aggregate per-job statistics from ``_job_stats`` for completed jobs.

        Returns a dict with averages and totals useful for evaluation.
        """
        completed = [s for s in self._job_stats.values() if s.get("completed")]
        n = len(completed)
        if n == 0:
            return {
                "num_completed": 0,
                "avg_exec_time": 0.0,
                "avg_ideal_latency": 0.0,
                "avg_arch_ideal_latency": 0.0,
                "avg_queue_wait": 0.0,
                "avg_stall_time": 0.0,
                "avg_intercore_comm": 0.0,
                "avg_cross_core_edges": 0.0,
                "avg_cross_core_qubits": 0.0,
                "avg_num_clusters": 0.0,
                "total_cross_core_edges": 0,
                "total_cross_core_qubits": 0,
                "pct_jobs_with_cross_core": 0.0,
                "avg_relative_deadline": 0.0,
                "avg_slack": 0.0,
            }

        t_exec = []
        t_ideal = []
        t_arch_ideal = []
        t_qwait = []
        t_stall = []
        t_comm = []
        t_xedges = []
        t_xqubits = []
        t_clusters = []
        t_reldl = []
        t_slack = []
        n_xcore = 0

        for s in completed:
            exec_t = (
                s["finish_time"] - s["start_time"]
                if s["start_time"] is not None
                else 0.0
            )
            t_exec.append(exec_t)
            t_ideal.append(s["ideal_latency"])
            t_arch_ideal.append(s.get("arch_ideal_latency", s["ideal_latency"]))
            t_qwait.append(s["queue_wait_time"])
            t_stall.append(s["stall_time"])
            t_comm.append(s["intercore_comm_time"])
            t_xedges.append(s["cross_core_count"])
            t_xqubits.append(s["cross_core_qubits"])
            t_clusters.append(s["num_clusters"])
            t_reldl.append(s["relative_deadline"])
            slack = (
                s["deadline"] - s["finish_time"]
                if s["finish_time"] is not None
                else 0.0
            )
            t_slack.append(slack)
            if s["cross_core_count"] > 0:
                n_xcore += 1

        return {
            "num_completed": n,
            "avg_exec_time": sum(t_exec) / n,
            "avg_ideal_latency": sum(t_ideal) / n,
            "avg_arch_ideal_latency": sum(t_arch_ideal) / n,
            "avg_queue_wait": sum(t_qwait) / n,
            "avg_stall_time": sum(t_stall) / n,
            "avg_intercore_comm": sum(t_comm) / n,
            "avg_cross_core_edges": sum(t_xedges) / n,
            "avg_cross_core_qubits": sum(t_xqubits) / n,
            "avg_num_clusters": sum(t_clusters) / n,
            "total_cross_core_edges": sum(t_xedges),
            "total_cross_core_qubits": sum(t_xqubits),
            "pct_jobs_with_cross_core": 100.0 * n_xcore / n,
            "avg_relative_deadline": sum(t_reldl) / n,
            "avg_slack": sum(t_slack) / n,
        }

    # ------------------------------------------------------------------
    #  Whole-Circuit Allocation v2
    # ------------------------------------------------------------------

    def _step_wca2(self, action, scheduling_window_start, timeskip=None):
        """Schedule each circuit as one indivisible gang allocation.

        One actor row corresponds to one circuit. Lower priority values are
        scheduled first. Core scores rank the cores used to host the complete
        logical-qubit set. Every selected core is reserved exclusively from
        the common start time until the whole circuit finishes.
        """
        step_completed_jobs = []
        hrt_feasible = True
        self.old_rq = deepcopy(self.rq)

        pending_indices = [
            i for i, circuit in enumerate(self.rq) if circuit.start_time is None
        ]
        pending_indices.sort(key=lambda i: float(action[i, 0]))

        for rq_idx in pending_indices:
            circuit = self.rq[rq_idx]
            if self.current_time >= circuit.absolute_deadline:
                continue

            core_scores = action[rq_idx, 1 : 1 + self.num_qcores]
            selection = self._wca2_select_cores(
                circuit.wca2_num_logical_qubits,
                core_scores,
            )
            if selection is None:
                continue
            selected_cores, qubit_allocation = selection

            start_time = max(
                scheduling_window_start,
                circuit.arrival_time,
                *(self.qcore_busy_until[core] for core in selected_cores),
            )
            if start_time > self.current_time:
                continue
            plan = self._wca2_plan_circuit(
                circuit,
                selected_cores,
                qubit_allocation,
                start_time,
            )
            finish_time = plan["finish_time"]

            circuit.start_time = start_time
            circuit.finish_time = finish_time
            circuit.qcore_id = selected_cores[0]
            circuit.wca2_selected_cores = list(selected_cores)
            circuit.wca2_qubit_allocation = {
                core: list(qubits) for core, qubits in qubit_allocation.items()
            }
            circuit.wca2_internal_assignments = dict(plan["internal_assignments"])

            for core in selected_cores:
                self.qcore_busy_until[core] = finish_time

            stats = self._job_stats.get(circuit.job_instance_id)
            if stats is not None:
                stats["start_time"] = start_time
                stats["finish_time"] = finish_time
                stats["queue_wait_time"] = max(0.0, start_time - stats["arrival_time"])
                stats["stall_time"] = 0.0
                stats["intercore_comm_time"] = plan["communication_time"]
                stats["cross_core_count"] = plan["cross_core_count"]
                stats["cross_core_qubits"] = plan["cross_core_qubits"]

            if not self.training_mode:
                self._record_wca2_schedule(
                    circuit,
                    selected_cores,
                    qubit_allocation,
                    start_time,
                    finish_time,
                    plan,
                )

        remaining = []
        expired_unstarted_jobs = self._expired_unstarted_job_ids()
        step_dropped_jobs = set()
        for circuit in self.rq:
            jid = circuit.job_instance_id
            if circuit.start_time is None:
                if jid not in expired_unstarted_jobs:
                    remaining.append(circuit)
                else:
                    if jid not in self._job_failed:
                        self._job_failed.add(jid)
                        step_dropped_jobs.add(jid)
                        stats = self._job_stats.get(jid)
                        if stats and stats.get("is_hrt"):
                            self.deadline_misses_hrt += 1
                            hrt_feasible = False
                        elif stats:
                            self.deadline_misses_be += 1
                continue

            if circuit.finish_time > self.current_time:
                remaining.append(circuit)
                continue

            self.executed_sjs += 1
            self._job_clusters_done[jid] = 1
            stats = self._job_stats.get(jid)
            if stats is not None and not stats["completed"]:
                stats["completed"] = True
                step_completed_jobs.append(jid)
            if circuit.is_hrt and circuit.finish_time > circuit.absolute_deadline:
                hrt_feasible = False

        self.rq = remaining
        reward = self._compute_reward(
            step_completed_jobs
        ) + self._compute_dropped_job_penalty(step_dropped_jobs)

        if self.training_mode:
            for jid in set(step_completed_jobs) | step_dropped_jobs:
                self._active_jobs.pop(jid, None)
                self._job_subjob_specs.pop(jid, None)
                self._job_qiskit_circuits.pop(jid, None)
                self._job_clusters_done.pop(jid, None)

        self.imminents = {
            i for i, circuit in enumerate(self.rq) if circuit.start_time is None
        }

        for q in range(self.num_qcores):
            self.qcore_busy_until[q] = max(self.qcore_busy_until[q], self.current_time)
        self.sa_busy_until = self.qcore_busy_until

        if self.next_state_mode == "standard":
            reward += self._new_jobs_arrival_with_penalty()
            rb_next_state = self.encode_state()
            actor_next_state = rb_next_state
        elif self.next_state_mode == "nonewjobs":
            rb_next_state = self.encode_state()
            reward += self._new_jobs_arrival_with_penalty()
            actor_next_state = self.encode_state()
        else:
            rb_next_state = self.encode_state()
            reward += self._new_jobs_arrival_with_penalty()
            actor_next_state = self.encode_state()

        if self.normalize_reward and self.scheduling_period <= 0:
            reward = reward * (self.scale / (self.alpha - 1)) / timeskip

        done = len(self.rq) == 0
        self.sort_ready_queue()
        return (
            actor_next_state,
            rb_next_state,
            reward,
            done,
            hrt_feasible,
            0.0,
        )

    def _wca2_select_cores(self, num_qubits, core_scores):
        """Select the actor-ranked minimum core set covering *num_qubits*."""
        ranked_cores = [int(core) for core in np.argsort(-np.asarray(core_scores))]
        selected = []
        total_capacity = 0
        for core in ranked_cores:
            capacity = self.effective_capacities[core]
            if capacity <= 0:
                continue
            selected.append(core)
            total_capacity += capacity
            if total_capacity >= num_qubits:
                break
        if total_capacity < num_qubits:
            return None

        allocation = {}
        next_qubit = 0
        for core in selected:
            count = min(
                self.effective_capacities[core],
                num_qubits - next_qubit,
            )
            allocation[core] = list(range(next_qubit, next_qubit + count))
            next_qubit += count
        return selected, allocation

    def _wca2_plan_circuit(self, circuit, selected_cores, qubit_allocation, start_time):
        """Compute internal DAG timing and teledata for one WCA2 circuit."""
        specs = self._job_subjob_specs[circuit.job_instance_id]
        specs_by_id = {spec["subjob_id"]: spec for spec in specs}
        core_rank = {core: rank for rank, core in enumerate(selected_cores)}
        allocated_sets = {
            core: set(qubits) for core, qubits in qubit_allocation.items()
        }

        internal_assignments = {}
        for spec in specs:
            spec_qubits = set(spec.get("qubits_used", []))
            internal_assignments[spec["subjob_id"]] = max(
                selected_cores,
                key=lambda core: (
                    len(spec_qubits & allocated_sets[core]),
                    -core_rank[core],
                ),
            )

        in_degree = {
            spec["subjob_id"]: len(spec.get("predecessors", [])) for spec in specs
        }
        queue = sorted(sid for sid, degree in in_degree.items() if degree == 0)
        topo = []
        while queue:
            sid = queue.pop(0)
            topo.append(sid)
            for child in specs_by_id[sid].get("successors", []):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
                    queue.sort()
        topo.extend(sid for sid in specs_by_id if sid not in set(topo))

        finish_times = {}
        start_times = {}
        communication_time = 0.0
        cross_core_count = 0
        cross_core_qubits = 0

        for sid in topo:
            spec = specs_by_id[sid]
            my_core = internal_assignments[sid]
            internal_start = start_time

            for pred_sid in spec.get("predecessors", []):
                pred_finish = finish_times[pred_sid]
                pred_core = internal_assignments[pred_sid]
                if pred_core == my_core:
                    internal_start = max(internal_start, pred_finish)
                    continue

                n_qubits = (
                    specs_by_id[pred_sid].get("shared_qubits_out", {}).get(sid, 1)
                )
                if self.mesh is not None:
                    route = self.mesh.compute_route(pred_core, my_core)
                    transfer_finish, _ = self.mesh.schedule_transfer(
                        route,
                        n_qubits,
                        earliest_start=pred_finish,
                        src_core=pred_core,
                        dst_core=my_core,
                        job_instance_id=circuit.job_instance_id,
                        subjob_id=sid,
                        record=not self.training_mode,
                    )
                else:
                    transfer_finish = pred_finish + self.teledata_cost * n_qubits

                internal_start = max(internal_start, transfer_finish)
                communication_time += transfer_finish - pred_finish
                cross_core_count += 1
                cross_core_qubits += n_qubits

            start_times[sid] = internal_start
            finish_times[sid] = internal_start + spec["estimated_exec_time"]

        finish_time = max(finish_times.values(), default=start_time)
        return {
            "finish_time": finish_time,
            "internal_assignments": internal_assignments,
            "internal_start_times": start_times,
            "internal_finish_times": finish_times,
            "communication_time": communication_time,
            "cross_core_count": cross_core_count,
            "cross_core_qubits": cross_core_qubits,
        }

    def _record_wca2_schedule(
        self, circuit, selected_cores, qubit_allocation, start_time, finish_time, plan
    ):
        """Record the exclusive full-circuit reservation on every core."""
        for slot, core in enumerate(selected_cores):
            synthetic_sid = -(slot + 1)
            history_key = (circuit.job_instance_id, synthetic_sid)
            if history_key in self._schedule_history_keys:
                continue
            self._schedule_history_keys.add(history_key)
            self.schedule_history.append(
                {
                    "job_instance_id": circuit.job_instance_id,
                    "job_id": circuit.job_id,
                    "subjob_id": synthetic_sid,
                    "qcore_id": core,
                    "start_time": start_time,
                    "finish_time": finish_time,
                    "num_qubits_used": len(qubit_allocation[core]),
                    "qubits_used": list(qubit_allocation[core]),
                    "absolute_deadline": circuit.absolute_deadline,
                    "is_last": True,
                    "has_children": False,
                    "retained_until": None,
                    "num_retained_qubits": 0,
                    "retention_phases": [],
                    "is_wca2_allocation": True,
                    "wca2_selected_cores": list(selected_cores),
                    "wca2_internal_assignments": dict(plan["internal_assignments"]),
                    "wca2_internal_start_times": dict(plan["internal_start_times"]),
                    "wca2_internal_finish_times": dict(plan["internal_finish_times"]),
                }
            )
            self._schedule_history_index[history_key] = len(self.schedule_history) - 1

    # ------------------------------------------------------------------
    #  Whole-Circuit Allocation v1 bulk execution
    # ------------------------------------------------------------------

    def _wca_assignments_from_action(self, jid, action):
        """Use the actor rows of all current SubJobs of *jid*."""
        assignments = {}
        for rq_idx, sj in enumerate(self.rq):
            if sj.job_instance_id != jid:
                continue
            if rq_idx >= action.shape[0]:
                return {}
            core_scores = action[rq_idx, 1 : 1 + self.num_qcores]
            assignments[sj.subjob_id] = int(np.argmax(core_scores))
        return assignments

    def _wca_execute_job(self, jid, assignments, qcore_busy_temp, trigger_time):
        """Bulk-schedule all subjobs of circuit *jid* in WCA mode.

        WCA v1 keeps OMUSA's SubJob-level actor surface, but once a ready
        SubJob triggers the circuit it allocates all SubJobs as one gang. The
        chosen cores are held from the first common feasible T0 until the last
        internal SubJob completes.
        """
        if not assignments:
            return False

        # Collect current SubJob objects for this circuit from rq.
        # We use the live rq because bulk execution is triggered inside the
        # same scheduling while-loop, before any rq remapping.
        sjid_to_sj = {}
        for sj in self.rq:
            if sj.job_instance_id == jid:
                sjid_to_sj[sj.subjob_id] = sj

        if not sjid_to_sj or set(sjid_to_sj) != set(assignments):
            return False

        qubits_by_core = defaultdict(set)
        for sjid, core in assignments.items():
            if core < 0 or core >= self.num_qcores:
                return False
            qubits_by_core[core] |= self._tagged_qubits(sjid_to_sj[sjid])
        for core, qubits in qubits_by_core.items():
            if len(qubits) > self.effective_capacities[core]:
                return False

        # T0: earliest time ALL required cores are simultaneously free.
        used_cores = set(assignments.values())
        T0 = max([trigger_time] + [qcore_busy_temp[c] for c in used_cores])

        # ── Topological sort (Kahn) by stable subjob_id ──────────────────
        succ_map = {sid: sj.wca_succ_sjids for sid, sj in sjid_to_sj.items()}
        in_deg = {sid: len(sj.wca_pred_sjids) for sid, sj in sjid_to_sj.items()}
        queue = [sid for sid, d in in_deg.items() if d == 0]
        topo = []
        while queue:
            nd = queue.pop(0)
            topo.append(nd)
            for ch in succ_map.get(nd, []):
                if ch in in_deg:
                    in_deg[ch] -= 1
                    if in_deg[ch] == 0:
                        queue.append(ch)
        # Safety: include any nodes not reached (isolated or cycle remnant)
        seen = set(topo)
        for sid in assignments:
            if sid not in seen:
                topo.append(sid)

        # ── Compute start/finish times in topological order ───────────────
        x = self.mesh.comm_qubits_per_link if self.mesh is not None else 1
        finish_times = {}  # sjid -> finish_time

        for sjid in topo:
            sj = sjid_to_sj[sjid]
            my_core = assignments[sjid]

            # Earliest start: no sooner than T0 (all cores reserved from T0)
            t_start = T0

            for pred_sjid in sj.wca_pred_sjids:
                if pred_sjid not in finish_times:
                    continue  # predecessor not in this job (shouldn't happen)
                pred_core = assignments[pred_sjid]
                pred_finish = finish_times[pred_sjid]

                if pred_core != my_core:
                    # Inter-core transfer: account for mesh hops + teledata
                    n_q = sjid_to_sj[pred_sjid].wca_sqo_sjid.get(sjid, 1)
                    if self.mesh is not None:
                        route = self.mesh.compute_route(pred_core, my_core)
                        xfer_fin, _ = self.mesh.schedule_transfer(
                            route,
                            n_q,
                            earliest_start=pred_finish,
                            src_core=pred_core,
                            dst_core=my_core,
                            job_instance_id=jid,
                            subjob_id=sjid,
                            record=not self.training_mode,
                        )
                        t_start = max(t_start, xfer_fin)
                    else:
                        t_start = max(t_start, pred_finish + self.teledata_cost * n_q)
                else:
                    t_start = max(t_start, pred_finish)

            finish_times[sjid] = t_start + sj.estimated_exec_time

        max_finish = max(finish_times.values())

        # ── Whole-block hold: every used core is busy until the last subjob ──
        for c in used_cores:
            qcore_busy_temp[c] = max_finish
            self.qcore_busy_until[c] = max(self.qcore_busy_until[c], max_finish)

        # ── Apply schedule to SubJob objects + update stats/history ──────
        stats = self._job_stats.get(jid)

        for sjid in assignments:
            sj = sjid_to_sj[sjid]
            my_core = assignments[sjid]
            t_start = finish_times[sjid] - sj.estimated_exec_time
            t_end = finish_times[sjid]

            sj.start_time = t_start
            sj.finish_time = t_end
            sj.qcore_id = my_core
            sj.wca_assigned = True

            # ── Per-job stats (start/finish tracking) ──
            if stats is not None:
                if stats["start_time"] is None or t_start < stats["start_time"]:
                    stats["start_time"] = t_start
                if stats["finish_time"] is None or t_end > stats["finish_time"]:
                    stats["finish_time"] = t_end
                # Queue wait for this cluster: time from arrival to its start
                stats["queue_wait_time"] += max(0.0, t_start - stats["arrival_time"])

            # ── Inter-core communication stats ────────────────────────────
            for pred_sjid in sj.wca_pred_sjids:
                pred_core = assignments.get(pred_sjid)
                if pred_core is not None and pred_core != my_core:
                    n_q = sjid_to_sj[pred_sjid].wca_sqo_sjid.get(sjid, 1)
                    if self.mesh is not None:
                        hops = self.mesh.hop_count(pred_core, my_core)
                        td = hops * math.ceil(n_q / x) * self.teledata_cost
                    else:
                        td = self.teledata_cost * n_q
                    if stats is not None:
                        stats["intercore_comm_time"] = max(
                            stats["intercore_comm_time"], td
                        )
                        stats["cross_core_count"] += 1
                        stats["cross_core_qubits"] += n_q

            # ── Schedule history ──────────────────────────────────────────
            if not self.training_mode:
                history_key = (jid, sjid)
                if history_key not in self._schedule_history_keys:
                    self._schedule_history_keys.add(history_key)
                    self.schedule_history.append(
                        {
                            "job_instance_id": jid,
                            "job_id": sj.job_id,
                            "subjob_id": sjid,
                            "qcore_id": my_core,
                            "start_time": t_start,
                            "finish_time": t_end,
                            "num_qubits_used": sj.num_qubits_used,
                            "qubits_used": list(sj.qubits_used),
                            "qubit_lifetimes": dict(sj.qubit_lifetimes),
                            "absolute_deadline": sj.absolute_deadline,
                            "is_last": sj.is_last,
                            "has_children": bool(sj.wca_succ_sjids),
                            "retained_until": None,
                            "num_retained_qubits": 0,
                            "retention_phases": [],
                        }
                    )
                    self._schedule_history_index[history_key] = (
                        len(self.schedule_history) - 1
                    )

        self._wca_pending[jid] = dict(assignments)
        return True

    # ------------------------------------------------------------------
    #  Architectural ideal latency
    # ------------------------------------------------------------------

    def _compute_arch_ideal_latency(self, subjob_specs):
        """Best achievable latency on our mesh with all cores free and dedicated.

        Like ideal_latency (pure critical-path) but adds the teledata costs
        that arise whenever two dependent subjobs land on different cores.
        Subjobs are greedily assigned in topological order to whichever core
        minimises their individual start time.

        Assumptions:
          - No queue waiting (all cores idle at time 0).
          - No link contention (only this job uses the interconnect).
          - Teledata is store-and-forward: cost = hops × ceil(qubits/bw) × teledata_cost.
        """
        if not subjob_specs:
            return 0.0

        specs_by_id = {s["subjob_id"]: s for s in subjob_specs}
        parents = {s["subjob_id"]: list(s["predecessors"]) for s in subjob_specs}
        children = {s["subjob_id"]: list(s["successors"]) for s in subjob_specs}

        # Kahn topological sort
        in_degree = {sid: len(preds) for sid, preds in parents.items()}
        queue = [sid for sid, d in in_degree.items() if d == 0]
        topo = []
        while queue:
            nd = queue.pop(0)
            topo.append(nd)
            for ch in children[nd]:
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    queue.append(ch)
        if len(topo) < len(subjob_specs):
            seen = set(topo)
            for s in subjob_specs:
                if s["subjob_id"] not in seen:
                    topo.append(s["subjob_id"])

        x = self.mesh.comm_qubits_per_link if self.mesh is not None else 1
        core_free = [0.0] * self.num_qcores
        assigned_core = {}  # sid -> core_id
        finish_times = {}  # sid -> finish_time

        for sid in topo:
            spec = specs_by_id[sid]
            exec_t = spec["estimated_exec_time"]

            best_core = 0
            best_start = float("inf")
            for c in range(self.num_qcores):
                t = core_free[c]
                for pred_sid in parents[sid]:
                    n_q = specs_by_id[pred_sid]["shared_qubits_out"].get(sid, 1)
                    pred_core = assigned_core[pred_sid]
                    if pred_core != c:
                        if self.mesh is not None:
                            hops = self.mesh.hop_count(pred_core, c)
                            td = hops * math.ceil(n_q / x) * self.teledata_cost
                        else:
                            td = self.teledata_cost * n_q
                    else:
                        td = 0
                    t = max(t, finish_times[pred_sid] + td)
                if t < best_start:
                    best_start = t
                    best_core = c

            assigned_core[sid] = best_core
            finish_times[sid] = best_start + exec_t
            core_free[best_core] = finish_times[sid]

        return max(finish_times.values()) if finish_times else 0.0

    # ------------------------------------------------------------------
    #  Heuristic Q-core assignment (for baseline schedulers)
    # ------------------------------------------------------------------

    def _heuristic_qcore_assignment(self, sj, core_reservations, earliest_start):
        """Pick the core offering the earliest capacity-feasible start."""
        candidate = self._tagged_qubits(sj)
        best_q = None
        best_time = float("inf")
        for q in range(self.num_qcores):
            start = self._earliest_capacity_start(
                earliest_start=earliest_start,
                duration=sj.estimated_exec_time,
                candidate_qubits=candidate,
                candidate_profile=self._relative_execution_profile(sj),
                reservations=core_reservations[q],
                capacity=self.effective_capacities[q],
            )
            if start is not None and start < best_time:
                best_q = q
                best_time = start
        return best_q, (best_time if best_q is not None else None)

    # ------------------------------------------------------------------
    #  Capacity and retention helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tagged_qubits(sj):
        """Return logical qubits namespaced by job instance."""
        return {(sj.job_instance_id, q) for q in sj.qubits_used}

    @classmethod
    def _relative_execution_profile(cls, sj):
        """Return relative execution reservations for one SubJob.

        The profile is conservative: missing lifetime data means the qubit is
        live for the whole SubJob. Qubits with the same interval are grouped
        to keep the capacity sweep compact.
        """
        duration = max(float(sj.estimated_exec_time), 0.0)
        if duration == 0.0:
            return []

        grouped = {}
        lifetimes = getattr(sj, "qubit_lifetimes", {}) or {}
        for q in sj.qubits_used:
            raw = lifetimes.get(q, lifetimes.get(str(q), (0.0, duration)))
            rel_start, rel_end = raw
            rel_start = max(0.0, min(float(rel_start), duration))
            rel_end = max(0.0, min(float(rel_end), duration))
            if rel_end <= rel_start:
                rel_end = min(duration, rel_start + 1e-9)
            if rel_end <= rel_start:
                continue
            grouped.setdefault((rel_start, rel_end), set()).add((sj.job_instance_id, q))

        return [
            {"start": start, "end": end, "qubits": qubits}
            for (start, end), qubits in grouped.items()
        ]

    @classmethod
    def _execution_reservations(cls, sj, absolute_start):
        key = cls._retention_key(sj)
        reservations = []
        for segment in cls._relative_execution_profile(sj):
            reservations.append(
                {
                    "start": absolute_start + segment["start"],
                    "end": absolute_start + segment["end"],
                    "qubits": set(segment["qubits"]),
                    "kind": "execution",
                    "key": key,
                }
            )
        return reservations

    @staticmethod
    def _earliest_capacity_start(
        earliest_start,
        duration,
        candidate_qubits,
        reservations,
        capacity,
        latest_start=None,
        candidate_profile=None,
    ):
        """Find the earliest interval where the candidate fits on one core.

        ``reservations`` contains dictionaries with ``start``, ``end`` and
        ``qubits``. ``candidate_profile`` may contain relative intervals for
        progressively allocated/released qubits. Capacity is checked at every
        occupancy change inside the candidate interval. Overlapping tagged
        qubits are counted once, which models a successor inheriting retained
        physical slots.
        """
        candidate_qubits = set(candidate_qubits)
        if latest_start is not None and earliest_start > latest_start:
            return None

        duration = max(0.0, duration)
        if duration == 0.0:
            return earliest_start
        if candidate_profile is None:
            candidate_profile = [
                {
                    "start": 0.0,
                    "end": duration,
                    "qubits": candidate_qubits,
                }
            ]
        candidate_profile = [
            {
                "start": max(0.0, min(float(segment["start"]), duration)),
                "end": max(0.0, min(float(segment["end"]), duration)),
                "qubits": set(segment["qubits"]),
            }
            for segment in candidate_profile
            if segment.get("qubits")
        ]
        candidate_profile = [
            segment
            for segment in candidate_profile
            if segment["end"] > segment["start"]
        ]
        if not candidate_profile:
            return earliest_start

        candidate_starts = {earliest_start}
        for reservation in reservations:
            r_end = reservation["end"]
            if math.isinf(r_end):
                continue
            for segment in candidate_profile:
                candidate_start = r_end - segment["start"]
                if candidate_start < earliest_start:
                    continue
                if latest_start is not None and candidate_start > latest_start:
                    continue
                candidate_starts.add(candidate_start)

        for start in sorted(candidate_starts):
            end = start + duration
            counts = {}
            events = {}

            for reservation in reservations:
                r_start = reservation["start"]
                r_end = reservation["end"]
                if r_end <= r_start or r_start >= end or r_end <= start:
                    continue

                qubits = reservation["qubits"]
                if r_start <= start:
                    for qubit in qubits:
                        counts[qubit] = counts.get(qubit, 0) + 1
                else:
                    events.setdefault(r_start, []).append((1, qubits))

                if r_end < end:
                    events.setdefault(r_end, []).append((-1, qubits))

            for segment in candidate_profile:
                c_start = start + segment["start"]
                c_end = start + segment["end"]
                qubits = segment["qubits"]
                if c_end <= c_start:
                    continue
                if c_start <= start:
                    for qubit in qubits:
                        counts[qubit] = counts.get(qubit, 0) + 1
                else:
                    events.setdefault(c_start, []).append((1, qubits))
                if c_end < end:
                    events.setdefault(c_end, []).append((-1, qubits))

            def _fits():
                return len(counts) <= capacity

            if not _fits():
                continue

            fits = True
            for event_time in sorted(events):
                updates = events[event_time]
                # Reservations ending and starting at the same instant do not
                # overlap; apply releases first.
                for delta, qubits in updates:
                    if delta >= 0:
                        continue
                    for qubit in qubits:
                        remaining = counts[qubit] - 1
                        if remaining:
                            counts[qubit] = remaining
                        else:
                            del counts[qubit]
                for delta, qubits in updates:
                    if delta <= 0:
                        continue
                    for qubit in qubits:
                        counts[qubit] = counts.get(qubit, 0) + 1
                if event_time < end and not _fits():
                    fits = False
                    break

            if fits:
                return start
        return None

    @staticmethod
    def _retention_key(sj):
        """Stable key for retention tracking (survives rq index changes)."""
        return (sj.job_instance_id, sj.subjob_id)

    @staticmethod
    def _transferred_qubits_for_child(sj, child_idx):
        """Return the tagged qubits retained for one outgoing DAG edge."""
        exact = sj.transferred_qubits_out.get(child_idx)
        if exact is not None:
            return {(sj.job_instance_id, q) for q in exact}

        # Compatibility with old serialized/generated specs that only carry
        # edge weights. Assign deterministic, disjoint slices to successors.
        offset = 0
        for candidate in sorted(sj.shared_qubits_out):
            count = max(0, int(sj.shared_qubits_out[candidate]))
            if candidate == child_idx:
                return {
                    (sj.job_instance_id, q)
                    for q in sj.qubits_used[offset : offset + count]
                }
            offset += count
        return set()

    @classmethod
    def _retained_qubits_for_successors(cls, sj):
        """Return only qubits that flow through outgoing dependency edges."""
        retained = set()
        for child_idx in sj.shared_qubits_out:
            retained |= cls._transferred_qubits_for_child(sj, child_idx)
        return retained

    # ------------------------------------------------------------------
    #  Retention phase helpers (progressive release visualization)
    # ------------------------------------------------------------------

    def _find_history_rec(self, sj):
        """Find the schedule_history record for *sj* (by identity)."""
        key = (sj.job_instance_id, sj.subjob_id)
        idx = self._schedule_history_index.get(key)
        if idx is not None:
            return self.schedule_history[idx]
        return None

    def _find_history_rec_by_key(self, key):
        """Find the schedule_history record by retention key ``(job_inst, sj_id)``."""
        idx = self._schedule_history_index.get(key)
        if idx is not None:
            return self.schedule_history[idx]
        return None

    def _open_retention_phase(self, sj, phase_start, qubits):
        """Open a new retention phase for *sj* starting at *phase_start*."""
        rec = self._find_history_rec(sj)
        if rec and rec["has_children"]:
            rec["retention_phases"].append(
                {
                    "start": phase_start,
                    "end": None,
                    "qubits": qubits,
                }
            )

    def _close_retention_phase(self, sj, phase_end, remaining_qubits):
        """Close the current open phase and optionally open a new one.

        *remaining_qubits* is the number of qubits still retained after
        this release.  If > 0 a new phase is opened; if 0 the retention
        is fully released.
        """
        rec = self._find_history_rec(sj)
        if not rec:
            return
        self._close_phase_in_rec(rec, phase_end, remaining_qubits)

    def _close_retention_phase_by_key(self, key, phase_end, remaining_qubits):
        """Same as ``_close_retention_phase`` but addressed by retention key."""
        rec = self._find_history_rec_by_key(key)
        if not rec:
            return
        self._close_phase_in_rec(rec, phase_end, remaining_qubits)

    @staticmethod
    def _close_phase_in_rec(rec, phase_end, remaining_qubits):
        """Close the last open phase in *rec*, open a new one if needed."""
        phases = rec.get("retention_phases", [])
        # Close the most recent open phase
        for phase in reversed(phases):
            if phase["end"] is None:
                phase["end"] = phase_end
                break
        # Open a continuation phase if there are still retained qubits
        if remaining_qubits > 0:
            phases.append({"start": phase_end, "end": None, "qubits": remaining_qubits})
        else:
            rec["retained_until"] = phase_end

    def retention_summary(self):
        """Return a list of dicts describing current retention state per Q-core.

        Useful for debugging / logging.
        """
        summary = []
        for q in range(self.num_qcores):
            total_retained = set()
            entries = []
            for key, qset in self.qcore_retained[q].items():
                job_inst, sj_id = key
                total_retained |= qset
                entries.append(
                    {
                        "job_instance_id": job_inst,
                        "subjob_id": sj_id,
                        "retained_qubits": len(qset),
                        "qubit_indices": sorted(qset),
                    }
                )
            summary.append(
                {
                    "qcore": q,
                    "total_retained_qubits": len(total_retained),
                    "effective_capacity": self.qcore_capacity - len(total_retained),
                    "entries": entries,
                }
            )
        return summary

    # ------------------------------------------------------------------
    #  State encoding
    # ------------------------------------------------------------------

    def encode_state(self):
        """Encode the ready queue into a state tensor for the actor network.

        Feature vector per SubJob (quantum encoding):
            0: topological_rank (normalized)
            1: arrival_time_feature (how long ago this job arrived)
            2: relative_deadline (standardized)
            3: waiting_time (standardized)
            4: estimated_exec_time (standardized)
            5: communication_pressure (standardized)
            6: is_last (0 or 1)
            7..7+max_logical_qubits-1: one-hot qubit encoding
            7+max_logical_qubits..7+max_logical_qubits+num_qcores-1:
                per-Q-core remaining time (standardized)

        Total features = 7 + max_logical_qubits + num_qcores
        """
        if getattr(self, "skip_state_encoding", False):
            return np.empty((0, 0), dtype=np.float32)
        if self.state_encoding_version in (2, 3, 4, 5, 6):
            return self._encode_state_v2(
                include_identity=self.state_encoding_version in (3, 4, 5, 6),
                contextual_identity=self.state_encoding_version in (4, 5, 6),
            )

        n_features = 7 + self.max_logical_qubits + self.num_qcores

        prefix = []
        if self.prepend_sa_remaining_time:
            # Prepend a row with Q-core remaining times (like classical OMUSA)
            row = [0.0] * n_features
            offset = 7 + self.max_logical_qubits
            for q in range(self.num_qcores):
                row[offset + q] = (
                    self.qcore_busy_until[q] - self.current_time
                ) / self.exec_time_std
            prefix = [tuple(row)]
        elif len(self.rq) == 0:
            return np.zeros((1, n_features), dtype=np.float32)

        rows = []
        for sj in sorted(
            self.rq, key=lambda d: (getattr(d, self.sort_attr), d.subjob_id)
        ):
            # Scalar features
            feats = [
                # 0: topological rank
                (sj.topological_rank - self.rank_mean) / self.rank_std,
                # 1: arrival time feature (bounded to recent window)
                min((self.current_time - sj.arrival_time), 3 * self.scheduling_period)
                / (3 * self.scheduling_period + 1e-8),
                # 2: relative deadline (standardized)
                (sj.relative_deadline - self.deadline_mean) / self.deadline_std,
                # 3: waiting time (standardized)
                (self.current_time - sj.arrival_time - self.deadline_mean)
                / self.deadline_std,
                # 4: estimated execution time (standardized)
                (sj.estimated_exec_time - self.exec_time_mean) / self.exec_time_std,
                # 5: communication pressure (standardized)
                (sj.comm_edges_out - self.comm_pressure_mean) / self.comm_pressure_std,
                # 6: is_last flag
                1.0 if sj.is_last else 0.0,
            ]
            # 7..7+max_logical_qubits-1: one-hot qubit encoding
            qubit_onehot = [0.0] * self.max_logical_qubits
            for q_idx in sj.qubits_used:
                feature_idx = self._qubit_feature_index(sj.job_instance_id, q_idx)
                if feature_idx is not None:
                    qubit_onehot[feature_idx] = 1.0
            feats.extend(qubit_onehot)
            # Q-core remaining times (standardized)
            feats.extend(
                [
                    (self.qcore_busy_until[q] - self.current_time) / self.exec_time_std
                    for q in range(self.num_qcores)
                ]
            )
            rows.append(feats)

        if prefix:
            rows = [list(prefix[0])] + rows

        return np.array(rows, dtype=np.float32)

    @staticmethod
    def _job_identity_features(job_instance_id, salt=0):
        """Return a bounded code shared by the subjobs of one job."""
        value = (int(job_instance_id) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF
        value ^= value >> 30
        value *= 0xBF58476D1CE4E5B9
        value &= 0xFFFFFFFFFFFFFFFF
        value ^= value >> 27
        value *= 0x94D049BB133111EB
        value &= 0xFFFFFFFFFFFFFFFF
        value ^= value >> 31
        return [1.0 if (value >> bit) & 1 else -1.0 for bit in range(32)]

    def _qubit_feature_index(self, job_instance_id, qubit_index):
        """Map a logical qubit to a stable feature slot for this episode.

        When enabled, the affine permutation preserves qubit-set overlap
        within a circuit while spreading small training circuits across the
        complete fixed actor input. This avoids untrained high-index inputs in
        capacity-scaled evaluation traces.
        """
        size = int(self.max_logical_qubits)
        qubit_index = int(qubit_index)
        if size <= 0:
            return None
        if not getattr(self, "randomize_qubit_feature_positions", False):
            return qubit_index if 0 <= qubit_index < size else None

        salt = int(getattr(self, "_state_identity_salt", 0))
        value = (int(job_instance_id) * 0x9E3779B97F4A7C15 + salt) & 0xFFFFFFFFFFFFFFFF
        offset = value % size
        multiplier = ((value >> 32) | 1) % size
        if multiplier == 0:
            multiplier = 1
        while math.gcd(multiplier, size) != 1:
            multiplier = (multiplier + 2) % size
            if multiplier == 0:
                multiplier = 1
        return int((multiplier * qubit_index + offset) % size)

    def _encode_state_v2(self, include_identity=False, contextual_identity=False):
        """Encode bounded scheduling, locality and capacity information."""
        identity_features = 36 if include_identity else 0
        n_features = (
            10 + identity_features + self.max_logical_qubits + 4 * self.num_qcores
        )
        if len(self.rq) == 0:
            return np.zeros((1, n_features), dtype=np.float32)

        occupancy = []
        for qcore_id in range(self.num_qcores):
            occupied = set()
            for running_sj in self.rq:
                if (
                    running_sj.qcore_id == qcore_id
                    and running_sj.start_time is not None
                    and running_sj.finish_time is not None
                    and running_sj.start_time
                    <= self.current_time
                    < running_sj.finish_time
                ):
                    occupied |= self._tagged_qubits(running_sj)
            for retained in self.qcore_retained[qcore_id].values():
                occupied |= set(retained)
            occupancy.append(len(occupied))

        same_job_qubits_by_core = {}
        if contextual_identity:
            for sibling in self.rq:
                if sibling.qcore_id is None:
                    continue
                per_core = same_job_qubits_by_core.setdefault(
                    sibling.job_instance_id,
                    [set() for _ in range(self.num_qcores)],
                )
                per_core[sibling.qcore_id] |= self._tagged_qubits(sibling)

        period = max(float(self.scheduling_period), 1.0)
        max_capacity = max(max(self.effective_capacities), 1)
        rq_index = {id(sj): idx for idx, sj in enumerate(self.rq)}
        rows = []

        for sj in sorted(
            self.rq, key=lambda d: (getattr(d, self.sort_attr), d.subjob_id)
        ):
            relative_deadline = max(float(sj.relative_deadline), 1.0)
            age = max(0.0, self.current_time - sj.arrival_time)
            slack = sj.absolute_deadline - self.current_time
            if contextual_identity:
                communication_pressure = sum(
                    max(0, int(value)) for value in sj.shared_qubits_out.values()
                ) / max(sj.num_qubits_used, 1)
            else:
                communication_pressure = sj.comm_edges_out / max(
                    self.max_subjobs_per_job, 1
                )
            feats = [
                float(
                    np.clip(
                        (sj.topological_rank - self.rank_mean) / (3.0 * self.rank_std),
                        -1.0,
                        1.0,
                    )
                ),
                float(np.clip(age / relative_deadline, 0.0, 2.0) - 1.0),
                float(np.clip(sj.relative_deadline / (10.0 * period), 0.0, 1.0)),
                float(np.clip(slack / relative_deadline, -1.0, 1.0)),
                float(np.clip(sj.estimated_exec_time / relative_deadline, 0.0, 1.0)),
                float(np.clip(communication_pressure, 0.0, 1.0)),
                1.0 if sj.is_last else 0.0,
                float(np.clip(sj.num_qubits_used / max_capacity, 0.0, 1.0)),
                float(
                    np.clip(
                        len(sj.dependencies) / max(self.max_subjobs_per_job, 1),
                        0.0,
                        1.0,
                    )
                ),
                float(
                    np.clip(
                        len(sj.children) / max(self.max_subjobs_per_job, 1), 0.0, 1.0
                    )
                ),
            ]
            if include_identity:
                job = self._active_jobs.get(sj.job_instance_id)
                stats = self._job_stats.get(sj.job_instance_id, {})
                num_clusters = max(int(stats.get("num_clusters", 1)), 1)
                completed_clusters = self._job_clusters_done.get(sj.job_instance_id, 0)
                feats.extend(
                    [
                        float(
                            np.clip(
                                sj.subjob_id / max(self.max_subjobs_per_job - 1, 1),
                                0.0,
                                1.0,
                            )
                        ),
                        float(
                            np.clip(
                                getattr(job, "num_logical_qubits", 0)
                                / max(
                                    (
                                        sum(self.effective_capacities)
                                        if getattr(
                                            self,
                                            "normalize_job_width_by_capacity",
                                            False,
                                        )
                                        else self.max_logical_qubits
                                    ),
                                    1,
                                ),
                                0.0,
                                1.0,
                            )
                        ),
                        float(
                            np.clip(
                                num_clusters / max(self.max_subjobs_per_job, 1),
                                0.0,
                                1.0,
                            )
                        ),
                        float(np.clip(completed_clusters / num_clusters, 0.0, 1.0)),
                    ]
                )
                identity_salt = (
                    getattr(self, "_state_identity_salt", 0)
                    if contextual_identity
                    else 0
                )
                feats.extend(
                    self._job_identity_features(sj.job_instance_id, identity_salt)
                )

            qubit_onehot = [0.0] * self.max_logical_qubits
            for q_idx in sj.qubits_used:
                feature_idx = self._qubit_feature_index(sj.job_instance_id, q_idx)
                if feature_idx is not None:
                    qubit_onehot[feature_idx] = 1.0
            feats.extend(qubit_onehot)

            feats.extend(
                [
                    float(
                        np.clip(
                            (self.qcore_busy_until[q] - self.current_time)
                            / relative_deadline,
                            0.0,
                            1.0,
                        )
                    )
                    for q in range(self.num_qcores)
                ]
            )
            feats.extend(
                [
                    float(
                        np.clip(
                            1.0 - occupancy[q] / max(self.effective_capacities[q], 1),
                            0.0,
                            1.0,
                        )
                    )
                    for q in range(self.num_qcores)
                ]
            )

            affinity = [0.0] * self.num_qcores
            child_idx = rq_index[id(sj)]
            for dep_idx in sj.dependencies:
                if dep_idx >= len(self.rq):
                    continue
                parent = self.rq[dep_idx]
                if parent.qcore_id is not None:
                    affinity[parent.qcore_id] += parent.shared_qubits_out.get(
                        child_idx, 0
                    )
            child_key = self._retention_key(sj)
            for _, parent_qcore, transferred in self._orphan_retentions.get(
                child_key, []
            ):
                affinity[parent_qcore] += len(transferred)
            affinity_scale = max(sj.num_qubits_used, 1)
            feats.extend(
                [float(np.clip(value / affinity_scale, 0.0, 1.0)) for value in affinity]
            )

            if contextual_identity:
                same_job_qubits = same_job_qubits_by_core.get(
                    sj.job_instance_id,
                    [set() for _ in range(self.num_qcores)],
                )
                same_job_placement = [0.0] * self.num_qcores
                if self.state_encoding_version >= 6:
                    # The locality guide roots each job at this core.  Earlier
                    # contextual encodings hid that target until one of the
                    # job's SubJobs had already run, making the guide
                    # impossible to imitate for a newly arrived job.  Reuse
                    # the existing placement slots so the tensor shape stays
                    # unchanged while v6 records the semantic change in
                    # checkpoints.
                    home_core = sj.job_instance_id % self.num_qcores
                    same_job_placement[home_core] = 1.0
                for q in range(self.num_qcores):
                    observed_placement = float(
                        np.clip(
                            len(same_job_qubits[q])
                            / max(self.effective_capacities[q], 1),
                            0.0,
                            1.0,
                        )
                    )
                    same_job_placement[q] = max(
                        same_job_placement[q], observed_placement
                    )
                feats.extend(same_job_placement)
            else:
                home_core = sj.job_instance_id % self.num_qcores
                feats.extend(
                    [1.0 if q == home_core else 0.0 for q in range(self.num_qcores)]
                )
            rows.append(feats)

        if self.prepend_sa_remaining_time:
            rows.insert(0, [0.0] * n_features)
        return np.asarray(rows, dtype=np.float32)

    # ------------------------------------------------------------------
    #  Sort ready queue
    # ------------------------------------------------------------------

    def sort_ready_queue(self):
        """Sort ready queue by deadline (preserving dependency index integrity)."""
        sorted_indices = sorted(
            range(len(self.rq)),
            key=lambda i: (getattr(self.rq[i], self.sort_attr), self.rq[i].subjob_id),
        )
        self.rq.sort(key=lambda d: (getattr(d, self.sort_attr), d.subjob_id))

        # Build O(1) lookup: old_index -> new_index
        old_to_new = {
            old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)
        }

        for i in range(len(self.rq)):
            self.rq[i].dependencies = [old_to_new[d] for d in self.rq[i].dependencies]
            self.rq[i].children = [old_to_new[d] for d in self.rq[i].children]
            self.rq[i].shared_qubits_out = {
                old_to_new[k]: v for k, v in self.rq[i].shared_qubits_out.items()
            }
            self.rq[i].transferred_qubits_out = {
                old_to_new[k]: v for k, v in self.rq[i].transferred_qubits_out.items()
            }

        self.imminents = set(old_to_new[d] for d in self.imminents)
