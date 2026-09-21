"""Adapter for the real Q-gen circuit generators shipped with the project.

The upstream generators use global NumPy/Python RNGs and include algorithms
with very different asymptotic costs.  This module provides a deterministic
entry point and prevents an online workload generator from accidentally
requesting an exponentially large Grover, QPE, counting, or quantum-walk
circuit.

Only circuit construction is used.  Q-gen's Aer simulation helpers and the
large state-vector result dataset are deliberately outside the scheduling
pipeline: OMUSA needs the circuit DAG, not a state-vector simulation.
"""

from __future__ import annotations

import hashlib
import importlib
import random
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, Tuple

import numpy as np

from omusa.realistic_circuit_generator import CircuitInfo

QGEN_FAMILIES = (
    "qgen_deutsch_jozsa",
    "qgen_bernstein_vazirani",
    "qgen_simon",
    "qgen_grover",
    "qgen_quantum_counting",
    "qgen_quantum_walk",
    "qgen_qft",
    "qgen_qpe",
    "qgen_shor",
    "qgen_qkd",
    "qgen_superdense",
    "qgen_teleportation",
    "qgen_qaoa",
    "qgen_vqe",
    "qgen_vqc",
)

# Families that can follow the complete width sweep used by the paper.  The
# remaining families are still sampled, but only where their construction is
# computationally safe and their resulting width is representative.
_FULL_WIDTH_FAMILIES = (
    "qgen_deutsch_jozsa",
    "qgen_bernstein_vazirani",
    "qgen_simon",
    "qgen_qkd",
    "qgen_superdense",
    "qgen_teleportation",
    "qgen_qaoa",
    "qgen_vqe",
)

_QUADRATIC_FAMILIES = (
    "qgen_qft",
    "qgen_vqc",
)

_SCALABLE_FAMILIES = _FULL_WIDTH_FAMILIES + _QUADRATIC_FAMILIES

_DEFAULT_BOUNDED_FAMILIES = (
    "qgen_grover",
    "qgen_qpe",
    "qgen_shor",
)

_ALIASES = {
    "deutsch_jozsa": "qgen_deutsch_jozsa",
    "bernstein_vazirani": "qgen_bernstein_vazirani",
    "simon": "qgen_simon",
    "grover": "qgen_grover",
    "quantum_counting": "qgen_quantum_counting",
    "quantum_walk": "qgen_quantum_walk",
    "qft": "qgen_qft",
    "qpe": "qgen_qpe",
    "shor": "qgen_shor",
    "quantum_key_distribution": "qgen_qkd",
    "qkd": "qgen_qkd",
    "superdense_coding": "qgen_superdense",
    "quantum_teleportation": "qgen_teleportation",
    "qaoa": "qgen_qaoa",
    "qaoa_maxcut": "qgen_qaoa",
    "vqe": "qgen_vqe",
    "vqe_hwe": "qgen_vqe",
    "vqc": "qgen_vqc",
    "vqc_style": "qgen_vqc",
}


def default_qgen_root() -> Path:
    """Return the repository-local Q-gen source directory."""
    return Path(__file__).resolve().parents[2] / "qgen"


def _validate_root(root: Path) -> Path:
    root = Path(root).expanduser().resolve()
    required = root / "Q_gen_variational" / "qaoa.py"
    if not required.is_file():
        raise FileNotFoundError(
            f"Q-gen sources were not found below {root}; missing {required}"
        )
    root_text = str(root)
    if root_text not in sys.path:
        # Q-gen uses absolute imports such as ``Q_gen_qft.qft`` internally.
        sys.path.insert(0, root_text)
    return root


def qgen_source_fingerprint(root: str | Path | None = None) -> str:
    """Hash Q-gen Python sources so stale template caches are rejected."""
    root = _validate_root(Path(root) if root else default_qgen_root())
    digest = hashlib.sha256()
    for path in sorted(root.glob("Q_gen_*/*.py")):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


@contextmanager
def _deterministic_global_rng(seed: int):
    """Temporarily seed RNGs used directly by the upstream Q-gen modules."""
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    np.random.seed(int(seed) & 0xFFFFFFFF)
    random.seed(int(seed))
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def _load_callable(module_name: str, function_name: str) -> Callable:
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def _eligible_families(target_width: int) -> Tuple[str, ...]:
    families = list(_FULL_WIDTH_FAMILIES)
    # QFT and VQC have quadratic gate/dependency growth.  At very small
    # cluster fractions a 48-96 qubit instance can create hundreds or more
    # online scheduling entities, obscuring scheduler performance.  They stay
    # in the representative small/medium mix instead.
    if target_width <= 24:
        families.extend(_QUADRATIC_FAMILIES)
    # These caps bound both classical memory and circuit-construction time.
    if 2 <= target_width <= 10:
        families.append("qgen_grover")
    if 10 <= target_width <= 20:
        families.append("qgen_shor")
    if 3 <= target_width <= 11:
        families.append("qgen_qpe")
    return tuple(families)


def resolve_qgen_family(
    family: str | None,
    target_width: int,
    seed: int,
) -> str:
    """Resolve aliases or deterministically sample a scalability-safe family."""
    if family is not None:
        resolved = _ALIASES.get(str(family).lower(), str(family).lower())
        if resolved not in QGEN_FAMILIES:
            raise ValueError(
                f"Unknown Q-gen family {family!r}; expected one of "
                f"{', '.join(QGEN_FAMILIES)}"
            )
        return resolved
    eligible = _eligible_families(int(target_width))
    return random.Random(int(seed)).choice(eligible)


def _nearest_shor_input(target_width: int) -> int:
    # Q-gen Shor uses 4*ceil(log2(N))+2 qubits.  Keeping N <= 7 makes the
    # generated modular-arithmetic circuit useful but inexpensive enough for
    # an offline scheduling-circuit catalogue.
    candidates = (3, 5, 7)
    return min(
        candidates,
        key=lambda value: abs((4 * int(np.ceil(np.log2(value))) + 2) - target_width),
    )


def _generate_raw(family: str, target_width: int, seed: int):
    n = max(2, int(target_width))
    if family == "qgen_deutsch_jozsa":
        fn = _load_callable("Q_gen_query.deutsch_jozsa", "deutsch_jozsa")
        return fn(max(1, n - 1), ["balanced", "silent"])
    if family == "qgen_bernstein_vazirani":
        fn = _load_callable("Q_gen_query.bernstein_vazirani", "bernstein_vazirani")
        return fn(max(1, n - 1), ["random", "silent"])
    if family == "qgen_simon":
        fn = _load_callable("Q_gen_query.simon", "simon")
        return fn(max(2, n // 2), ["random", "silent"])
    if family == "qgen_grover":
        fn = _load_callable("Q_gen_search.grover", "grover")
        return fn(min(max(2, n), 10), ["optimal", "silent"])
    if family == "qgen_quantum_counting":
        fn = _load_callable("Q_gen_search.quantum_counting", "quantum_counting")
        return fn(min(max(2, n // 2), 4), [False])
    if family == "qgen_quantum_walk":
        fn = _load_callable("Q_gen_search.quantum_walk", "quantum_walk")
        coin_qubits = 2 if n < 16 else 3
        return fn(coin_qubits, ["silent"])
    if family == "qgen_qft":
        fn = _load_callable("Q_gen_qft.qft", "qft")
        return fn(n, [-1, False, False])
    if family == "qgen_qpe":
        fn = _load_callable("Q_gen_qft.qpe", "qpe")
        return fn(min(max(2, n - 1), 10), [0.25])
    if family == "qgen_shor":
        fn = _load_callable("Q_gen_qft.shor", "shor")
        return fn(_nearest_shor_input(n), [False])
    if family == "qgen_qkd":
        fn = _load_callable(
            "Q_gen_communication.quantum_key_distribution",
            "quantum_key_distribution",
        )
        return fn(n, ["none"])
    if family == "qgen_superdense":
        fn = _load_callable(
            "Q_gen_communication.superdense_coding", "superdense_coding"
        )
        return fn(n, ["half"])
    if family == "qgen_teleportation":
        module = importlib.import_module("Q_gen_communication.quantum_teleportation")
        # The upstream function does not expose a seed.  Patch only its bound
        # helper during this call, preserving the module afterwards.
        original = module.random_statevector
        module.random_statevector = lambda dims: original(dims, seed=seed)
        try:
            return module.quantum_teleportation(max(1, n // 3), ["random"])
        finally:
            module.random_statevector = original
    if family == "qgen_qaoa":
        fn = _load_callable("Q_gen_variational.qaoa", "qaoa")
        return fn(n, ["cycle", "random"])
    if family == "qgen_vqe":
        fn = _load_callable("Q_gen_variational.vqe", "vqe")
        return fn(n, [1, ["ry", "rz"], "linear", "random"])
    if family == "qgen_vqc":
        fn = _load_callable("Q_gen_variational.vqc", "vqc")
        return fn(n, [1, 1, "random"])
    raise AssertionError(f"Unhandled Q-gen family: {family}")


def generate_qgen_circuit(
    num_qubits: int,
    family: str | None = None,
    seed: int | None = None,
    qgen_root: str | Path | None = None,
):
    """Generate one circuit using the repository's real Q-gen source files."""
    root = _validate_root(Path(qgen_root) if qgen_root else default_qgen_root())
    del root  # validation and sys.path setup are the required side effects
    seed = int(seed or 0)
    target_width = max(2, int(num_qubits))
    resolved = resolve_qgen_family(family, target_width, seed)
    with _deterministic_global_rng(seed):
        circuit = _generate_raw(resolved, target_width, seed)
    if circuit is None:
        raise RuntimeError(f"Q-gen family {resolved} returned no circuit")
    return circuit, CircuitInfo(
        family=resolved,
        num_qubits=int(circuit.num_qubits),
        depth_hint=max(1, int(circuit.depth() or 1)),
        parameters={
            "generator": "qgen",
            "requested_num_qubits": target_width,
            "actual_num_qubits": int(circuit.num_qubits),
            "seed": seed,
        },
        description=f"Circuit generated by Q-gen family {resolved}",
    )


def qgen_family_groups() -> Dict[str, Iterable[str]]:
    """Expose family groups for manifests and paper reports."""
    return {
        "all": QGEN_FAMILIES,
        "scalable": _SCALABLE_FAMILIES,
        "full_width": _FULL_WIDTH_FAMILIES,
        "quadratic_width_limited": _QUADRATIC_FAMILIES,
        "bounded": tuple(f for f in QGEN_FAMILIES if f not in _SCALABLE_FAMILIES),
        "default_sampled": tuple(
            dict.fromkeys(_SCALABLE_FAMILIES + _DEFAULT_BOUNDED_FAMILIES)
        ),
        "dedicated_only": (
            "qgen_quantum_counting",
            "qgen_quantum_walk",
        ),
    }
