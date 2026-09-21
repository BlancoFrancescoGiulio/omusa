"""Export a static Kaur partition and OMUSA DAG from an OpenQASM 2 circuit."""

import argparse
import json
from pathlib import Path

from qiskit import qasm2

from omusa.partitioners import KaurSkewedPartitioner
from omusa.partitioners.static_subjobs import circuit_payload, build_static_subjobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    parser.add_argument(
        "--capacities",
        type=int,
        nargs="+",
        required=True,
        help="Effective computation capacities, excluding communication qubits",
    )
    parser.add_argument("--target-partition-sizes", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    qc = qasm2.load(str(args.circuit))
    payload = circuit_payload(qc)
    partitioner = KaurSkewedPartitioner(
        args.capacities, args.target_partition_sizes, args.seed
    )
    _, specs, result = build_static_subjobs(payload, partitioner)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "partitioning": result.to_dict(),
                "circuit_payload": payload,
                "subjob_specs": specs,
            },
            indent=2,
        )
        + "\n"
    )
    return args.output


if __name__ == "__main__":
    main()
