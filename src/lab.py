"""Command-line interface for both tasks; run as python -m src.lab."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .operations import dot_square, transpose_product


def read_matrix_problem(directory):
    cols, rows = map(int, (directory / "in.dat").read_text().split())
    if min(rows, cols) < 1:
        raise ValueError("Matrix dimensions must be positive")
    matrix = np.loadtxt(directory / "AData.dat").reshape(rows, cols)
    vector = np.loadtxt(directory / "xData.dat").reshape(rows)
    return matrix, vector


def main():
    parser = ArgumentParser()
    commands = parser.add_subparsers(dest="task", required=True)
    dot = commands.add_parser("dot")
    dot.add_argument("--size", type=int, default=5)
    dot.add_argument("--mode", choices=["reduce", "allreduce"],
                     default="reduce")
    atx = commands.add_parser("atx")
    atx.add_argument("--data", type=Path, default=Path("data"))
    atx.add_argument("--output", type=Path, default=Path("Results_atx.dat"))
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    root = comm.rank == 0

    if args.task == "dot":
        if args.size < 1:
            parser.error("--size must be positive")
        vector = np.arange(1, args.size + 1, dtype=float) if root else None
        everywhere = args.mode == "allreduce"
        result = dot_square(comm, vector, everywhere)
        reference = np.dot(vector, vector) if root else None
        if everywhere:
            reference = comm.bcast(reference, root=0)
        valid = result is None or np.isclose(result, reference, rtol=1e-12,
                                             atol=1e-12)
        if not comm.allreduce(bool(valid), op=MPI.LAND):
            raise SystemExit("Dot product failed the NumPy check")
        if root:
            print(f"{args.mode}: {float(result):.17g}; NumPy check passed")
    else:
        matrix = vector = error = None
        if root:
            try:
                matrix, vector = read_matrix_problem(args.data)
            except (ValueError, OSError) as exc:
                error = str(exc)
        error = comm.bcast(error, root=0)
        if error:
            raise SystemExit(error)
        result = transpose_product(comm, matrix, vector)
        if root:
            np.testing.assert_allclose(result, matrix.T @ vector,
                                       rtol=1e-12, atol=1e-12)
            np.savetxt(args.output, result, fmt="%.17g")
            print(f"Saved {result.size} values; NumPy check passed")


if __name__ == "__main__":
    main()
