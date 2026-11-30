"""One MPI run writes batch timings for one process count."""

import csv
import sys

import numpy as np
from mpi4py import MPI

from src.operations import dot_square, transpose_product


def main():
    comm = MPI.COMM_WORLD
    root = comm.rank == 0
    vector = matrix = x = None
    expected = {}
    if root:
        rng = np.random.default_rng(2202)
        vector = rng.normal(size=350_003)
        matrix = rng.normal(size=(4099, 96))
        x = rng.normal(size=4099)
        expected = {"dot": vector @ vector, "atx": matrix.T @ x}

    methods = [
        ("dot", "reduce", lambda: dot_square(comm, vector)),
        ("dot", "allreduce", lambda: dot_square(comm, vector, True)),
        ("atx", "reduce", lambda: transpose_product(comm, matrix, x)),
    ]
    if comm.size == 1:
        methods.extend([("dot", "numpy", lambda: np.dot(vector, vector)),
                        ("atx", "numpy", lambda: matrix.T @ x)])

    samples = []
    for trial in range(12):
        shift = trial % len(methods)
        for task, mode, operation in methods[shift:] + methods[:shift]:
            comm.Barrier()
            start = MPI.Wtime()
            for _ in range(10):
                answer = operation()
            duration = MPI.Wtime() - start
            maximum = comm.reduce(duration, op=MPI.MAX, root=0)
            ok = True
            if root:
                error = float(np.max(np.abs(answer - expected[task])))
                ok = np.allclose(answer, expected[task],
                                 rtol=1e-12, atol=1e-12)
                if trial >= 3:
                    samples.append((task, mode, comm.size, trial - 2,
                                    maximum / 10, error))
            if not comm.bcast(ok):
                raise AssertionError(f"{task}/{mode}: wrong result")
    if root:
        with open(sys.argv[1], "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("task", "mode", "p", "trial", "seconds",
                             "max_abs_error"))
            writer.writerows(samples)


if __name__ == "__main__":
    main()
