"""Run with mpiexec -n 4 python -m scripts.check."""

import numpy as np
from mpi4py import MPI

from src.lab import read_matrix_problem
from src.operations import dot_square, transpose_product
from pathlib import Path


def main():
    comm = MPI.COMM_WORLD
    root = comm.rank == 0
    for rows in (5, 8, 2, 1):
        matrix = vector = None
        if root:
            if rows == 5:
                matrix, vector = read_matrix_problem(Path("data"))
            else:
                rng = np.random.default_rng(2100 + rows)
                matrix = rng.normal(size=(rows, 3))
                vector = rng.normal(size=rows)
        if rows == 5:
            expected_atx = np.array([-3.5, -9., 6.])
            expected_dot = 18.25
        else:
            expected_atx = matrix.T @ vector if root else None
            expected_dot = comm.bcast(vector @ vector if root else None)
        for everywhere in (False, True):
            result = dot_square(comm, vector, everywhere)
            if root or everywhere:
                ok = result is not None and np.isclose(
                    result, expected_dot, rtol=1e-12, atol=1e-12)
            else:
                ok = result is None
            if not comm.allreduce(bool(ok), op=MPI.LAND):
                raise AssertionError(f"dot: rows={rows}, all={everywhere}")
        result = transpose_product(comm, matrix, vector)
        if root:
            ok = result.shape == (3,) and np.allclose(
                result, expected_atx, rtol=1e-12, atol=1e-12)
        else:
            ok = result is None
        if not comm.allreduce(bool(ok), op=MPI.LAND):
            raise AssertionError(f"atx: rows={rows}")
        if root:
            print(f"OK: rows={rows}, p={comm.size}, all three modes")


if __name__ == "__main__":
    main()
