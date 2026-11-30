"""Recreate both tables and the plot from the project root."""

import csv
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt


def main():
    out = Path("report")
    out.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    records = []
    with TemporaryDirectory() as temp:
        for p in (1, 2, 4):
            file = Path(temp) / f"p{p}.csv"
            subprocess.run(["mpiexec", "-n", str(p), sys.executable, "-m",
                            "scripts.measure", str(file)], env=env,
                           check=True, timeout=180)
            with file.open(newline="") as handle:
                records.extend(csv.DictReader(handle))

    with (out / "measurements.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    times = defaultdict(list)
    for row in records:
        times[row["task"], row["mode"], int(row["p"])].append(
            float(row["seconds"]) * 1e6)
    with (out / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("task", "mode", "p", "median_us", "min_us",
                         "max_us", "speedup"))
        for (task, mode, p), values in times.items():
            base = median(times[task, "numpy", 1])
            writer.writerow((task, mode, p, median(values), min(values),
                             max(values), base / median(values)))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, task, title in zip(axes, ("dot", "atx"),
                               ("Скалярное произведение", "Произведение Aᵀx")):
        ax.axhline(median(times[task, "numpy", 1]), color="black",
                   linestyle="--", label="NumPy, 1 поток")
        modes = ("reduce", "allreduce") if task == "dot" else ("reduce",)
        for mode in modes:
            points = [median(times[task, mode, p]) for p in (1, 2, 4)]
            ax.plot((1, 2, 4), points, marker="o", label=mode.title())
        ax.set(title=title, xlabel="Число MPI-процессов", xticks=[1, 2, 4],
               ylabel="Время, мкс", ylim=(0, None))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(out / "timings.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
