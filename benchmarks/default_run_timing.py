"""Median runtime of default runs, for comparing two versions of the library.

Run it with each version installed and compare the numbers:

    python benchmarks/default_run_timing.py

The runs use the default settings, so nothing optional (stopping rules,
trajectory recording) is active. The first run of every algorithm is a
warm-up and is not timed.
"""

from __future__ import annotations

import statistics

import pygpumeta

SEEDS = (1, 2, 3, 4, 5)


def main() -> None:
    print(f"pygpumeta {pygpumeta.__version__}; rastrigin, 30 variables, 1000 iterations")
    print("| algorithm | population | median s | min s | best value (seed 1) |")
    print("| --- | --- | --- | --- | --- |")
    for algorithm in ("gwo", "abc", "hho", "pso"):
        for pop_size in (1024, 8192):
            common = {"dim": 30, "algorithm": algorithm, "pop_size": pop_size}
            pygpumeta.minimize("rastrigin", max_iter=5, **common)
            results = [
                pygpumeta.minimize("rastrigin", max_iter=1000, seed=seed, **common)
                for seed in SEEDS
            ]
            times = [r.runtime for r in results]
            print(
                f"| {algorithm} | {pop_size} | {statistics.median(times):.3f} | "
                f"{min(times):.3f} | {results[0].fun:.6e} |"
            )


if __name__ == "__main__":
    main()
