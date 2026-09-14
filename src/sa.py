# src/sa.py
import time
import numpy as np
from numpy.typing import NDArray


def _two_opt(dist_matrix: NDArray, path: list[int]) -> list[int]:
    n = len(path)
    path = path[:]
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                a, b = path[i], path[i + 1]
                c, d = path[j], path[(j + 1) % n]
                delta = (
                    dist_matrix[a, c] + dist_matrix[b, d]
                    - dist_matrix[a, b] - dist_matrix[c, d]
                )
                if delta < -1e-9:
                    path[i + 1:j + 1] = path[i + 1:j + 1][::-1]
                    improved = True
    return path


def solve_sa(
    dist_matrix: NDArray,
    initial_temp: float | None = None,
    cooling_rate: float = 0.995,
    n_iterations: int = 10000,
    seed: int | None = None,
) -> dict:
    """
    Simulated annealing solver for TSP.
    Returns dict: path, length, time_seconds, history (best length per iteration).
    initial_temp=None auto-scales to the problem's distance scale.
    """
    dist_matrix = np.asarray(dist_matrix, dtype=float)
    n = dist_matrix.shape[0]
    rng = np.random.default_rng(seed)

    if initial_temp is not None and not (np.isfinite(initial_temp) and initial_temp > 0):
        raise ValueError(f"initial_temp must be a finite positive number, got {initial_temp!r}")

    if n <= 1:
        return {"path": list(range(n)), "length": 0.0, "time_seconds": 0.0, "history": [0.0]}
    if n == 2:
        length = 2 * dist_matrix[0, 1]
        return {"path": [0, 1], "length": float(length), "time_seconds": 0.0, "history": [length]}

    def tour_length(p):
        idx = np.asarray(p)
        return float(dist_matrix[idx, np.roll(idx, -1)].sum())

    start = time.perf_counter()

    current = list(rng.permutation(n))
    current = _two_opt(dist_matrix, current)
    current_len = tour_length(current)

    if initial_temp is None:
        initial_temp = max(current_len / n, 1e-6) * 10

    best, best_len = current[:], current_len
    history = [best_len]
    T = initial_temp

    for _ in range(n_iterations):
        i, j = sorted(rng.choice(n, size=2, replace=False))
        if i == 0 and j == n - 1:
            history.append(best_len)
            T *= cooling_rate
            continue

        prev_i = current[i - 1]
        next_j = current[(j + 1) % n]
        a, b = current[i], current[j]

        delta = (
            dist_matrix[prev_i, b] + dist_matrix[a, next_j]
            - dist_matrix[prev_i, a] - dist_matrix[b, next_j]
        )

        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-12)):
            current[i:j + 1] = current[i:j + 1][::-1]
            current_len += delta
            if current_len < best_len:
                best, best_len = current[:], current_len

        history.append(best_len)
        T *= cooling_rate

    elapsed = time.perf_counter() - start
    return {"path": best, "length": float(best_len), "time_seconds": elapsed, "history": history}