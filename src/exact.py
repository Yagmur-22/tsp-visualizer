import time
from numpy.typing import NDArray


class TooManyPointsError(Exception):
    """Raised when N exceeds the practical limit for exact DP solving."""
    pass


MAX_EXACT_N = 13


def solve_exact(dist_matrix: NDArray) -> dict:
    """
    Held-Karp dynamic programming solver for TSP (exact, optimal).
    Returns dict: path (list[int]), length (float), time_seconds (float).
    Raises TooManyPointsError if n > MAX_EXACT_N.
    """
    n = dist_matrix.shape[0]
    if n > MAX_EXACT_N:
        raise TooManyPointsError(
            f"Exact method supports up to {MAX_EXACT_N} points, got {n}"
        )
    if n <= 1:
        return {"path": list(range(n)), "length": 0.0, "time_seconds": 0.0}

    start = time.perf_counter()

    # dp[(mask, j)] = (min cost visiting exactly `mask`, start at 0, end at j; parent)
    dp: dict[tuple[int, int], tuple[float, int]] = {(1, 0): (0.0, -1)}

    for mask in range(1, 1 << n):
        if not (mask & 1):
            continue  # city 0 must always be in the visited set
        for j in range(n):
            if not (mask & (1 << j)) or (mask, j) not in dp:
                continue
            cost_j, _ = dp[(mask, j)]
            for k in range(n):
                if mask & (1 << k):
                    continue
                new_mask = mask | (1 << k)
                new_cost = cost_j + dist_matrix[j, k]
                if (new_mask, k) not in dp or new_cost < dp[(new_mask, k)][0]:
                    dp[(new_mask, k)] = (new_cost, j)

    full_mask = (1 << n) - 1
    best_cost = float("inf")
    best_last = -1
    for j in range(1, n):
        if (full_mask, j) in dp:
            cost = dp[(full_mask, j)][0] + dist_matrix[j, 0]
            if cost < best_cost:
                best_cost = cost
                best_last = j

    path = []
    mask, j = full_mask, best_last
    while j != -1:
        path.append(j)
        _, prev = dp[(mask, j)]
        mask ^= (1 << j)
        j = prev
    path.reverse()

    elapsed = time.perf_counter() - start
    return {"path": path, "length": float(best_cost), "time_seconds": elapsed}
