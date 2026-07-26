# tests/test_exact.py
from itertools import permutations

import numpy as np
import pytest

from src.tsp_core import TSPGraph
from src.exact import solve_exact, TooManyPointsError, MAX_EXACT_N


def test_square_optimal_length():
    graph = TSPGraph([(0, 0), (0, 1), (1, 1), (1, 0)])
    result = solve_exact(graph.dist_matrix)
    assert result["length"] == pytest.approx(4.0)
    assert set(result["path"]) == {0, 1, 2, 3}


def test_two_points():
    graph = TSPGraph([(0, 0), (3, 4)])
    result = solve_exact(graph.dist_matrix)
    assert result["length"] == pytest.approx(10.0)


def test_single_point():
    graph = TSPGraph([(0, 0)])
    result = solve_exact(graph.dist_matrix)
    assert result["length"] == pytest.approx(0.0)


def test_matches_brute_force_multiple_seeds():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = rng.integers(3, 8)
        points = rng.uniform(0, 10, size=(n, 2))
        graph = TSPGraph(points)
        best_brute = min(
            graph.total_distance([0, *perm])
            for perm in permutations(range(1, n))
        )
        result = solve_exact(graph.dist_matrix)
        assert result["length"] == pytest.approx(best_brute), f"seed={seed}, n={n}"


def test_raises_above_limit():
    points = [(i, 0) for i in range(MAX_EXACT_N + 1)]
    graph = TSPGraph(points)
    with pytest.raises(TooManyPointsError):
        solve_exact(graph.dist_matrix)


def test_at_limit_does_not_raise():
    points = [(i, 0) for i in range(MAX_EXACT_N)]
    graph = TSPGraph(points)
    result = solve_exact(graph.dist_matrix)
    assert result["length"] >= 0
