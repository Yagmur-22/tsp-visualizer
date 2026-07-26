import numpy as np
import pytest

from src.tsp_core import TSPGraph
from src.exact import solve_exact
from src.sa import solve_sa


def test_matches_or_beats_exact_small_n():
    for seed in range(8):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(5, 9))
        points = rng.uniform(0, 100, size=(n, 2))
        graph = TSPGraph(points)

        optimal = solve_exact(graph.dist_matrix)["length"]
        sa_result = solve_sa(graph.dist_matrix, n_iterations=3000, seed=seed)

        assert sa_result["length"] >= optimal - 1e-6, f"seed={seed}: SA beat exact (impossible)"
        assert sa_result["length"] == pytest.approx(optimal, rel=0.03), f"seed={seed}"


def test_valid_permutation_returned():
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 100, size=(20, 2))
    graph = TSPGraph(points)
    result = solve_sa(graph.dist_matrix, n_iterations=2000, seed=1)
    assert sorted(result["path"]) == list(range(20))


def test_history_is_non_increasing():
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 100, size=(15, 2))
    graph = TSPGraph(points)
    result = solve_sa(graph.dist_matrix, n_iterations=1000, seed=2)
    history = result["history"]
    assert all(history[k + 1] <= history[k] + 1e-9 for k in range(len(history) - 1))
    assert result["length"] == pytest.approx(history[-1])


def test_single_and_two_points():
    g1 = TSPGraph([(0, 0)])
    r1 = solve_sa(g1.dist_matrix)
    assert r1["length"] == pytest.approx(0.0)

    g2 = TSPGraph([(0, 0), (3, 4)])
    r2 = solve_sa(g2.dist_matrix)
    assert r2["length"] == pytest.approx(10.0)


def test_three_points_any_seed():
    graph = TSPGraph([(0, 0), (4, 0), (0, 3)])
    perimeter = 3 + 4 + 5
    for seed in range(5):
        result = solve_sa(graph.dist_matrix, n_iterations=200, seed=seed)
        assert result["length"] == pytest.approx(perimeter)


def test_reasonable_performance_at_150_points():
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 1000, size=(150, 2))
    graph = TSPGraph(points)
    result = solve_sa(graph.dist_matrix, n_iterations=5000, seed=3)
    assert result["time_seconds"] < 3.0
    assert result["length"] > 0


def test_deterministic_with_same_seed():
    rng = np.random.default_rng(9)
    points = rng.uniform(0, 100, size=(30, 2))
    graph = TSPGraph(points)
    r1 = solve_sa(graph.dist_matrix, n_iterations=500, seed=7)
    r2 = solve_sa(graph.dist_matrix, n_iterations=500, seed=7)
    assert r1["length"] == pytest.approx(r2["length"])
    assert r1["path"] == r2["path"]
