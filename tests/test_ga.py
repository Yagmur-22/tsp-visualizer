import numpy as np
import pytest

from src.tsp_core import TSPGraph
from src.exact import solve_exact
from src.ga import solve_ga, _order_crossover


def test_order_crossover_produces_valid_permutation():
    rng = np.random.default_rng(0)
    n = 10
    for _ in range(50):
        p1 = list(rng.permutation(n))
        p2 = list(rng.permutation(n))
        child = _order_crossover(p1, p2, rng)
        assert sorted(child) == list(range(n))
        assert None not in child


def test_valid_permutation_returned():
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 100, size=(20, 2))
    graph = TSPGraph(points)
    result = solve_ga(graph.dist_matrix, n_generations=50, seed=1)
    assert sorted(result["path"]) == list(range(20))


def test_history_is_non_increasing():
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 100, size=(15, 2))
    graph = TSPGraph(points)
    result = solve_ga(graph.dist_matrix, n_generations=100, seed=2)
    history = result["history"]
    assert all(history[k + 1] <= history[k] + 1e-9 for k in range(len(history) - 1))
    assert result["length"] == pytest.approx(history[-1])


def test_single_and_two_points():
    g1 = TSPGraph([(0, 0)])
    assert solve_ga(g1.dist_matrix)["length"] == pytest.approx(0.0)

    g2 = TSPGraph([(0, 0), (3, 4)])
    assert solve_ga(g2.dist_matrix)["length"] == pytest.approx(10.0)


def test_three_points_any_seed():
    graph = TSPGraph([(0, 0), (4, 0), (0, 3)])
    perimeter = 3 + 4 + 5
    for seed in range(5):
        result = solve_ga(graph.dist_matrix, n_generations=30, population_size=10, seed=seed)
        assert result["length"] == pytest.approx(perimeter)


def test_close_to_optimal_small_n():
    for seed in range(8):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(5, 9))
        points = rng.uniform(0, 100, size=(n, 2))
        graph = TSPGraph(points)

        optimal = solve_exact(graph.dist_matrix)["length"]
        ga_result = solve_ga(graph.dist_matrix, n_generations=200, population_size=60, seed=seed)

        assert ga_result["length"] >= optimal - 1e-6, f"seed={seed}: GA beat exact (impossible)"
        assert ga_result["length"] == pytest.approx(optimal, rel=0.05), f"seed={seed}"


def test_reasonable_performance_at_150_points():
    rng = np.random.default_rng(3)
    points = rng.uniform(0, 1000, size=(150, 2))
    graph = TSPGraph(points)
    result = solve_ga(graph.dist_matrix, population_size=100, n_generations=300, seed=3)
    assert result["time_seconds"] < 5.0
    assert result["length"] > 0


def test_deterministic_with_same_seed():
    rng = np.random.default_rng(9)
    points = rng.uniform(0, 100, size=(30, 2))
    graph = TSPGraph(points)
    r1 = solve_ga(graph.dist_matrix, n_generations=50, seed=7)
    r2 = solve_ga(graph.dist_matrix, n_generations=50, seed=7)
    assert r1["length"] == pytest.approx(r2["length"])
    assert r1["path"] == r2["path"]
