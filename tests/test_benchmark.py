import pytest

from benchmark import circle_points, circle_optimal_length, random_clusters, uniform_random, run_scenario


def test_circle_points_count_and_radius():
    pts = circle_points(12, radius=100, center=(0, 0))
    assert len(pts) == 12
    for x, y in pts:
        assert (x**2 + y**2) ** 0.5 == pytest.approx(100.0)


def test_circle_optimal_matches_exact_for_small_n():
    from src.tsp_core import TSPGraph
    from src.exact import solve_exact

    pts = circle_points(9, radius=150, center=(400, 250))
    known = circle_optimal_length(pts)
    graph = TSPGraph(pts)
    exact_len = solve_exact(graph.dist_matrix)["length"]
    assert known == pytest.approx(exact_len)


def test_random_clusters_and_uniform_shapes():
    assert len(random_clusters(25, seed=1)) == 25
    assert len(uniform_random(25, seed=1)) == 25


def test_run_scenario_includes_exact_for_small_n():
    pts = circle_points(8)
    row, sa_hist, ga_hist = run_scenario("circle_8", pts, seed=1)
    assert row["exact_length"] is not None
    assert row["known_optimal"] == pytest.approx(row["exact_length"])
    assert len(sa_hist) > 0 and len(ga_hist) > 0


def test_run_scenario_skips_exact_above_limit():
    pts = uniform_random(20, seed=2)
    row, _, _ = run_scenario("uniform_20", pts, seed=1)
    assert row["exact_length"] is None
    assert row["sa_length"] > 0 and row["ga_length"] > 0
