import numpy as np
import pytest

from app import (
    add_point, build_figure, run_algorithms,
    build_results_table, build_convergence_figure,
    CANVAS_X_RANGE, CANVAS_Y_RANGE,
)


def test_add_point_appends_xy():
    click_data = {"points": [{"x": 123.4, "y": 56.7}]}
    assert add_point([], click_data) == [[123.4, 56.7]]


def test_add_point_accumulates():
    points = add_point([], {"points": [{"x": 1, "y": 2}]})
    points = add_point(points, {"points": [{"x": 3, "y": 4}]})
    assert points == [[1, 2], [3, 4]]


def test_add_point_none_click_data_is_noop():
    assert add_point([[1, 2]], None) == [[1, 2]]


def test_build_figure_empty():
    fig = build_figure([])
    assert len(fig.data) == 2
    assert list(fig.data[1].x) == []


def test_build_figure_with_points():
    points = [[10, 20], [30, 40], [50, 60]]
    fig = build_figure(points)
    assert list(fig.data[1].x) == [10, 30, 50]
    assert list(fig.data[1].y) == [20, 40, 60]


def test_build_figure_with_routes_adds_line_traces():
    points = [[0, 0], [10, 0], [10, 10], [0, 10]]
    routes = {"sa": [0, 1, 2, 3]}
    fig = build_figure(points, routes)
    assert len(fig.data) == 3
    assert fig.data[1].mode == "lines"
    assert fig.data[1].x[-1] == points[0][0]
    assert fig.data[1].y[-1] == points[0][1]


def test_background_heatmap_covers_full_canvas():
    fig = build_figure([])
    bg = fig.data[0]
    assert bg.type == "heatmap"
    assert min(bg.x) == CANVAS_X_RANGE[0]
    assert max(bg.x) == CANVAS_X_RANGE[1]
    assert min(bg.y) == CANVAS_Y_RANGE[0]
    assert max(bg.y) == CANVAS_Y_RANGE[1]


def test_add_point_from_heatmap_style_click():
    click_data = {"points": [{"curveNumber": 0, "x": 340.0, "y": 180.0, "z": 0}]}
    assert add_point([], click_data) == [[340.0, 180.0]]


def _square_points():
    return [[0, 0], [0, 10], [10, 10], [10, 0]]


def test_run_algorithms_exact_only():
    result = run_algorithms(_square_points(), ["exact"], seed=1)
    assert "exact" in result["algorithms"]
    assert result["algorithms"]["exact"]["length"] == pytest.approx(40.0)
    assert result["warnings"] == []


def test_run_algorithms_sa_and_ga():
    result = run_algorithms(_square_points(), ["sa", "ga"], seed=1)
    assert "sa" in result["algorithms"] and "ga" in result["algorithms"]
    assert result["algorithms"]["sa"]["length"] == pytest.approx(40.0)
    assert result["algorithms"]["ga"]["length"] == pytest.approx(40.0)
    assert "history" in result["algorithms"]["sa"]
    assert "history" in result["algorithms"]["ga"]


def test_run_algorithms_exact_excluded_above_limit():
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 500, size=(14, 2)).tolist()
    result = run_algorithms(points, ["exact", "sa"], seed=1)
    assert "exact" not in result["algorithms"]
    assert "sa" in result["algorithms"]
    assert len(result["warnings"]) == 1
    assert "14" in result["warnings"][0]


def test_run_algorithms_paths_are_json_safe_native_ints():
    result = run_algorithms(_square_points(), ["sa"], seed=1)
    path = result["algorithms"]["sa"]["path"]
    assert all(type(i) is int for i in path)


def test_run_algorithms_empty_selection():
    result = run_algorithms(_square_points(), [], seed=1)
    assert result["algorithms"] == {}
    assert result["warnings"] == []


def test_results_table_empty():
    table = build_results_table({"algorithms": {}, "warnings": []})
    assert "нажми" in str(table.children).lower()


def test_results_table_with_data():
    result = run_algorithms(_square_points(), ["exact", "sa"], seed=1)
    table = build_results_table(result)
    assert len(table.children) == 3


def test_convergence_figure_empty_has_annotation():
    fig = build_convergence_figure({"algorithms": {}, "warnings": []})
    assert len(fig.layout.annotations) == 1
    assert len(fig.data) == 0


def test_convergence_figure_with_sa_ga():
    result = run_algorithms(_square_points(), ["sa", "ga"], seed=1)
    fig = build_convergence_figure(result)
    assert len(fig.data) == 2
    assert len(fig.layout.annotations) == 0


# tests/test_app.py — добавить эти два теста
def test_labels_hidden_above_threshold():
    rng = np.random.default_rng(5)
    points = rng.uniform(0, 800, size=(25, 2)).tolist()
    fig = build_figure(points)
    city_trace = fig.data[1]
    assert city_trace.mode == "markers"
    assert city_trace.text is None


def test_labels_shown_at_or_below_threshold():
    rng = np.random.default_rng(5)
    points = rng.uniform(0, 800, size=(20, 2)).tolist()
    fig = build_figure(points)
    city_trace = fig.data[1]
    assert city_trace.mode == "markers+text"
    assert list(city_trace.text) == [str(i) for i in range(20)]
