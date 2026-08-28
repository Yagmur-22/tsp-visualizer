from app import build_routes_figure


def _square():
    return [[0, 0], [0, 10], [10, 10], [10, 0]]


def test_routes_figure_empty_when_no_results():
    fig = build_routes_figure(_square(), {"algorithms": {}, "warnings": []})
    assert len(fig.data) == 0
    assert len(fig.layout.annotations) == 1


def test_routes_figure_one_panel_per_algorithm():
    results = {
        "algorithms": {
            "sa": {"path": [0, 1, 2, 3], "length": 40.0, "time_seconds": 0.1},
            "ga": {"path": [0, 2, 1, 3], "length": 45.0, "time_seconds": 0.2},
        },
        "warnings": [],
    }
    fig = build_routes_figure(_square(), results)
    assert len(fig.data) == 4
    titles = [a.text for a in fig.layout.annotations]
    assert any("Имитация отжига" in t and "40" in t for t in titles)
    assert any("Генетический" in t and "45" in t for t in titles)


def test_routes_figure_single_algorithm():
    results = {"algorithms": {"exact": {"path": [0, 1, 2, 3], "length": 40.0, "time_seconds": 0.01}}, "warnings": []}
    fig = build_routes_figure(_square(), results)
    assert len(fig.data) == 2


def test_routes_figure_three_algorithms_distinct_colors():
    results = {
        "algorithms": {
            "exact": {"path": [0, 1, 2, 3], "length": 40.0, "time_seconds": 0.01},
            "sa": {"path": [0, 1, 2, 3], "length": 40.0, "time_seconds": 0.1},
            "ga": {"path": [0, 2, 1, 3], "length": 45.0, "time_seconds": 0.2},
        },
        "warnings": [],
    }
    fig = build_routes_figure(_square(), results)
    assert len(fig.data) == 6
    route_traces = [t for t in fig.data if t.mode == "lines"]
    colors = {t.line.color for t in route_traces}
    assert len(colors) == 3


def test_routes_figure_markers_have_hover_text_always():
    results = {"algorithms": {"sa": {"path": [0, 1, 2, 3], "length": 40.0, "time_seconds": 0.1}}, "warnings": []}
    fig = build_routes_figure(_square(), results)
    marker_trace = fig.data[1]
    assert marker_trace.hoverinfo == "text"
    assert list(marker_trace.hovertext) == ["Точка 0", "Точка 1", "Точка 2", "Точка 3"]


def test_routes_figure_labels_visible_at_15_points():
    import numpy as np
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 800, size=(15, 2)).tolist()
    path = list(range(15))
    results = {"algorithms": {"sa": {"path": path, "length": 100.0, "time_seconds": 0.1}}, "warnings": []}
    fig = build_routes_figure(points, results)
    marker_trace = fig.data[1]
    assert marker_trace.mode == "markers+text"
    assert list(marker_trace.text) == [str(i) for i in range(15)]


def test_routes_figure_labels_hidden_above_15_points():
    import numpy as np
    rng = np.random.default_rng(1)
    points = rng.uniform(0, 800, size=(16, 2)).tolist()
    path = list(range(16))
    results = {"algorithms": {"sa": {"path": path, "length": 100.0, "time_seconds": 0.1}}, "warnings": []}
    fig = build_routes_figure(points, results)
    marker_trace = fig.data[1]
    assert marker_trace.mode == "markers"
    assert marker_trace.text is None
    assert list(marker_trace.hovertext) == [f"Точка {i}" for i in range(16)]
