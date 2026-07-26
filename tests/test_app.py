from app import add_point, build_figure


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
    assert len(fig.data) == 1
    assert list(fig.data[0].x) == []


def test_build_figure_with_points():
    points = [[10, 20], [30, 40], [50, 60]]
    fig = build_figure(points)
    assert list(fig.data[0].x) == [10, 30, 50]
    assert list(fig.data[0].y) == [20, 40, 60]
    assert list(fig.data[0].text) == ["0", "1", "2"]
