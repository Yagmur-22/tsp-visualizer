from app import add_point, build_figure, CANVAS_X_RANGE, CANVAS_Y_RANGE


def test_add_point_appends_xy():
    click_data = {"points": [{"x": 123.4, "y": 56.7}]}
    result = add_point([], click_data)
    assert result == [[123.4, 56.7]]


def test_add_point_accumulates():
    click_data1 = {"points": [{"x": 1, "y": 2}]}
    click_data2 = {"points": [{"x": 3, "y": 4}]}
    points = add_point([], click_data1)
    points = add_point(points, click_data2)
    assert points == [[1, 2], [3, 4]]


def test_add_point_none_click_data_is_noop():
    assert add_point([[1, 2]], None) == [[1, 2]]


def test_build_figure_empty():
    fig = build_figure([])
    assert len(fig.data) == 2  # background heatmap + (empty) city-markers trace
    assert list(fig.data[1].x) == []


def test_build_figure_with_points():
    points = [[10, 20], [30, 40], [50, 60]]
    fig = build_figure(points)
    assert list(fig.data[1].x) == [10, 30, 50]
    assert list(fig.data[1].y) == [20, 40, 60]
    assert list(fig.data[1].text) == ["0", "1", "2"]


def test_background_heatmap_covers_full_canvas():
    fig = build_figure([])
    bg = fig.data[0]
    assert bg.type == "heatmap"
    assert min(bg.x) == CANVAS_X_RANGE[0]
    assert max(bg.x) == CANVAS_X_RANGE[1]
    assert min(bg.y) == CANVAS_Y_RANGE[0]
    assert max(bg.y) == CANVAS_Y_RANGE[1]
    assert bg.showscale is False
    assert bg.hoverinfo == "none"


def test_add_point_from_heatmap_style_click():
    click_data = {"points": [{"curveNumber": 0, "x": 340.0, "y": 180.0, "z": 0}]}
    assert add_point([], click_data) == [[340.0, 180.0]]
