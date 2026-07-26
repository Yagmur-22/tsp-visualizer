import numpy as np
import pytest

from src.tsp_core import TSPGraph


def test_dist_matrix_symmetric():
    graph = TSPGraph([(0, 0), (3, 4), (6, 8)])
    assert graph.dist_matrix.shape == (3, 3)
    assert np.allclose(graph.dist_matrix, graph.dist_matrix.T)
    assert np.allclose(np.diag(graph.dist_matrix), 0)


def test_known_distance():
    graph = TSPGraph([(0, 0), (3, 4)])
    assert graph.dist_matrix[0, 1] == pytest.approx(5.0)


def test_total_distance_square():
    graph = TSPGraph([(0, 0), (0, 1), (1, 1), (1, 0)])
    assert graph.total_distance([0, 1, 2, 3]) == pytest.approx(4.0)


def test_total_distance_rotation_invariant():
    graph = TSPGraph([(0, 0), (0, 1), (1, 1), (1, 0)])
    d1 = graph.total_distance([0, 1, 2, 3])
    d2 = graph.total_distance([1, 2, 3, 0])
    assert d1 == pytest.approx(d2)


def test_add_point():
    graph = TSPGraph([(0, 0), (1, 0)])
    graph.add_point((1, 1))
    assert graph.n == 3
    assert graph.dist_matrix.shape == (3, 3)


def test_invalid_shape_raises():
    with pytest.raises(ValueError):
        TSPGraph([(0, 0, 0), (1, 1, 1)])
