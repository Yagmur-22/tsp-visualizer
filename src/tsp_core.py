# src/tsp_core.py
import numpy as np
from numpy.typing import NDArray


class TSPGraph:
    def __init__(self, points: list[tuple[float, float]] | NDArray) -> None:
        self.points: NDArray = np.array(points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError("points must be an Nx2 array of (x, y) coordinates")
        if not np.all(np.isfinite(self.points)):
            raise ValueError("all point coordinates must be finite numbers (no NaN/inf)")
        self.n: int = self.points.shape[0]
        self.dist_matrix: NDArray = self._compute_dist_matrix()

    def _compute_dist_matrix(self) -> NDArray:
        diff = self.points[:, np.newaxis, :] - self.points[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=-1))

    def total_distance(self, permutation: list[int] | NDArray) -> float:
        perm = np.asarray(permutation)
        if len(perm) != self.n:
            raise ValueError(f"permutation length {len(perm)} != number of points {self.n}")
        if set(perm.tolist()) != set(range(self.n)):
            raise ValueError("permutation must contain each city index exactly once")
        rolled = np.roll(perm, -1)
        return float(self.dist_matrix[perm, rolled].sum())

    def add_point(self, point: tuple[float, float]) -> None:
        self.points = np.vstack([self.points, point])
        self.n += 1
        self.dist_matrix = self._compute_dist_matrix()

    def __repr__(self) -> str:
        return f"TSPGraph(n={self.n})"