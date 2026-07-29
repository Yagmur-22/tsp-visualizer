"""
Бенчмарк: сравнение точного метода, имитации отжига и генетического алгоритма
на контрольных наборах точек.

Запуск: python benchmark.py
Результат: таблица в консоли + PNG-графики сходимости в assets/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tsp_core import TSPGraph
from src.exact import solve_exact, MAX_EXACT_N
from src.sa import solve_sa
from src.ga import solve_ga

ASSETS_DIR = "assets"


def circle_points(n, radius=200, center=(400, 250)):
    """Точки на окружности, уже в угловом (=оптимальном) порядке."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [
        (center[0] + radius * np.cos(a), center[1] + radius * np.sin(a))
        for a in angles
    ]


def circle_optimal_length(points):
    """Известный оптимум для окружности: обход по углу (доказуемо оптимален для выпуклых точек)."""
    graph = TSPGraph(points)
    return graph.total_distance(list(range(len(points))))


def random_clusters(n, n_clusters=4, spread=40, seed=0, area=(50, 750, 50, 450)):
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = area
    centers = rng.uniform([x0, y0], [x1, y1], size=(n_clusters, 2))
    points = []
    for i in range(n):
        c = centers[i % n_clusters]
        points.append(tuple(rng.normal(c, spread)))
    return points


def uniform_random(n, seed=0, area=(50, 750, 50, 450)):
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = area
    return list(zip(rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)))


SCENARIOS = {
    "circle_10": lambda: circle_points(10),
    "circle_30": lambda: circle_points(30),
    "clusters_40": lambda: random_clusters(40),
    "uniform_60": lambda: uniform_random(60),
}


def run_scenario(name, points, seed=1):
    graph = TSPGraph(points)
    n = graph.n
    row = {"scenario": name, "n": n, "exact_length": None, "exact_time": None, "known_optimal": None}

    if n <= MAX_EXACT_N:
        r = solve_exact(graph.dist_matrix)
        row["exact_length"] = r["length"]
        row["exact_time"] = r["time_seconds"]

    r_sa = solve_sa(graph.dist_matrix, seed=seed)
    row["sa_length"] = r_sa["length"]
    row["sa_time"] = r_sa["time_seconds"]

    r_ga = solve_ga(graph.dist_matrix, seed=seed)
    row["ga_length"] = r_ga["length"]
    row["ga_time"] = r_ga["time_seconds"]

    if name.startswith("circle"):
        row["known_optimal"] = circle_optimal_length(points)

    return row, r_sa["history"], r_ga["history"]


def print_table(rows):
    header = f"{'Сценарий':<14}{'N':>4}{'Точный':>10}{'SA':>10}{'ГА':>10}{'Оптимум*':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        exact_s = f"{row['exact_length']:.1f}" if row["exact_length"] is not None else "—"
        known_s = f"{row['known_optimal']:.1f}" if row["known_optimal"] is not None else "—"
        print(
            f"{row['scenario']:<14}{row['n']:>4}{exact_s:>10}"
            f"{row['sa_length']:>10.1f}{row['ga_length']:>10.1f}{known_s:>10}"
        )
    print("* известный оптимум для точек на окружности (обход по углу вокруг неё)")


def plot_convergence(name, sa_history, ga_history):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sa_history, label="Имитация отжига", color="#16a34a")
    ax.plot(ga_history, label="Генетический алгоритм", color="#9333ea")
    ax.set_xlabel("Итерация / поколение")
    ax.set_ylabel("Длина маршрута")
    ax.set_title(f"Сходимость: {name}")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(ASSETS_DIR, f"convergence_{name}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    rows = []
    for name, gen in SCENARIOS.items():
        points = gen()
        row, sa_hist, ga_hist = run_scenario(name, points)
        rows.append(row)
        png_path = plot_convergence(name, sa_hist, ga_hist)
        print(f"[{name}] N={row['n']}: график сохранён -> {png_path}")

    print()
    print_table(rows)


if __name__ == "__main__":
    main()
