# src/ga.py
import time
import numpy as np
from numpy.typing import NDArray


def _tour_length(dist_matrix: NDArray, tour: list[int]) -> float:
    idx = np.asarray(tour)
    return float(dist_matrix[idx, np.roll(idx, -1)].sum())


def _tournament_select(population: list[list[int]], fitnesses: list[float], k: int, rng) -> list[int]:
    contenders = rng.choice(len(population), size=k, replace=False)
    best_idx = min(contenders, key=lambda idx: fitnesses[idx])
    return population[best_idx][:]


def _order_crossover(parent1: list[int], parent2: list[int], rng) -> list[int]:
    n = len(parent1)
    i, j = sorted(rng.choice(n, size=2, replace=False))
    child = [None] * n
    child[i:j + 1] = parent1[i:j + 1]
    filled = set(child[i:j + 1])
    pos = (j + 1) % n
    for city in parent2:
        if city not in filled:
            child[pos] = city
            filled.add(city)
            pos = (pos + 1) % n
    return child


def _swap_mutation(tour: list[int], rng) -> list[int]:
    n = len(tour)
    i, j = rng.choice(n, size=2, replace=False)
    tour = tour[:]
    tour[i], tour[j] = tour[j], tour[i]
    return tour


def solve_ga(
    dist_matrix: NDArray,
    population_size: int = 100,
    n_generations: int = 300,
    mutation_rate: float = 0.02,
    tournament_size: int = 5,
    elite_size: int = 2,
    seed: int | None = None,
) -> dict:
    """
    Генетический алгоритм для TSP.
    Возвращает: path, length, time_seconds, history (лучшая длина по поколениям).
    """
    dist_matrix = np.asarray(dist_matrix, dtype=float)
    if population_size < 1:
        raise ValueError(f"population_size must be at least 1, got {population_size}")
    if tournament_size > population_size:
        raise ValueError(
            f"tournament_size ({tournament_size}) cannot exceed population_size ({population_size})"
        )

    n = dist_matrix.shape[0]
    rng = np.random.default_rng(seed)

    if n <= 1:
        return {"path": list(range(n)), "length": 0.0, "time_seconds": 0.0, "history": [0.0]}
    if n == 2:
        length = 2 * dist_matrix[0, 1]
        return {"path": [0, 1], "length": float(length), "time_seconds": 0.0, "history": [length]}

    start = time.perf_counter()

    population = [list(rng.permutation(n)) for _ in range(population_size)]
    fitnesses = [_tour_length(dist_matrix, ind) for ind in population]

    best_idx = int(np.argmin(fitnesses))
    best = population[best_idx][:]
    best_len = fitnesses[best_idx]
    history = [best_len]

    for _ in range(n_generations):
        ranked = sorted(range(population_size), key=lambda idx: fitnesses[idx])
        new_population = [population[idx][:] for idx in ranked[:elite_size]]

        while len(new_population) < population_size:
            parent1 = _tournament_select(population, fitnesses, tournament_size, rng)
            parent2 = _tournament_select(population, fitnesses, tournament_size, rng)
            child = _order_crossover(parent1, parent2, rng)
            if rng.random() < mutation_rate:
                child = _swap_mutation(child, rng)
            new_population.append(child)

        population = new_population
        fitnesses = [_tour_length(dist_matrix, ind) for ind in population]

        gen_best_idx = int(np.argmin(fitnesses))
        if fitnesses[gen_best_idx] < best_len:
            best_len = fitnesses[gen_best_idx]
            best = population[gen_best_idx][:]

        history.append(best_len)

    elapsed = time.perf_counter() - start
    return {"path": best, "length": float(best_len), "time_seconds": elapsed, "history": history}