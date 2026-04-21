"""
Lab 8 - ACO Algorithms for TSP
Implements: Ant System (AS), Elitist AS, Rank-Based AS
"""

import numpy as np
import time
import random

# ─── Default distance matrix (can be overridden) ────────────────────────────
DEFAULT_DISTANCE_MATRIX = np.array([
    [0,  29, 20, 21, 17, 28, 31, 23, 44, 34],
    [29,  0, 15, 29, 28, 40, 43, 17, 49, 33],
    [20, 15,  0, 15, 14, 25, 28,  6, 34, 18],
    [21, 29, 15,  0,  4, 12, 13, 12, 21,  7],
    [17, 28, 14,  4,  0,  8,  9, 10, 17,  3],
    [28, 40, 25, 12,  8,  0,  4, 18, 13, 10],
    [31, 43, 28, 13,  9,  4,  0, 22,  9, 13],
    [23, 17,  6, 12, 10, 18, 22,  0, 28, 12],
    [44, 49, 34, 21, 17, 13,  9, 28,  0, 18],
    [34, 33, 18,  7,  3, 10, 13, 12, 18,  0],
], dtype=float)

INITIAL_PHEROMONE = 0.1


# ─── Shared helpers ──────────────────────────────────────────────────────────

def tour_length(tour, dist_matrix):
    """Total length of a closed tour."""
    n = len(tour)
    return sum(dist_matrix[tour[i]][tour[(i + 1) % n]] for i in range(n))


def build_tour(start, pheromone, heuristic, alpha, beta, n):
    """Construct one ant's tour using pheromone + heuristic info."""
    visited = [False] * n
    tour = [start]
    visited[start] = True

    for _ in range(n - 1):
        current = tour[-1]
        probs = []
        candidates = []

        for j in range(n):
            if not visited[j]:
                tau = pheromone[current][j] ** alpha
                eta = heuristic[current][j] ** beta
                probs.append(tau * eta)
                candidates.append(j)

        total = sum(probs)
        probs = [p / total for p in probs]

        # Roulette wheel selection
        r = random.random()
        cumulative = 0.0
        chosen = candidates[-1]
        for idx, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                chosen = candidates[idx]
                break

        tour.append(chosen)
        visited[chosen] = True

    return tour


# ─── Algorithm 1: Ant System (AS) ────────────────────────────────────────────

def ant_system(dist_matrix, n_ants=10, n_iterations=100,
               alpha=1.0, beta=5.0, rho=0.5, Q=1.0,
               init_pheromone=INITIAL_PHEROMONE):
    n = len(dist_matrix)
    with np.errstate(divide='ignore', invalid='ignore'):
        heuristic = np.where(dist_matrix == 0, 0, 1.0 / dist_matrix)

    pheromone = np.full((n, n), init_pheromone)
    best_tour = None
    best_length = float('inf')
    history = []

    for iteration in range(n_iterations):
        all_tours = []
        for k in range(n_ants):
            start = k % n
            tour = build_tour(start, pheromone, heuristic, alpha, beta, n)
            length = tour_length(tour, dist_matrix)
            all_tours.append((tour, length))
            if length < best_length:
                best_length = length
                best_tour = tour[:]

        # Evaporate
        pheromone *= (1 - rho)

        # Deposit
        for tour, length in all_tours:
            delta = Q / length
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                pheromone[a][b] += delta
                pheromone[b][a] += delta

        history.append(best_length)

    return best_tour, best_length, history


# ─── Algorithm 2: Elitist Ant System (EAS) ───────────────────────────────────

def elitist_ant_system(dist_matrix, n_ants=10, n_iterations=100,
                       alpha=1.0, beta=5.0, rho=0.5, Q=1.0,
                       elitist_weight=5,
                       init_pheromone=INITIAL_PHEROMONE):
    n = len(dist_matrix)
    with np.errstate(divide='ignore', invalid='ignore'):
        heuristic = np.where(dist_matrix == 0, 0, 1.0 / dist_matrix)

    pheromone = np.full((n, n), init_pheromone)
    best_tour = None
    best_length = float('inf')
    history = []

    for iteration in range(n_iterations):
        all_tours = []
        for k in range(n_ants):
            start = k % n
            tour = build_tour(start, pheromone, heuristic, alpha, beta, n)
            length = tour_length(tour, dist_matrix)
            all_tours.append((tour, length))
            if length < best_length:
                best_length = length
                best_tour = tour[:]

        # Evaporate
        pheromone *= (1 - rho)

        # Regular deposit (all ants)
        for tour, length in all_tours:
            delta = Q / length
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                pheromone[a][b] += delta
                pheromone[b][a] += delta

        # Elitist deposit (best-so-far tour gets extra reinforcement)
        if best_tour is not None:
            delta_elite = elitist_weight / best_length
            for i in range(n):
                a, b = best_tour[i], best_tour[(i + 1) % n]
                pheromone[a][b] += delta_elite
                pheromone[b][a] += delta_elite

        history.append(best_length)

    return best_tour, best_length, history


# ─── Algorithm 3: Rank-Based Ant System (ASrank) ─────────────────────────────

def rank_based_ant_system(dist_matrix, n_ants=10, n_iterations=100,
                          alpha=1.0, beta=5.0, rho=0.5, Q=1.0,
                          w=6,
                          init_pheromone=INITIAL_PHEROMONE):
    """
    ASrank: ants sorted by tour length each iteration.
    Only top (w-1) ants + best-so-far ant deposit pheromone.
    Weight of rank-r ant = max(0, w - r); best-so-far has weight w.
    """
    n = len(dist_matrix)
    with np.errstate(divide='ignore', invalid='ignore'):
        heuristic = np.where(dist_matrix == 0, 0, 1.0 / dist_matrix)

    pheromone = np.full((n, n), init_pheromone)
    best_tour = None
    best_length = float('inf')
    history = []

    for iteration in range(n_iterations):
        all_tours = []
        for k in range(n_ants):
            start = k % n
            tour = build_tour(start, pheromone, heuristic, alpha, beta, n)
            length = tour_length(tour, dist_matrix)
            all_tours.append((tour, length))
            if length < best_length:
                best_length = length
                best_tour = tour[:]

        # Evaporate
        pheromone *= (1 - rho)

        # Sort ants by tour length (ascending)
        all_tours_sorted = sorted(all_tours, key=lambda x: x[1])

        # Only top (w-1) ants deposit with rank-based weight
        for r, (tour, length) in enumerate(all_tours_sorted[:w - 1], start=1):
            weight = max(0, w - r)
            delta = weight * Q / length
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                pheromone[a][b] += delta
                pheromone[b][a] += delta

        # Best-so-far deposits with weight w
        if best_tour is not None:
            delta_bs = w * Q / best_length
            for i in range(n):
                a, b = best_tour[i], best_tour[(i + 1) % n]
                pheromone[a][b] += delta_bs
                pheromone[b][a] += delta_bs

        history.append(best_length)

    return best_tour, best_length, history


# ─── Comparison runner ────────────────────────────────────────────────────────

def run_comparison(dist_matrix=None, n_ants=10, n_iterations=100,
                   alpha=1.0, beta=5.0, rho=0.5,
                   elitist_weight=5, w=6,
                   init_pheromone=INITIAL_PHEROMONE, seed=42):
    """
    Run all three algorithms and return comparison results.
    Returns a dict with keys: 'AS', 'EAS', 'ASrank'
    Each value: {'best_tour', 'best_length', 'history', 'time_sec'}
    """
    random.seed(seed)
    np.random.seed(seed)

    if dist_matrix is None:
        dist_matrix = DEFAULT_DISTANCE_MATRIX

    results = {}

    for name, fn, kwargs in [
        ("AS",     ant_system,           {}),
        ("EAS",    elitist_ant_system,   {"elitist_weight": elitist_weight}),
        ("ASrank", rank_based_ant_system, {"w": w}),
    ]:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()
        tour, length, history = fn(
            dist_matrix,
            n_ants=n_ants,
            n_iterations=n_iterations,
            alpha=alpha,
            beta=beta,
            rho=rho,
            init_pheromone=init_pheromone,
            **kwargs
        )
        elapsed = time.perf_counter() - t0
        results[name] = {
            "best_tour": [c + 1 for c in tour],   # 1-indexed for display
            "best_length": round(length, 4),
            "history": history,
            "time_sec": round(elapsed, 6),
        }

    return results


# ─── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Lab 8 — ACO Algorithms on TSP")
    print("Distance matrix: 10-city default")
    print("=" * 60)

    results = run_comparison()

    for algo, res in results.items():
        print(f"\n[{algo}]")
        print(f"  Best Tour   : {res['best_tour']}")
        print(f"  Best Length : {res['best_length']}")
        print(f"  Time (s)    : {res['time_sec']}")
