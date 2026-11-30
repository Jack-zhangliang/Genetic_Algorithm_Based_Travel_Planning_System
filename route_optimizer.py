# -*- coding: utf-8 -*-
"""
Route optimizer based on the uploaded Genetic Algorithm (TSP) example.

Chromosome:
    Stores only the destination order. The selected start is fixed at both ends.

Genetic operators preserved from the reference:
    - inverse-objective fitness / roulette parent selection
    - elitism
    - order-preserving crossover
    - swap mutation
"""

import random
import numpy as np
import pandas as pd


def weighted_select_destinations(nodes, ratings, days, daily_min=3, daily_max=4,
                                 preference="rating", seed=None):
    """
    Select only 景点游玩 and 购物消费 records using weighted random sampling.

    rating:
        overall_rating alone controls the preference weight.
    reviews:
        comment_num alone controls the preference weight.

    A positive baseline weight keeps every eligible destination selectable;
    higher preference scores increase selection probability without making
    the result a deterministic top-N ranking.
    """
    rng = random.Random(seed)
    daily_counts = [rng.randint(daily_min, daily_max) for _ in range(int(days))]
    count = sum(daily_counts)

    allowed = nodes[
        nodes["activity_type"].isin(["景点游玩", "购物消费"])
    ].copy()

    if allowed.empty:
        raise ValueError("nodes.csv 中没有 景点游玩 或 购物消费 记录。")

    rating_fields = ratings[["uid", "overall_rating", "comment_num"]].copy()
    candidates = allowed.drop(
        columns=["overall_rating", "comment_num"], errors="ignore"
    ).merge(rating_fields, on="uid", how="left")

    if count > len(candidates):
        raise ValueError(
            f"当前需要选择 {count} 个地点，但符合条件的景点游玩/购物消费只有 "
            f"{len(candidates)} 个。"
        )

    if preference == "rating":
        # Only average rating affects this preference.
        raw_scores = pd.to_numeric(
            candidates["overall_rating"], errors="coerce"
        ).fillna(0).clip(lower=0, upper=5)
        preference_name = "综合评分"
    elif preference == "reviews":
        # Only review count affects this preference. Log transform reduces
        # domination by a small number of exceptionally popular places.
        raw_scores = pd.to_numeric(
            candidates["comment_num"], errors="coerce"
        ).fillna(0).clip(lower=0)
        raw_scores = np.log1p(raw_scores)
        preference_name = "评论数量"
    else:
        raise ValueError("preference 必须是 'rating' 或 'reviews'。")

    score_min = float(raw_scores.min())
    score_max = float(raw_scores.max())

    if score_max > score_min:
        normalized = (raw_scores - score_min) / (score_max - score_min)
    else:
        normalized = pd.Series(0.5, index=candidates.index)

    # Weight range 1..5: a clear preference, while retaining randomness.
    weights = 1.0 + 4.0 * normalized

    chosen = candidates.sample(
        n=count,
        replace=False,
        weights=weights,
        random_state=seed
    ).copy()

    chosen.attrs["preference_name"] = preference_name
    return chosen.reset_index(drop=True), daily_counts


def build_objective_edges(edges, relevant_uids, objective):
    """
    For each directed UID pair, retain the transport option that best serves
    the selected objective. Tie-break with the other metric.
    """
    relevant = set(map(str, relevant_uids))
    df = edges[
        edges["from_uid"].astype(str).isin(relevant)
        & edges["to_uid"].astype(str).isin(relevant)
    ].copy()

    numeric_cols = ["distance_m", "duration_s", "price_yuan"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["from_uid", "to_uid", "duration_s", "price_yuan"])
    df["from_uid"] = df["from_uid"].astype(str)
    df["to_uid"] = df["to_uid"].astype(str)

    if objective == "cost":
        sort_cols = ["price_yuan", "duration_s"]
    elif objective == "time":
        sort_cols = ["duration_s", "price_yuan"]
    else:
        raise ValueError("objective must be 'cost' or 'time'")

    # One selected transport option for each directed leg.
    df = df.sort_values(sort_cols, ascending=True, kind="mergesort")
    best = df.drop_duplicates(["from_uid", "to_uid"], keep="first")
    return best.set_index(["from_uid", "to_uid"], drop=False)


def order_preserving_crossover(parent1, parent2):
    """Copy a segment from Parent 1; fill remaining slots in Parent 2 order."""
    start, stop = sorted(random.sample(range(len(parent1) + 1), 2))
    child = [None] * len(parent1)
    child[start:stop] = parent1[start:stop]

    remaining = [gene for gene in parent2 if gene not in child]
    iterator = iter(remaining)
    child = [next(iterator) if gene is None else gene for gene in child]
    return child


def swap_mutation(route, mutation_rate):
    """Swap two destination positions with the configured probability."""
    mutated = route.copy()
    if len(mutated) >= 2 and random.random() < mutation_rate:
        first, second = random.sample(range(len(mutated)), 2)
        mutated[first], mutated[second] = mutated[second], mutated[first]
    return mutated


def _objective_value(edge_row, objective):
    return float(edge_row["price_yuan"] if objective == "cost" else edge_row["duration_s"])


def run_genetic_algorithm(start_uid, selected_uids, nodes, edges, objective="time",
                          population_size=300, elite_size=4,
                          mutation_rate=0.20, generations=1000, seed=42):
    """
    Find a closed route:
        start -> each selected destination exactly once -> start.

    The selected edge mode for each leg is the cheapest option for cost mode,
    or the fastest option for time mode.
    """
    start_uid = str(start_uid)
    selected_uids = list(dict.fromkeys(map(str, selected_uids)))
    if start_uid in selected_uids:
        selected_uids.remove(start_uid)
    if not selected_uids:
        raise ValueError("没有可用于路线规划的目的地。")
    if population_size < 2 or not 1 <= elite_size < population_size:
        raise ValueError("GA 参数错误：elite_size 必须小于 population_size。")

    all_uids = [start_uid] + selected_uids
    best_edges = build_objective_edges(edges, all_uids, objective)

    # Create objective matrix; index 0 is the fixed start.
    index = {uid: i for i, uid in enumerate(all_uids)}
    n = len(all_uids)
    matrix = np.full((n, n), np.inf, dtype=float)

    for (from_uid, to_uid), row in best_edges.iterrows():
        matrix[index[from_uid], index[to_uid]] = _objective_value(row, objective)

    missing = []
    for i in range(n):
        for j in range(n):
            if i != j and not np.isfinite(matrix[i, j]):
                missing.append((all_uids[i], all_uids[j]))
    if missing:
        examples = ", ".join(f"{a} -> {b}" for a, b in missing[:5])
        raise ValueError(
            f"edges.csv 缺少 {len(missing)} 条必要的有向路线边，无法完成闭环规划。"
            f"示例：{examples}"
        )

    genes = list(range(1, n))
    expected_genes = set(genes)

    def is_valid(route):
        return len(route) == len(genes) and set(route) == expected_genes

    def closed_tour(route):
        return [0, *route, 0]

    def route_objective(route):
        tour = closed_tour(route)
        return float(sum(matrix[a, b] for a, b in zip(tour, tour[1:])))

    def parent_probabilities(population, objective_values):
        # Same inverse-objective roulette principle as the supplied TSP file.
        fitness = 1.0 / np.maximum(objective_values, 1e-12)
        total = fitness.sum()
        if not np.isfinite(total) or total <= 0:
            return np.full(len(population), 1.0 / len(population))
        return fitness / total

    def evolve(population):
        values = np.array([route_objective(route) for route in population])
        ranked = np.argsort(values)
        next_generation = [population[i].copy() for i in ranked[:elite_size]]

        probabilities = parent_probabilities(population, values)
        child_count = population_size - elite_size
        parent_pairs = np.random.choice(
            len(population), size=(child_count, 2), p=probabilities
        )

        for first, second in parent_pairs:
            child = order_preserving_crossover(
                population[int(first)], population[int(second)]
            )
            child = swap_mutation(child, mutation_rate)
            if not is_valid(child):
                raise RuntimeError("遗传算法生成了无效染色体。")
            next_generation.append(child)

        return next_generation

    random.seed(seed)
    np.random.seed(seed)

    population = [random.sample(genes, len(genes)) for _ in range(population_size)]
    best_route = min(population, key=route_objective).copy()
    best_value = route_objective(best_route)
    history = [best_value]

    for _ in range(int(generations)):
        population = evolve(population)
        generation_best = min(population, key=route_objective)
        generation_value = route_objective(generation_best)

        if generation_value < best_value:
            best_route = generation_best.copy()
            best_value = generation_value

        history.append(best_value)

    tour_indices = closed_tour(best_route)
    route_uids = [all_uids[i] for i in tour_indices]

    # Resolve selected transport options and report leg details.
    legs = []
    for from_uid, to_uid in zip(route_uids, route_uids[1:]):
        row = best_edges.loc[(from_uid, to_uid)]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        legs.append({
            "from_uid": from_uid,
            "from_name": str(row["from_name"]),
            "to_uid": to_uid,
            "to_name": str(row["to_name"]),
            "mode": str(row["mode"]),
            "distance_m": float(row["distance_m"]),
            "duration_s": float(row["duration_s"]),
            "price_yuan": float(row["price_yuan"]),
            "price_type": str(row["price_type"]),
        })

    legs_df = pd.DataFrame(legs)
    total_cost = float(legs_df["price_yuan"].sum())
    total_time = float(legs_df["duration_s"].sum())

    node_names = nodes.drop_duplicates("uid").set_index("uid")["name"].to_dict()
    route_names = [node_names.get(uid, uid) for uid in route_uids]

    return {
        "optimal_route": route_uids,
        "route_names": route_names,
        "total_cost": total_cost,
        "total_time": total_time,
        "objective_value": best_value,
        "legs": legs_df,
        "history": history,
        "selected_edge_options": best_edges,
    }
