"""Equal-budget kernel search algorithms: Random, greedy Local Tuning, and USPEX-style."""

from __future__ import annotations

from dataclasses import dataclass, replace
import random

from search.evaluator import BudgetedEvaluator, EvalResult
from search.genome import (
    PIPELINE_MODES,
    Genome,
    crossover_genome,
    genome_distance,
    local_relaxation_neighbors,
    mutate_genome,
    sample_random_genome,
)


def default_start_genome(allowed_pipelines: tuple[str, ...] = PIPELINE_MODES) -> Genome:
    """Return the common starting genome (T_ref) strictly inside allowed_pipelines."""
    pool = allowed_pipelines or PIPELINE_MODES
    base = Genome.baseline()
    if base.pipeline_mode in pool:
        return base
    return replace(base, pipeline_mode=pool[0])


def _evaluate_start(
    evaluator: BudgetedEvaluator, allowed_pipelines: tuple[str, ...]
) -> tuple[Individual, bool]:
    """Evaluate the common T_ref starting genome as the first billed evaluation."""
    start_g = default_start_genome(allowed_pipelines)
    res = evaluator.evaluate(start_g, is_relaxation=False)
    if res is not None and res.status == "ok" and res.elapsed_us is not None:
        return Individual(start_g, res), True
    fallback = EvalResult(start_g.key(), "", "rejected_error", "start_failed", None, None, False, 0.0, 0.0)
    return Individual(start_g, fallback), False


@dataclass(frozen=True)
class Individual:
    genome: Genome
    result: EvalResult

    @property
    def latency(self) -> float:
        return self.result.elapsed_us if self.result.elapsed_us is not None else float("inf")


@dataclass(frozen=True)
class SearchOutcome:
    method: str
    seed: int
    budget: int
    evals_used: int
    cache_hits: int
    baseline_us: float
    best_us: float
    best_gb_s: float
    speedup_pct: float
    best_genome: Genome


def _to_outcome(
    method: str, seed: int, evaluator: BudgetedEvaluator, best: Individual
) -> SearchOutcome:
    best_us = best.latency
    best_gb = best.result.gb_s or 0.0
    sp = (evaluator.baseline_us - best_us) / evaluator.baseline_us * 100.0
    return SearchOutcome(
        method=method,
        seed=seed,
        budget=evaluator.budget,
        evals_used=evaluator.evals_used,
        cache_hits=evaluator.cache_hits,
        baseline_us=evaluator.baseline_us,
        best_us=best_us,
        best_gb_s=best_gb,
        speedup_pct=sp,
        best_genome=best.genome,
    )


def run_random_search(
    evaluator: BudgetedEvaluator,
    rng: random.Random,
    *,
    baseline_res: EvalResult | None = None,
    allowed_pipelines: tuple[str, ...] = PIPELINE_MODES,
) -> SearchOutcome:
    """Uniform random search over the statically valid genome space under fixed budget."""
    del baseline_res
    pool = allowed_pipelines or PIPELINE_MODES
    best, _ = _evaluate_start(evaluator, pool)
    while evaluator.remaining > 0:
        cand = sample_random_genome(rng, allowed_pipelines=pool)
        res = evaluator.evaluate(cand, is_relaxation=False)
        if res is None:
            break
        if res.status == "ok" and res.elapsed_us is not None and res.elapsed_us < best.latency:
            best = Individual(cand, res)
    return _to_outcome("random", evaluator.seed, evaluator, best)


def run_local_search(
    evaluator: BudgetedEvaluator,
    rng: random.Random,
    *,
    baseline_res: EvalResult | None = None,
    allowed_pipelines: tuple[str, ...] = PIPELINE_MODES,
) -> SearchOutcome:
    """Greedy hill climbing with random restarts when a local neighborhood stalls."""
    del baseline_res
    pool = allowed_pipelines or PIPELINE_MODES
    global_best, start_ok = _evaluate_start(evaluator, pool)
    current = global_best
    if not start_ok and evaluator.remaining > 0:
        cand = sample_random_genome(rng, allowed_pipelines=pool)
        res = evaluator.evaluate(cand, is_relaxation=False)
        if res is not None and res.status == "ok" and res.elapsed_us is not None:
            current = Individual(cand, res)
            global_best = current
    while evaluator.remaining > 0:
        neighbors = local_relaxation_neighbors(current.genome, rng, max_neighbors=8)
        for _ in range(4):
            neighbors.append(mutate_genome(current.genome, rng, allowed_pipelines=pool))
        rng.shuffle(neighbors)

        improved = False
        for cand in neighbors:
            if evaluator.remaining <= 0:
                break
            res = evaluator.evaluate(cand, is_relaxation=False)
            if res is None:
                break
            if res.status == "ok" and res.elapsed_us is not None and res.elapsed_us < current.latency:
                current = Individual(cand, res)
                improved = True
                if current.latency < global_best.latency:
                    global_best = current
                break

        if not improved and evaluator.remaining > 0:
            # Random restart strictly within allowed_pipelines.
            restart_g = sample_random_genome(rng, allowed_pipelines=pool)
            res = evaluator.evaluate(restart_g, is_relaxation=False)
            if res is None:
                break
            if res.status == "ok" and res.elapsed_us is not None:
                current = Individual(restart_g, res)
                if current.latency < global_best.latency:
                    global_best = current
    return _to_outcome("local", evaluator.seed, evaluator, global_best)


def _relax_individual(
    ind: Individual,
    evaluator: BudgetedEvaluator,
    rng: random.Random,
    *,
    steps: int = 2,
) -> Individual:
    """Bounded greedy USPEX local relaxation billed strictly to evaluator budget."""
    cur = ind
    for _ in range(steps):
        if evaluator.remaining <= 0:
            break
        improved = False
        neighbors = local_relaxation_neighbors(cur.genome, rng, max_neighbors=4)
        for nb in neighbors:
            if evaluator.remaining <= 0:
                break
            res = evaluator.evaluate(nb, is_relaxation=True)
            if res is None:
                break
            if res.status == "ok" and res.elapsed_us is not None and res.elapsed_us < cur.latency:
                cur = Individual(nb, res)
                improved = True
                break
        if not improved:
            break
    return cur


def _niching_select(
    pool: list[Individual],
    target_k: int,
    min_distance: float,
) -> list[Individual]:
    """Select top-K individuals while preserving structural distance for diversity."""
    ranked = sorted(pool, key=lambda x: x.latency)
    chosen: list[Individual] = []
    for ind in ranked:
        if len(chosen) >= target_k:
            break
        if all(genome_distance(ind.genome, c.genome) >= min_distance for c in chosen):
            chosen.append(ind)
    for ind in ranked:
        if len(chosen) >= target_k:
            break
        if ind.genome.key() not in {c.genome.key() for c in chosen}:
            chosen.append(ind)
    return chosen


def run_uspex_search(
    evaluator: BudgetedEvaluator,
    rng: random.Random,
    *,
    baseline_res: EvalResult | None = None,
    allowed_pipelines: tuple[str, ...] = PIPELINE_MODES,
    pop_size: int = 8,
    elite_k: int = 2,
    relax_steps: int = 2,
    min_distance: float = 0.12,
) -> SearchOutcome:
    """USPEX-style search: diverse init, bounded relaxation, elitism, niching, DAG crossover."""
    del baseline_res
    pool = allowed_pipelines or PIPELINE_MODES
    start_ind, start_ok = _evaluate_start(evaluator, pool)
    population: list[Individual] = [start_ind] if start_ok else []
    best = start_ind

    # Stratified initial population covering allowed pipeline modes.
    idx = 1 if start_ok else 0
    while len(population) < pop_size and evaluator.remaining > 0:
        pm = pool[idx % len(pool)]
        idx += 1
        cand = sample_random_genome(rng, pipeline_mode=pm, allowed_pipelines=pool)
        res = evaluator.evaluate(cand, is_relaxation=False)
        if res is None:
            break
        if res.status == "ok" and res.elapsed_us is not None:
            ind = _relax_individual(Individual(cand, res), evaluator, rng, steps=relax_steps)
            population.append(ind)
            if ind.latency < best.latency:
                best = ind

    while evaluator.remaining > 0 and population:
        parents = _niching_select(population, max(2, min(pop_size // 2, len(population))), min_distance)
        elites = sorted(population, key=lambda x: x.latency)[:elite_k]
        next_gen: list[Individual] = list(elites)

        while len(next_gen) < pop_size and evaluator.remaining > 0:
            if len(parents) >= 2 and rng.random() < 0.45:
                p1, p2 = rng.sample(parents, 2)
                child = crossover_genome(p1.genome, p2.genome, rng)
                if rng.random() < 0.35:
                    child = mutate_genome(child, rng, allowed_pipelines=pool)
            else:
                p1 = min(rng.sample(parents, min(2, len(parents))), key=lambda x: x.latency)
                child = mutate_genome(p1.genome, rng, allowed_pipelines=pool)

            res = evaluator.evaluate(child, is_relaxation=False)
            if res is None:
                break
            if res.status == "ok" and res.elapsed_us is not None:
                relaxed = _relax_individual(Individual(child, res), evaluator, rng, steps=relax_steps)
                next_gen.append(relaxed)
                if relaxed.latency < best.latency:
                    best = relaxed

        # Keep structural diversity into next generation.
        population = _niching_select(population + next_gen, pop_size, min_distance)

    return _to_outcome("uspex", evaluator.seed, evaluator, best)
