"""Generational genetic search with injectable strategies."""
import random
from dataclasses import dataclass
from time import perf_counter

from .model import Chromosome, fitness, validate
from .operators import Operators


@dataclass(frozen=True)
class Result:
    chromosome: Chromosome
    generation: int
    evaluations: int
    history: tuple
    valid: bool


@dataclass(frozen=True)
class Generation:
    index: int
    scores: tuple
    valid: tuple
    evaluations: int
    distinct_candidates: int
    elapsed_seconds: float
    parents: tuple = ()
    operators: tuple = ()


def solve(problem, *, seed=7, population_size=24, max_generations=300,
          crossover_rate=0.8, mutation_rate=0.85, tournament_size=3,
          elite_count=1, guided_rate=0.0, score=fitness, initialize=None,
          crossover=None, mutate=None, select=None, stop=None, observer=None, trace_lineage=False):
    """Minimize score(candidate, problem); by default stop at the first valid plan.

    Operator hooks receive the candidate(s) followed by the shared Operators
    instance. Selection receives population, scores, and the seeded RNG.
    A custom stop receives candidate, score, and problem.
    """
    if not (0 <= elite_count < population_size and 1 <= tournament_size <= population_size
            and max_generations >= 0 and all(0 <= rate <= 1 for rate in
                                            (guided_rate, crossover_rate, mutation_rate))):
        raise ValueError("Invalid GA parameters")
    started = perf_counter()
    observer_seconds = 0.0
    rng = random.Random(seed)
    operators = Operators(problem, rng)
    population = [(initialize(operators) if initialize else operators.individual())
                  for _ in range(population_size)]
    history = []
    parents = ((),) * population_size
    operations = ("initialize",) * population_size
    best_valid = None
    best_valid_score = None
    for generation in range(max_generations + 1):
        for candidate in population:
            operators.check_fixed(candidate)
        scores = [score(candidate, problem) for candidate in population]
        ranked = sorted(range(population_size), key=scores.__getitem__)
        best = ranked[0]
        history.append(scores[best])
        validity = [value == 0 for value in scores] if score is fitness else [
            not validate(candidate, problem) for candidate in population
        ]
        evaluations = population_size * (generation + 1)
        if observer is not None:
            event = Generation(generation, tuple(scores), tuple(validity), evaluations,
                               len(set(population)), perf_counter() - started - observer_seconds,
                               parents if trace_lineage else (), operations if trace_lineage else ())
            observer_started = perf_counter()
            observer(event)
            observer_seconds += perf_counter() - observer_started
        for i in ranked:
            candidate, valid = population[i], validity[i]
            if valid and (best_valid is None or scores[i] < best_valid_score):
                best_valid, best_valid_score = candidate, scores[i]
            finished = stop(candidate, scores[i], problem) if stop else valid
            if finished:
                return Result(candidate, generation, evaluations, tuple(history), valid)
        if generation == max_generations:
            candidate = best_valid if best_valid is not None else population[best]
            return Result(candidate, generation, population_size * (generation + 1),
                          tuple(history), best_valid is not None)

        def parent():
            if select is not None:
                candidate = select(population, scores, rng)
                index = next((i for i, member in enumerate(population) if candidate is member), None) if trace_lineage else None
                return candidate, index
            tournament = rng.sample(range(population_size), tournament_size)
            index = min(tournament, key=scores.__getitem__)
            return population[index], index

        elites = ranked[:elite_count]
        offspring = [population[i] for i in elites]
        next_parents = [(i,) for i in elites] if trace_lineage else []
        next_operations = ["elite"] * len(elites) if trace_lineage else []
        while len(offspring) < population_size:
            child, first = parent()
            links = (first,)
            operation = "copy"
            if rng.random() < crossover_rate:
                other, second = parent()
                links = (first, second)
                operation = "crossover"
                child = crossover(child, other, operators) if crossover else operators.crossover(child, other)
            if rng.random() < mutation_rate:
                mutation = "mutation"
                if mutate:
                    child = mutate(child, operators)
                elif guided_rate and rng.random() < guided_rate:
                    child = operators.guided_mutation(child)
                    mutation = "guided mutation"
                else:
                    child = operators.mutate(child)
                operation += " + " + mutation
            offspring.append(child)
            if trace_lineage:
                next_parents.append(tuple(dict.fromkeys(i for i in links if i is not None)))
                next_operations.append(operation)
        if trace_lineage:
            parents, operations = tuple(next_parents), tuple(next_operations)
        population = offspring
