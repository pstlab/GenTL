#!/usr/bin/env python3
"""Genetic timeline planner, v0.1. Python 3.10+, standard library only.

Reduced SATELLITE_SIMPLE model (satellite_simple_v1.0.ddl): PointingMode only.
Science BEFORE [0,+INF] _Comm. No Window, no Comm/Visible rule.
Discrete scheduled, gap-free timeline on [0,H]. Not a general DDL parser.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class ValueSpec:
    minimum: int
    maximum: int | None  # None = +INF
    successors: tuple[str, ...]


# Direct transcription of PointingModeType from the supplied DDL.
MODEL = {
    'Earth': ValueSpec(1, None, ('Slewing', '_Comm', '_Maintenance')),
    'Slewing': ValueSpec(1, 1, ('Earth', 'Science')),
    'Science': ValueSpec(3, 3, ('Slewing',)),
    '_Comm': ValueSpec(1, 8, ('Earth', '_Maintenance')),
    '_Maintenance': ValueSpec(1, 9, ('Earth',)),
}


@dataclass(frozen=True)
class Gene:
    value: str | None
    duration: int


EMPTY = Gene(None, -1)
Chromosome = tuple[Gene, ...]


@dataclass(frozen=True)
class Token:
    value: str
    start: int
    end: int

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Problem:
    horizon: int = 100
    science_goal: int = 3
    initial: str | None = None
    exact_goal: bool = False

    @property
    def slots(self) -> int:
        return self.horizon // min(v.minimum for v in MODEL.values())


def encode(genes: list[Gene] | tuple[Gene, ...], problem: Problem) -> Chromosome:
    """Fixed-length chromosome; only the active prefix is meaningful."""
    if len(genes) > problem.slots or any(g.value is None for g in genes):
        raise ValueError('Invalid active prefix')
    return tuple(genes) + (EMPTY,) * (problem.slots - len(genes))


def active(chromosome: Chromosome) -> list[Gene]:
    return [g for g in chromosome if g.value is not None]


def decode(chromosome: Chromosome) -> list[Token]:
    """Start/end times are derived, not independently evolved."""
    t, tokens = 0, []
    for gene in active(chromosome):
        tokens.append(Token(gene.value, t, t + gene.duration))
        t += gene.duration
    return tokens


def validate(chromosome: Chromosome, problem: Problem) -> list[str]:
    """Exact validator independent of initialization and genetic operators.

    All violations are hard. No optimization objective is used here.
    A zero-length list certifies validity for the reduced scheduled model.
    """
    errors = []
    if len(chromosome) != problem.slots:
        errors.append('Wrong chromosome length')
    padding = False
    for i, g in enumerate(chromosome):
        if g.value is None:
            padding = True
            if g != EMPTY:
                errors.append(f'Invalid padding at slot {i}')
        elif padding:
            errors.append(f'Active gene after padding at slot {i}')
    tokens = decode(chromosome)
    if not tokens:
        errors.append('Empty timeline')
    if problem.initial and (not tokens or tokens[0].value != problem.initial):
        errors.append('Initial value not satisfied')
    if not tokens or tokens[-1].end != problem.horizon:
        errors.append('Horizon not covered exactly')
    for i, token in enumerate(tokens):
        spec = MODEL.get(token.value)
        if spec is None:
            errors.append(f'Unknown value at token {i}')
            continue
        if token.duration < spec.minimum or (spec.maximum is not None and token.duration > spec.maximum):
            errors.append(f'Duration violation at token {i}')
        if not (0 <= token.start < token.end <= problem.horizon):
            errors.append(f'Temporal bounds violation at token {i}')
        if i + 1 < len(tokens):
            nxt = tokens[i + 1]
            if nxt.value not in spec.successors:
                errors.append(f'Illegal transition {token.value} -> {nxt.value} at token {i}')
            if token.end != nxt.start:
                errors.append(f'Non-contiguous tokens at {i}')
    science = [t for t in tokens if t.value == 'Science']
    comm = [t for t in tokens if t.value == '_Comm']
    # Each Science trigger can reuse the same supporting Comm token.
    for s in science:
        if not any(s.end <= c.start for c in comm):
            errors.append(f'Missing future _Comm for Science [{s.start},{s.end})')
    deficit = max(0, problem.science_goal - len(science))
    surplus = max(0, len(science) - problem.science_goal) if problem.exact_goal else 0
    errors.extend(['Missing Science goal occurrence'] * deficit)
    errors.extend(['Excess Science occurrence'] * surplus)
    return errors


def fitness(chromosome: Chromosome, problem: Problem) -> int:
    """Minimize number of hard violations. Zero iff valid."""
    return len(validate(chromosome, problem))


class LocalGenerator:
    """Random walk with feasibility look-ahead on the local state graph.

    A cached DP answers whether a segment of exactly 'remaining' time
    can be filled between its predecessor and successor. It does NOT
    consider Science goals or synchronization. Evolution handles those.
    """
    def __init__(self, problem: Problem, rng: random.Random):
        self.problem, self.rng = problem, rng

        @lru_cache(maxsize=None)
        def feasible(remaining: int, previous: str | None, following: str | None,
                     forced_first: str | None) -> bool:
            if remaining == 0:
                return (forced_first is None and
                        (following is None or previous is None or following in MODEL[previous].successors))
            return any(feasible(remaining - d, v, following, None)
                       for v, d in self.options(remaining, previous, forced_first))
        self.feasible = feasible

    @staticmethod
    def options(remaining: int, previous: str | None, forced_first: str | None):
        values = MODEL.keys() if previous is None else MODEL[previous].successors
        for value in values:
            if forced_first is not None and value != forced_first:
                continue
            spec = MODEL[value]
            upper = min(remaining, spec.maximum if spec.maximum is not None else remaining)
            for duration in range(spec.minimum, upper + 1):
                yield value, duration

    def segment(self, remaining: int, previous: str | None = None,
                following: str | None = None, forced_first: str | None = None) -> list[Gene]:
        if not self.feasible(remaining, previous, following, forced_first):
            raise ValueError('No locally feasible segment')
        result = []
        # Randomize density: favor short, uniform, or long durations.
        density = self.rng.choice(('short', 'uniform', 'long'))
        while remaining:
            choices: dict[str, list[int]] = {}
            for v, d in self.options(remaining, previous, forced_first):
                if self.feasible(remaining - d, v, following, None):
                    choices.setdefault(v, []).append(d)
            value = self.rng.choice(list(choices))
            durations = choices[value]
            if density == 'short':
                duration = min(self.rng.choice(durations), self.rng.choice(durations))
            elif density == 'long':
                duration = max(self.rng.choice(durations), self.rng.choice(durations))
            else:
                duration = self.rng.choice(durations)
            result.append(Gene(value, duration))
            remaining -= duration
            previous, forced_first = value, None
        return result

    def individual(self) -> Chromosome:
        return encode(self.segment(self.problem.horizon, forced_first=self.problem.initial), self.problem)


def boundaries(genes: list[Gene]) -> dict[int, int]:
    """Map time boundary to number of genes preceding it."""
    result, t = {0: 0}, 0
    for i, g in enumerate(genes, 1):
        t += g.duration
        result[t] = i
    return result


def crossover(a: Chromosome, b: Chromosome, problem: Problem, rng: random.Random) -> Chromosome:
    """Splice the SAME timeline at a shared, compatible time boundary."""
    ga, gb = active(a), active(b)
    ba, bb = boundaries(ga), boundaries(gb)
    cuts = [(ba[t], bb[t]) for t in ba.keys() & bb.keys()
            if 0 < t < problem.horizon
            and gb[bb[t]].value in MODEL[ga[ba[t] - 1].value].successors]
    if not cuts:
        return a  # mutation still provides exploration
    i, j = rng.choice(sorted(cuts))
    return encode(ga[:i] + gb[j:], problem)


def duration_allowed(g: Gene, duration: int) -> bool:
    spec = MODEL[g.value]
    return duration >= spec.minimum and (spec.maximum is None or duration <= spec.maximum)


def mutate(chromosome: Chromosome, generator: LocalGenerator, rng: random.Random) -> Chromosome:
    """Two local-feasibility-preserving mutations; neither targets the goal.

    Boundary shift: change adjacent durations without changing their sum.
    Segment replacement: replace a random contiguous window by a new
    locally valid path of equal duration (may insert/delete/change tokens).
    """
    genes = active(chromosome)
    problem = generator.problem
    if len(genes) >= 2 and rng.random() < 0.35:
        pairs = list(range(len(genes) - 1))
        rng.shuffle(pairs)
        for i in pairs:
            a, b = genes[i:i+2]
            total = a.duration + b.duration
            options = [d for d in range(1, total) if d != a.duration
                       and duration_allowed(a, d) and duration_allowed(b, total-d)]
            if options:
                d = rng.choice(options)
                genes[i:i+2] = [Gene(a.value, d), Gene(b.value, total-d)]
                return encode(genes, problem)
    # A full replacement is possible, but usually only a local segment changes.
    for _ in range(10):
        i = rng.randrange(len(genes))
        j = rng.randint(i+1, len(genes))
        old = genes[i:j]
        new = generator.segment(sum(g.duration for g in old),
                                previous=genes[i-1].value if i else None,
                                following=genes[j].value if j < len(genes) else None,
                                forced_first=problem.initial if i == 0 else None)
        if new != old:
            return encode(genes[:i] + new + genes[j:], problem)
    return chromosome


@dataclass
class Result:
    chromosome: Chromosome
    generation: int
    evaluations: int
    history: list[int]


def solve(problem: Problem, *, seed: int = 7, population_size: int = 24,
          max_generations: int = 300, crossover_rate: float = 0.8,
          mutation_rate: float = 0.85, tournament_size: int = 3,
          elite_count: int = 1) -> Result:
    """Generational GA with tournament selection, elitism and random search.

    Stops at the FIRST valid plan. Exhausting the budget does not prove UNSAT.
    """
    if problem.horizon < 1 or problem.science_goal < 0 or problem.initial not in (None, *MODEL):
        raise ValueError('Invalid planning problem')
    if not (1 <= elite_count < population_size and 1 <= tournament_size <= population_size
            and max_generations >= 0 and 0 <= crossover_rate <= 1 and 0 <= mutation_rate <= 1):
        raise ValueError('Invalid GA parameters')
    rng = random.Random(seed)
    generator = LocalGenerator(problem, rng)
    population = [generator.individual() for _ in range(population_size)]
    evaluations, history = 0, []
    for generation in range(max_generations+1):
        scores = [fitness(c, problem) for c in population]
        evaluations += len(population)
        ranked = sorted(range(len(population)), key=scores.__getitem__)
        best = ranked[0]
        history.append(scores[best])
        if scores[best] == 0 or generation == max_generations:
            return Result(population[best], generation, evaluations, history)

        def select():
            candidates = rng.sample(range(len(population)), tournament_size)
            return population[min(candidates, key=scores.__getitem__)]

        offspring = [population[i] for i in ranked[:elite_count]]
        while len(offspring) < population_size:
            parent = select()
            child = crossover(parent, select(), problem, rng) if rng.random() < crossover_rate else parent
            if rng.random() < mutation_rate:
                child = mutate(child, generator, rng)
            offspring.append(child)
        population = offspring
    raise AssertionError('Unreachable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--science', type=int, default=3)
    parser.add_argument('--exact', action='store_true', help='Require exactly N Science tokens')
    parser.add_argument('--initial', choices=list(MODEL), default=None)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--population', type=int, default=24)
    parser.add_argument('--generations', type=int, default=300)
    parser.add_argument('--show-chromosome', action='store_true')
    args = parser.parse_args()
    problem = Problem(args.horizon, args.science, args.initial, args.exact)
    result = solve(problem, seed=args.seed, population_size=args.population, max_generations=args.generations)
    errors = validate(result.chromosome, problem)
    tokens = decode(result.chromosome)
    print('VALID PLAN' if not errors else 'NO VALID PLAN FOUND WITHIN BUDGET')
    print(f'Seed: {args.seed}; generation: {result.generation}; evaluations: {result.evaluations}')
    print(f'Fitness: {len(errors)}; active genes: {len(tokens)}/{problem.slots}; counts: {dict(Counter(t.value for t in tokens))}')
    print(f'Best-fitness history: {result.history}')
    print(f"{'#':>3} {'Value':<15} {'Start':>6} {'End':>6} {'Duration':>9}")
    for i, t in enumerate(tokens):
        print(f'{i:3} {t.value:<15} {t.start:6} {t.end:6} {t.duration:9}')
    for i, t in enumerate(tokens):
        if t.value == 'Science':
            support = next((j for j, c in enumerate(tokens) if c.value == '_Comm' and t.end <= c.start), None)
            print(f'Science #{i} -> _Comm #{support}' if support is not None else f'Science #{i} -> missing support')
    if errors:
        print('Violations:', *errors, sep='\n- ')
    if args.show_chromosome:
        print('Chromosome:', [(g.value, g.duration) for g in result.chromosome])
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
