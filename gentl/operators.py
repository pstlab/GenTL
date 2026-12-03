"""Locally feasible initialization and genetic operators."""
from __future__ import annotations

import random
from functools import lru_cache

from .model import Gene, StateVariable, Token, decode


class LocalGenerator:
    """Random walk with feasibility look-ahead on the local state graph.

    A cached DP answers whether a segment of exactly 'remaining' time
    can be filled between its predecessor and successor. It does NOT
    consider count goals or synchronization. Evolution handles those.
    """
    def __init__(self, variable: StateVariable, rng: random.Random):
        self.values, self.rng = variable.values, rng

        @lru_cache(maxsize=None)
        def feasible(remaining: int, previous: str | None, following: str | None,
                     forced_first: str | None) -> bool:
            if remaining == 0:
                return (forced_first is None and
                        (following is None or previous is None or following in self.values[previous].successors))
            return any(feasible(remaining - d, v, following, None)
                       for v, d in self.options(remaining, previous, forced_first))
        self.feasible = feasible

    def options(self, remaining: int, previous: str | None, forced_first: str | None):
        values = self.values.keys() if previous is None else self.values[previous].successors
        for value in values:
            if forced_first is not None and value != forced_first:
                continue
            spec = self.values[value]
            if not spec.controllable:
                continue
            upper = min(remaining, spec.duration.maximum if spec.duration.maximum is not None else remaining)
            for duration in range(spec.duration.minimum, upper + 1):
                yield value, duration

    def segment(self, remaining: int, previous: str | None = None,
                following: str | None = None, forced_first: str | None = None, density: str | None = None) -> list[Gene]:
        if not self.feasible(remaining, previous, following, forced_first):
            raise ValueError('No locally feasible segment')
        result = []
        # Randomize density: favor short, uniform, or long durations.
        density = density or self.rng.choice(('short', 'uniform', 'long'))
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

def boundaries(genes: list[Gene]) -> dict[int, int]:
    """Map time boundary to number of genes preceding it."""
    result, t = {0: 0}, 0
    for i, g in enumerate(genes, 1):
        t += g.duration
        result[t] = i
    return result


class Operators:
    def __init__(self, problem, rng):
        self.problem, self.rng = problem, rng
        self.variables = problem.domain.variables
        self.generators = {
            i: LocalGenerator(variable, rng)
            for i, variable in enumerate(self.variables) if variable.name not in problem.fixed
        }

    def individual(self):
        segments = []
        for i, variable in enumerate(self.variables):
            if i not in self.generators:
                segments.append(self.problem.fixed[variable.name])
                continue
            generator = self.generators[i]
            forced = self.problem.initial.get(variable.name)
            genes, previous, time = [], None, 0
            for token in self.problem.anchors.get(variable.name, ()):
                if token.start == time:
                    if forced not in (None, token.value) or not generator.feasible(
                            0, previous, token.value, None):
                        raise ValueError(f"Incompatible fixed token on {variable.name}: {token}")
                else:
                    genes.extend(generator.segment(token.start - time, previous, token.value, forced))
                genes.append(Gene(token.value, token.duration))
                time, previous, forced = token.end, token.value, None
            genes.extend(generator.segment(self.problem.horizon - time, previous, forced_first=forced)
                         if time < self.problem.horizon else ())
            segments.append(tuple(genes))
        return tuple(segments)

    def check_fixed(self, chromosome):
        if len(chromosome) != len(self.variables) or any(
                chromosome[i] != self.problem.fixed[variable.name]
                for i, variable in enumerate(self.variables) if i not in self.generators):
            raise ValueError("Incorrect chromosome shape or changed fixed timeline")

        for i in self.generators:
            anchors = self.problem.anchors.get(self.variables[i].name, ())
            if anchors and not self.anchors_preserved(chromosome[i], anchors):
                raise ValueError(f"Changed fixed token on {self.variables[i].name}")

    @staticmethod
    def anchors_preserved(segment, anchors):
        return set(anchors).issubset(decode(segment))

    def choose(self, indices):
        indices = tuple(indices)
        return indices[0] if len(indices) == 1 else self.rng.choice(indices)

    def crossover(self, first, second):
        self.check_fixed(first)
        self.check_fixed(second)
        if not self.generators:
            return first
        index = self.choose(self.generators)
        a, b = first[index], second[index]
        values = self.variables[index].values
        ba, bb = boundaries(a), boundaries(b)
        cuts = sorted((ba[t], bb[t]) for t in ba.keys() & bb.keys()
                      if 0 < t < self.problem.horizon
                      and b[bb[t]].value in values[a[ba[t] - 1].value].successors)
        if not cuts:
            return first
        i, j = self.rng.choice(cuts)
        return self.replace(first, index, a[:i] + b[j:])

    def replace(self, chromosome, index, segment):
        segment = tuple(segment)
        anchors = self.problem.anchors.get(self.variables[index].name, ())
        if anchors and not self.anchors_preserved(segment, anchors):
            return chromosome
        return chromosome[:index] + (segment,) + chromosome[index + 1:]

    def mutate(self, chromosome):
        self.check_fixed(chromosome)
        if not self.generators:
            return chromosome
        index = self.choose(self.generators)
        genes = chromosome[index]
        generator = self.generators[index]
        rng = self.rng
        values = generator.values
        if not genes:
            return chromosome
        if len(genes) >= 2 and rng.random() < 0.35:
            pairs = list(range(len(genes) - 1))
            rng.shuffle(pairs)
            for i in pairs:
                a, b = genes[i:i + 2]
                total = a.duration + b.duration
                choices = [d for d in range(1, total) if d != a.duration
                           and values[a.value].duration.contains(d)
                           and values[b.value].duration.contains(total - d)]
                if choices:
                    duration = rng.choice(choices)
                    shifted = (Gene(a.value, duration), Gene(b.value, total - duration))
                    return self.replace(chromosome, index, genes[:i] + shifted + genes[i + 2:])
        for _ in range(10):
            i = rng.randrange(len(genes))
            j = rng.randint(i + 1, len(genes))
            old = genes[i:j]
            length = sum(gene.duration for gene in old)
            previous = genes[i - 1].value if i else None
            following = genes[j].value if j < len(genes) else None
            forced = self.problem.initial.get(self.variables[index].name) if i == 0 else None
            if not generator.feasible(length, previous, following, forced):
                continue
            new = tuple(generator.segment(length, previous, following, forced))
            if new != old:
                return self.replace(chromosome, index, genes[:i] + new + genes[j:])
        return chromosome

    def guided_mutation(self, chromosome):
        """Place a controllable trigger inside known support for a DURING rule."""
        self.check_fixed(chromosome)
        indices = {self.variables[i].name: i for i in self.generators}
        choices = []
        for rule in self.problem.domain.rules:
            index = indices.get(rule.trigger.timeline)
            if index is None or not self.variables[index].values[rule.trigger.value].controllable:
                continue
            for support in rule.supports:
                if support.ref.timeline not in self.problem.fixed:
                    continue
                if any(relation.kind == "DURING" for relation in support.relations):
                    choices.extend((index, rule.trigger.value, token, support.relations)
                                   for token in decode(self.problem.fixed[support.ref.timeline])
                                   if token.value == support.ref.value)
        if not choices:
            return self.mutate(chromosome)
        index, value, target, relations = self.rng.choice(choices)
        generator = self.generators[index]
        bounds = generator.values[value].duration
        start = self.rng.randrange(target.start, target.end)
        upper = min(bounds.maximum or target.duration, target.end - start)
        if upper < bounds.minimum:
            return self.mutate(chromosome)
        duration = self.rng.randint(bounds.minimum, upper)
        trigger = Token(value, start, start + duration)
        remaining = self.problem.horizon - trigger.end
        if (not all(relation.matches(trigger, target) for relation in relations)
                or not generator.feasible(remaining, value, None, None)):
            return self.mutate(chromosome)
        genes = chromosome[index]
        cuts = [(time, i) for time, i in boundaries(genes).items() if time <= start]
        self.rng.shuffle(cuts)
        for time, i in cuts:
            previous = genes[i - 1].value if i else None
            initial = self.problem.initial.get(self.variables[index].name) if i == 0 else None
            if time == start:
                if initial not in (None, value) or not generator.feasible(0, previous, value, None):
                    continue
                bridge = []
            elif generator.feasible(start - time, previous, value, initial):
                bridge = generator.segment(start - time, previous, value, initial)
            else:
                continue
            suffix = generator.segment(remaining, value)
            return self.replace(chromosome, index, genes[:i] + tuple(bridge + [Gene(value, duration)] + suffix))
        return self.mutate(chromosome)
