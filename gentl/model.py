"""Immutable model and scheduled timeline representation."""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class Bounds:
    minimum: int
    maximum: int | None = None

    def __post_init__(self):
        if type(self.minimum) is not int or (self.maximum is not None and
                (type(self.maximum) is not int or self.maximum < self.minimum)):
            raise ValueError("Invalid bounds")

    def contains(self, value):
        return value >= self.minimum and (self.maximum is None or value <= self.maximum)


@dataclass(frozen=True)
class Value:
    duration: Bounds
    successors: tuple[str, ...]
    controllable: bool = True


@dataclass(frozen=True)
class StateVariable:
    name: str
    values: Mapping[str, Value]
    controllable: bool = True

    def __post_init__(self):
        values = dict(self.values)
        if not values or any(v.duration.minimum < 1 or set(v.successors) - values.keys()
                             for v in values.values()):
            raise ValueError(f"Invalid value definitions for {self.name}")
        object.__setattr__(self, "values", MappingProxyType(values))


@dataclass(frozen=True)
class Gene:
    value: str
    duration: int


@dataclass(frozen=True)
class Token:
    value: str
    start: int
    end: int

    @property
    def duration(self):
        return self.end - self.start


Segment = tuple[Gene, ...]
Chromosome = tuple[Segment, ...]


@dataclass(frozen=True)
class Ref:
    timeline: str
    value: str


@dataclass(frozen=True)
class Count:
    ref: Ref
    bounds: Bounds


# Each pair identifies the endpoints to subtract, in order.
RELATIONS = {
    "BEFORE": (("target.start", "source.end"),),
    "AFTER": (("source.start", "target.end"),),
    "DURING": (("source.start", "target.start"), ("target.end", "source.end")),
    "CONTAINS": (("target.start", "source.start"), ("source.end", "target.end")),
    "STARTS": (("source.start", "target.start"),),
    "ENDS": (("source.end", "target.end"),),
    "EQUALS": (("source.start", "target.start"), ("source.end", "target.end")),
    "MEETS": (("target.start", "source.end"),),
}


@dataclass(frozen=True)
class Relation:
    kind: str
    bounds: tuple[Bounds, ...]

    def __post_init__(self):
        if self.kind not in RELATIONS or len(self.bounds) != len(RELATIONS[self.kind]):
            raise ValueError(f"Unsupported relation or wrong number of bounds: {self.kind}")

    def matches(self, source, target):
        endpoints = {"source.start": source.start, "source.end": source.end,
                     "target.start": target.start, "target.end": target.end}
        return all(bound.contains(endpoints[left] - endpoints[right])
                   for bound, (left, right) in zip(self.bounds, RELATIONS[self.kind]))


@dataclass(frozen=True)
class Support:
    ref: Ref
    relations: tuple[Relation, ...]


@dataclass(frozen=True)
class Rule:
    trigger: Ref
    supports: tuple[Support, ...]


@dataclass(frozen=True)
class Domain:
    horizon: int
    variables: tuple[StateVariable, ...]
    rules: tuple[Rule, ...] = ()


def decode(segment):
    time = 0
    tokens = []
    for gene in segment:
        tokens.append(Token(gene.value, time, time + gene.duration))
        time += gene.duration
    return tuple(tokens)


def local_errors(variable, tokens, horizon, initial=None):
    if not tokens or tokens[-1].end != horizon:
        yield "horizon coverage"
    if initial is not None and (not tokens or tokens[0].value != initial):
        yield "initial value"
    for index, token in enumerate(tokens):
        spec = variable.values.get(token.value)
        if spec is None or type(token.duration) is not int or not spec.duration.contains(token.duration):
            yield f"invalid value or duration at token {index}"
        elif index + 1 < len(tokens) and tokens[index + 1].value not in spec.successors:
            yield f"illegal transition at token {index}"


@dataclass(frozen=True)
class Problem:
    domain: Domain
    initial: Mapping[str, str] = field(default_factory=dict)
    fixed: Mapping[str, Segment] = field(default_factory=dict)
    goals: tuple[Count, ...] = ()
    horizon: int | None = None
    anchors: Mapping[str, tuple[Token, ...]] = field(default_factory=dict)

    def __post_init__(self):
        horizon = self.domain.horizon if self.horizon is None else self.horizon
        variables = {variable.name: variable for variable in self.domain.variables}
        if type(horizon) is not int or horizon < 1 or len(variables) != len(self.domain.variables):
            raise ValueError("Expected positive horizon and unique timeline names")
        object.__setattr__(self, "horizon", horizon)
        for name, value in self.initial.items():
            if name not in variables or value not in variables[name].values:
                raise ValueError(f"Invalid initial value for {name}")
        fixed = {name: tuple(segment) for name, segment in self.fixed.items()}
        for name, segment in fixed.items():
            if name not in variables or tuple(local_errors(
                    variables[name], decode(segment), horizon, self.initial.get(name))):
                raise ValueError(f"Invalid fixed timeline {name}")
        for variable in variables.values():
            if not variable.controllable and variable.name not in fixed:
                raise ValueError(f"Missing schedule for {variable.name}")
        anchors = {}
        for name, tokens in self.anchors.items():
            if name not in variables or name in fixed:
                raise ValueError(f"Unknown or fixed anchor timeline {name}")
            ordered = tuple(sorted(tokens, key=lambda token: token.start))
            end = 0
            for token in ordered:
                spec = variables[name].values.get(token.value)
                if (spec is None or type(token.start) is not int or type(token.end) is not int
                        or not end <= token.start < token.end <= horizon
                        or not spec.duration.contains(token.duration)):
                    raise ValueError(f"Invalid anchor on {name}: {token}")
                end = token.end
            anchors[name] = ordered
        object.__setattr__(self, "anchors", MappingProxyType(anchors))
        refs = [goal.ref for goal in self.goals]
        for rule in self.domain.rules:
            refs.append(rule.trigger)
            refs.extend(support.ref for support in rule.supports)
        for ref in refs:
            if ref.timeline not in variables or ref.value not in variables[ref.timeline].values:
                raise ValueError(f"Unknown reference {ref}")
        object.__setattr__(self, "fixed", MappingProxyType(fixed))
        object.__setattr__(self, "initial", MappingProxyType(dict(self.initial)))


def decode_plan(chromosome, problem):
    return {variable.name: decode(segment)
            for variable, segment in zip(problem.domain.variables, chromosome)}


def validate(chromosome, problem):
    if len(chromosome) != len(problem.domain.variables):
        return ["Incorrect number of timelines"]
    plan = decode_plan(chromosome, problem)
    errors = []
    index = {}
    for variable, segment in zip(problem.domain.variables, chromosome):
        name = variable.name
        tokens = plan[name]
        if name in problem.fixed:
            if segment != problem.fixed[name]:
                errors.append(f"{name}: fixed schedule changed")
            tokens = decode(problem.fixed[name])
        else:
            anchors = problem.anchors.get(name, ())
            for anchor in anchors:
                if anchor not in tokens:
                    errors.append(f"{name}: fixed token changed at {anchor.start}")
            for token in tokens:
                spec = variable.values.get(token.value)
                if spec is not None and not spec.controllable and token not in anchors:
                    errors.append(f"{name}: unscheduled uncontrollable value {token.value}")
        errors.extend(f"{name}: {error}" for error in
                      local_errors(variable, tokens, problem.horizon, problem.initial.get(name)))
        for token in tokens:
            index.setdefault(Ref(name, token.value), []).append(token)
    for rule in problem.domain.rules:
        for trigger in index.get(rule.trigger, ()):
            if not all(any(target is not trigger and
                           all(relation.matches(trigger, target) for relation in support.relations)
                           for target in index.get(support.ref, ())) for support in rule.supports):
                errors.append(f"{rule.trigger} at {trigger.start}: missing synchronization support")
    for goal in problem.goals:
        count = len(index.get(goal.ref, ()))
        deficit = max(0, goal.bounds.minimum - count)
        surplus = 0 if goal.bounds.maximum is None else max(0, count - goal.bounds.maximum)
        errors.extend([f"{goal.ref}: count goal violation"] * (deficit + surplus))
    return errors


def fitness(chromosome, problem):
    return len(validate(chromosome, problem))
