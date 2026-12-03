"""Reader for the parameterless singleton-state-variable DDL fragment."""
import re
from pathlib import Path

from .model import Bounds, Domain, Ref, Relation, Rule, StateVariable, Support, Value


LEXER = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/|\s+|<!>|<\?>|\+INF|"
                   r"-?\d+|[A-Za-z_]\w*|[{}()\[\],.;:=]|.")


class Reader:
    def __init__(self, source):
        self.tokens = iter(match.group() for match in LEXER.finditer(source)
                           if not match.group().isspace() and
                           not match.group().startswith(("//", "/*")))
        self.current = next(self.tokens, None)

    def take(self, expected=None, pattern=r".+"):
        token = self.current
        if token is None or (token != expected if expected is not None
                             else not re.fullmatch(pattern, token)):
            raise ValueError(f"Expected {expected or pattern}, got {token!r}")
        self.current = next(self.tokens, None)
        return token

    def accept(self, expected):
        if self.current == expected:
            self.take(expected)
            return True
        return False

    def name(self):
        return self.take(pattern=r"[A-Za-z_]\w*")

    def value(self):
        value = self.name()
        self.take("(")
        self.take(")")
        return value

    def timeline(self):
        component = self.name()
        self.take(".")
        return f"{component}.{self.name()}"

    def bounds(self):
        self.take("[")
        lower = int(self.take(pattern=r"-?\d+"))
        self.take(",")
        upper = self.take(pattern=r"-?\d+|\+INF")
        self.take("]")
        return Bounds(lower, None if upper == "+INF" else int(upper))

    def state_type(self):
        self.take("SingletonStateVariable")
        name = self.name()
        self.take("(")
        declared = [self.value()]
        while self.accept(","):
            declared.append(self.value())
        self.take(")")
        self.take("{")
        values = {}
        while not self.accept("}"):
            self.take("VALUE")
            value = self.value()
            duration = self.bounds()
            self.take("MEETS")
            self.take("{")
            successors = []
            while not self.accept("}"):
                successors.append(self.value())
                self.take(";")
            if value in values:
                raise ValueError(f"Duplicate value {value}")
            values[value] = Value(duration, tuple(successors))
        if set(declared) != values.keys() or len(declared) != len(values):
            raise ValueError(f"Mismatched value declarations for {name}")
        return name, {value: values[value] for value in declared}

    def component(self):
        name = self.name()
        self.take("{")
        self.take("FLEXIBLE")
        timeline = self.name()
        self.take("(")
        self.take("primitive")
        self.take(")")
        self.take("}")
        self.take(":")
        kind = self.name()
        self.take(";")
        return f"{name}.{timeline}", kind

    def synchronization(self):
        timeline = self.timeline()
        self.take("{")
        while not self.accept("}"):
            self.take("VALUE")
            trigger = Ref(timeline, self.value())
            self.take("{")
            refs, relations = {}, {}
            while not self.accept("}"):
                label = self.name()
                if self.current in ("<!>", "<?>"):
                    self.take()
                    target = self.timeline()
                    self.take(".")
                    if label in refs:
                        raise ValueError(f"Duplicate support alias {label}")
                    refs[label] = Ref(target, self.value())
                else:
                    if label not in ("BEFORE", "AFTER", "DURING", "CONTAINS"):
                        raise ValueError(f"Unsupported DDL relation or statement {label}")
                    bounds = [self.bounds()]
                    if label in ("DURING", "CONTAINS"):
                        bounds.append(self.bounds())
                    alias = self.name()
                    relations.setdefault(alias, []).append(Relation(label, tuple(bounds)))
                self.take(";")
            if relations.keys() - refs.keys():
                raise ValueError("Relation refers to an undeclared support alias")
            yield Rule(trigger, tuple(Support(ref, tuple(relations.get(alias, ())))
                                      for alias, ref in refs.items()))

    def domain(self):
        self.take("DOMAIN")
        self.name()
        self.take("{")
        self.take("TEMPORAL_MODULE")
        self.name()
        self.take("=")
        interval = self.bounds()
        self.take(",")
        self.take(pattern=r"\d+")
        self.take(";")
        if interval.minimum != 0 or not interval.maximum:
            raise ValueError("Expected finite zero-based planning horizon")
        types, components, rules = {}, {}, []
        while not self.accept("}"):
            keyword = self.take(pattern=r"COMP_TYPE|COMPONENT|SYNCHRONIZE")
            if keyword == "COMP_TYPE":
                name, values = self.state_type()
                if name in types:
                    raise ValueError(f"Duplicate component type {name}")
                types[name] = values
            elif keyword == "COMPONENT":
                name, kind = self.component()
                if name in components:
                    raise ValueError(f"Duplicate timeline {name}")
                components[name] = kind
            else:
                rules.extend(self.synchronization())
        if self.current is not None:
            raise ValueError(f"Unexpected trailing token {self.current!r}")
        if set(components.values()) - types.keys():
            raise ValueError("Component refers to an undeclared type")
        return Domain(interval.maximum,
                      tuple(StateVariable(name, types[kind]) for name, kind in components.items()),
                      tuple(rules))


def parse_ddl(source):
    return Reader(source).domain()


def load_ddl(path):
    return parse_ddl(Path(path).read_text(encoding="utf-8"))
