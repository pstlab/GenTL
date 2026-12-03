"""Regression tests for the root planner."""
import importlib.util
import sys
import unittest
from dataclasses import replace
from pathlib import Path

from gentl import (
    Bounds, Count, Domain, Gene, Problem, Ref, Relation, Rule, StateVariable,
    Support, Token, Value, decode_plan, load_ddl, solve, validate,
)

from gentl.__main__ import fixed_segment

ROOT = Path(__file__).resolve().parent


class PlannerTests(unittest.TestCase):
    def test_sparse_fixed_schedule(self):
        specification = {"gap_value": "Off", "intervals": [("On", 7, 2), ("On", 2, 1)]}
        self.assertEqual(fixed_segment("signal", specification, 10),
                         (Gene("Off", 2), Gene("On", 1), Gene("Off", 4),
                          Gene("On", 2), Gene("Off", 1)))
        for intervals in [[("On", 8, 3)], [("On", 1, 3), ("On", 2, 2)]]:
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                fixed_segment("signal", {"gap_value": "Off", "intervals": intervals}, 10)

    def test_satellite_matches_prototype(self):
        spec = importlib.util.spec_from_file_location(
            "gentl_prototype", ROOT / "v0.2/evolutionary_timeline_planner.py")
        prototype = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = prototype
        self.addCleanup(sys.modules.pop, spec.name)
        spec.loader.exec_module(prototype)
        domain = load_ddl(ROOT / "models/satellite_simple_v1.0.ddl")
        for windows, rate in [(((20, 25), (70, 30)), 0.0), (((0, 20),), 0.5)]:
            old_problem = prototype.Problem(initial="Earth", exact_goal=True, visible=windows)
            fixed = tuple(Gene(gene.value, gene.duration)
                          for gene in prototype.active(old_problem.window_segment))
            problem = Problem(domain, initial={"PointingMode.pm": "Earth"},
                              fixed={"Window.channel": fixed},
                              goals=(Count(Ref("PointingMode.pm", "Science"), Bounds(3, 3)),))
            for seed in range(10):
                with self.subTest(windows=windows, seed=seed):
                    old = prototype.solve(old_problem, seed=seed, visibility_rate=rate)
                    new = solve(problem, seed=seed, guided_rate=rate)
                    self.assertTrue(new.valid)
                    self.assertEqual(validate(new.chromosome, problem), [])
                    self.assertEqual((new.generation, new.evaluations, new.history),
                                     (old.generation, old.evaluations, tuple(old.history)))
                    expected = prototype.decode_plan(old.chromosome)
                    actual = decode_plan(new.chromosome, problem)
                    self.assertEqual(
                        {name: [(t.value, t.start, t.end) for t in ts] for name, ts in expected.items()},
                        {name: [(t.value, t.start, t.end) for t in ts] for name, ts in actual.items()},
                    )

    def test_multiple_controllable_timelines_and_hooks(self):
        values = {"Idle": Value(Bounds(1, 1), ("Run",)),
                  "Run": Value(Bounds(1, 1), ("Idle",))}
        variables = (StateVariable("machine", values),
                     StateVariable("power", values),
                     StateVariable("signal", {"On": Value(Bounds(2, 2), (), False)}, False))
        rules = (
            Rule(Ref("machine", "Run"),
                 (Support(Ref("power", "Run"), (Relation("EQUALS", (Bounds(0, 0),) * 2),)),
                  Support(Ref("signal", "On"), (Relation("DURING", (Bounds(0),) * 2),)))),
        )
        problem = Problem(Domain(2, variables, rules), fixed={"signal": (Gene("On", 2),)})
        active = (Gene("Idle", 1), Gene("Run", 1))
        reverse = active[::-1]
        bad = (active, reverse, problem.fixed["signal"])
        good = (active, active, problem.fixed["signal"])
        self.assertEqual(len(validate(bad, problem)), 1)
        self.assertEqual(validate(good, problem), [])
        result = solve(problem, population_size=2, tournament_size=1, max_generations=1,
                       crossover_rate=1, mutation_rate=1, initialize=lambda ops: bad,
                       score=lambda candidate, model: -1,
                       crossover=lambda a, b, ops: b,
                       mutate=lambda candidate, ops: good)
        self.assertTrue(result.valid)
        self.assertEqual(result.generation, 1)
        self.assertEqual(result.chromosome, good)
        self.assertTrue(validate(good[:2] + ((Gene("On", 1),),), problem))
        with self.assertRaises(ValueError):
            replace(problem, fixed={})

    def test_fixed_value_on_evolved_timeline(self):
        domain = Domain(7, (StateVariable("machine", {
            "Ready": Value(Bounds(1, 3), ("Event", "Run")),
            "Run": Value(Bounds(1, 3), ("Ready", "Event")),
            "Event": Value(Bounds(1, 1), ("Ready", "Run"), False),
        }),))
        anchor = Token("Event", 3, 4)
        problem = Problem(domain, anchors={"machine": (anchor,)})
        result = solve(problem, seed=3, max_generations=20, stop=lambda *args: False)
        self.assertEqual(result.generation, 20)
        self.assertEqual(validate(result.chromosome, problem), [])
        self.assertEqual([token for token in decode_plan(result.chromosome, problem)["machine"]
                          if token.value == "Event"], [anchor])


if __name__ == "__main__":
    unittest.main()
