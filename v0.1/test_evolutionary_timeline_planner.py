"""Reproducible checks for the reduced SATELLITE_SIMPLE prototype."""
import random
import unittest
from evolutionary_timeline_planner import (
    Problem, Gene, LocalGenerator, crossover, mutate, encode, validate, solve, fitness
)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem(initial='Earth', exact_goal=True)

    def test_shared_communication(self):
        genes = [Gene('Earth', 1), Gene('Slewing', 1), Gene('Science', 3),
                 Gene('Slewing', 1), Gene('Science', 3), Gene('Slewing', 1),
                 Gene('Science', 3), Gene('Slewing', 1), Gene('Earth', 1),
                 Gene('_Comm', 1), Gene('Earth', 84)]
        self.assertEqual(validate(encode(genes, self.problem), self.problem), [])

    def test_only_earlier_communication(self):
        genes = [Gene('Earth', 1), Gene('_Comm', 1), Gene('Earth', 1),
                 Gene('Slewing', 1), Gene('Science', 3), Gene('Slewing', 1),
                 Gene('Science', 3), Gene('Slewing', 1), Gene('Science', 3),
                 Gene('Slewing', 1), Gene('Earth', 84)]
        errors = validate(encode(genes, self.problem), self.problem)
        self.assertEqual(len(errors), 3)
        self.assertTrue(all(e.startswith('Missing future') for e in errors))

    def test_invalid_transition_and_duration(self):
        genes = [Gene('Earth', 94), Gene('Science', 2), Gene('_Comm', 4)]
        errors = validate(encode(genes, self.problem), self.problem)
        self.assertTrue(any(e.startswith('Illegal transition') for e in errors))
        self.assertTrue(any(e.startswith('Duration violation') for e in errors))

    def test_local_feasibility_preservation(self):
        for seed in range(3):
            rng = random.Random(seed)
            generator = LocalGenerator(self.problem, rng)
            for _ in range(100):
                a, b = generator.individual(), generator.individual()
                for c in (a, b, crossover(a, b, self.problem, rng), mutate(a, generator, rng)):
                    errors = validate(c, self.problem)
                    local_errors = [e for e in errors if not e.startswith(
                        ('Missing future', 'Missing Science', 'Excess Science'))]
                    self.assertEqual(local_errors, [])

    def test_multiple_seeds(self):
        for exact in (False, True):
            p = Problem(initial='Earth', exact_goal=exact)
            for seed in range(30):
                with self.subTest(exact=exact, seed=seed):
                    result = solve(p, seed=seed, population_size=12)
                    self.assertEqual(fitness(result.chromosome, p), 0)


if __name__ == '__main__':
    unittest.main()
