import random
import unittest
from dataclasses import replace
from evolutionary_timeline_planner import (
    Problem, Gene, EMPTY, LocalGenerator, crossover, mutate, visibility_mutation,
    encode, decode_plan, validate, solve, fitness)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.p = Problem(initial='Earth', exact_goal=True, visible=((15,20),(70,30)))
        self.genes = [Gene('Earth',1), Gene('Slewing',1), Gene('Science',3),
                      Gene('Slewing',1), Gene('Science',3), Gene('Slewing',1),
                      Gene('Science',3), Gene('Slewing',1), Gene('Earth',1),
                      Gene('_Comm',1), Gene('Earth',84)]

    def test_shared_communication_and_boundary(self):
        self.assertEqual(validate(encode(self.genes,self.p),self.p), [])

    def test_window_completion(self):
        c=encode(self.genes,self.p)
        self.assertEqual([(t.value,t.start,t.end) for t in decode_plan(c)['Window.channel']],
                         [('NotVisible',0,15),('_Visible',15,35),('NotVisible',35,70),('_Visible',70,100)])
        self.assertEqual(len(c.window),100)
        self.assertEqual(c.window[4:],(EMPTY,)*96)

    def test_invalid_input(self):
        for windows in [((0,19),),((0,81),),((-1,20),),((90,20),),((0,20),(20,20)),((0,30),(25,20))]:
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                Problem(visible=windows)

    def test_comm_outside_or_partial_overlap(self):
        for windows in [((17,20),),((0,20),)]:
            p=replace(self.p,visible=windows)
            genes=self.genes.copy()
            if windows[0][0]==0:
                genes[-2]=Gene('_Comm',6); genes[-1]=Gene('Earth',79)
            self.assertTrue(any(e.startswith('_Comm outside') for e in validate(encode(genes,p),p)))

    def test_exact_end_containment(self):
        p=replace(self.p,visible=((0,20),))
        genes=self.genes.copy(); genes[-2]=Gene('_Comm',5); genes[-1]=Gene('Earth',80)
        self.assertEqual(validate(encode(genes,p),p),[])

    def test_only_earlier_communication(self):
        p=replace(self.p,visible=((0,20),))
        genes=[Gene('Earth',1),Gene('_Comm',1),Gene('Earth',1),Gene('Slewing',1),Gene('Science',3),Gene('Slewing',1),Gene('Science',3),Gene('Slewing',1),Gene('Science',3),Gene('Slewing',1),Gene('Earth',84)]
        errors=validate(encode(genes,p),p)
        self.assertEqual(len(errors),3)
        self.assertTrue(all(e.startswith('Missing future') for e in errors))

    def test_invalid_transition_duration(self):
        errors=validate(encode([Gene('Earth',94),Gene('Science',2),Gene('_Comm',4)],self.p),self.p)
        self.assertTrue(any(e.startswith('Illegal transition') for e in errors))
        self.assertTrue(any(e.startswith('Duration violation') for e in errors))

    def test_tampering(self):
        c=encode(self.genes,self.p)
        bad=replace(c,window=(Gene('NotVisible',100),)+(EMPTY,)*99)
        self.assertIn('External Window invariant violated',validate(bad,self.p))
        rng=random.Random(0); g=LocalGenerator(self.p,rng)
        for op in [lambda: crossover(c,bad,self.p,rng),lambda: mutate(bad,g,rng),lambda: visibility_mutation(bad,g,rng)]:
            with self.assertRaises(ValueError): op()

    def test_operators_preserve_local_and_external(self):
        for seed in range(3):
            rng=random.Random(seed); g=LocalGenerator(self.p,rng)
            for _ in range(100):
                a,b=g.individual(),g.individual()
                for c in (a,b,crossover(a,b,self.p,rng),mutate(a,g,rng),visibility_mutation(a,g,rng)):
                    self.assertEqual(c.window,self.p.window_segment)
                    self.assertEqual([e for e in validate(c,self.p) if not e.startswith(('Missing future','Missing Science','Excess Science','_Comm outside'))],[])

    def test_empty_window(self):
        p=Problem(initial='Earth',science_goal=0,exact_goal=True)
        self.assertEqual(validate(encode([Gene('Earth',100)],p),p),[])
        self.assertEqual(decode_plan(encode([Gene('Earth',100)],p))['Window.channel'][0].value,'NotVisible')
        r=solve(replace(p,science_goal=3),max_generations=5)
        self.assertGreater(r.history[-1],0)

    def test_multiple_seeds(self):
        for windows in [((20,25),(70,30)),((40,20),),((0,20),),((80,20),)]:
            p=replace(self.p,visible=windows)
            for seed in range(10):
                with self.subTest(windows=windows,seed=seed):
                    r=solve(p,seed=seed,visibility_rate=.5)
                    self.assertEqual(fitness(r.chromosome,p),0)

if __name__=='__main__': unittest.main()
