# Evolutionary Timeline Planning — v0.2

Research prototype for the supplied `satellite_simple_v1.0.ddl`. Python 3.10+; standard library only.

## Quick start

```bash
python3 evolutionary_timeline_planner.py --horizon 100 --science 3 --exact --initial Earth --visible 20 25 --visible 70 30 --population 24 --seed 0
python3 -m unittest -v
```

Each `--visible START DURATION` specifies an external token, not an end time. Repeat the flag for multiple windows. Without windows, Window is entirely NotVisible. Use `--show-chromosome` to print both padded segments. Exit status 0 means a valid plan was found; 1 means the search budget was exhausted without a valid plan. Invalid command-line visibility inputs are rejected.

## Model and semantics

The model is directly transcribed from the supplied DDL, not parsed dynamically. Time is integer and both timelines cover [0,H) exactly. Default H=100; changing H creates a variant of the original DDL problem. Initial PointingMode is optional; the example fixes Earth. The goal counts distinct Science occurrences, at least N by default or exactly N with `--exact`.

| PointingMode value | Duration | Successors |
|---|---|---|
| Earth | 1..infinity | Slewing, _Comm, _Maintenance |
| Slewing | 1 | Earth, Science |
| Science | 3 | Slewing |
| _Comm | 1..8 | Earth, _Maintenance |
| _Maintenance | 1..9 | Earth |

Window alternates `_Visible` (20..80) and `NotVisible` (1..infinity). Visibility inputs are sorted, checked for integer times, valid duration and horizon bounds, and rejected if overlapping or adjacent (the model requires a positive NotVisible gap). Missing intervals are filled with NotVisible. Inputs are never merged, clipped, shifted or shortened.

Every Science requires a later _Comm (end(Science) <= start(Comm)). Every _Comm requires one _Visible token with start(Visible) <= start(Comm) and end(Comm) <= end(Visible). The DDL DURING bounds include zero, so coincident endpoints are permitted. Partial overlap is insufficient. Multiple Science tokens may share a communication. Every communication must be visible even if it is not supporting any Science.

This prototype validates fully scheduled plans. It does not implement flexible temporal networks, dynamic controllability, uncertainty in durations, or a general DDL interpreter.

## Encoding and external invariance

A frozen `Chromosome` contains two immutable tuples, `pointing` and `window`. Each has H slots (minimum duration is one for both variables). A gene is the frozen pair `(value, duration)`; inactive suffix slots use `(None,-1)`. Start/end times are cumulative durations of active genes. The complete genome therefore has 2H allocated slots and a variable number of active tokens. `decode_plan` returns both named timelines. `decode` alone retains its old PointingMode behavior when passed a chromosome.

The Window segment is constructed once per immutable Problem, shared by individuals, and not an evolutionary decision. All constructors/operators use the canonical external segment. Crossover and both mutations reject parents with an altered external segment. The validator also rejects any mismatch, even if the altered timeline would independently satisfy the model. This implements the general principle that external timelines are immutable inputs to the search, although the implementation is currently specialized to these two components.

Example: windows (20,25) and (70,30) produce NotVisible [0,20), _Visible [20,45), NotVisible [45,70), _Visible [70,100), followed by 96 empty genes.

## Evolution and fitness

The generator uses a model-driven random walk and memoized feasibility look-ahead to cover the horizon while respecting local transitions and duration bounds. It does not target Science goals or visibility. Tournament selection and elitism guide the search. Crossover splices compatible PointingMode prefixes and suffixes at a common time boundary. Mutation shifts adjacent token boundaries or replaces a subsequence with a locally feasible equal-duration path. The external segment is never evolved.

Fitness is the number of hard validation errors: encoding, horizon, initial state, local transitions and durations, missing or surplus Science goals, Science without a future _Comm, _Comm without containing _Visible, and an external invariant mismatch. Zero is necessary and sufficient for validity under the implemented scheduled semantics. A Science supported by a nonvisible Comm is still counted as satisfying BEFORE, but the Comm independently violates DURING, so such a plan cannot have zero fitness. No active-token or communication minimization is implemented.

## Optional visibility-guided mutation

```bash
python3 evolutionary_timeline_planner.py --visible 0 20 --science 3 --exact --initial Earth --visibility-rate 0.5 --seed 0
```

The default `--visibility-rate 0` preserves the baseline search. A positive value chooses the guided operator with that probability conditional on mutation. It samples a legal Comm interval inside a fixed Visible token, preserves a compatible prefix where possible, and generates a locally feasible bridge and suffix. It does not force any Science count or guarantee global consistency; other communications may still violate visibility. The same validator is used in both variants. This is a separate experimental factor, not a change to the problem semantics.

## Python API

```python
from evolutionary_timeline_planner import Problem, solve, decode_plan, validate
p = Problem(horizon=100, science_goal=3, initial='Earth', exact_goal=True,
            visible=((20,25),(70,30)))
r = solve(p, seed=0, population_size=24, visibility_rate=0.0)
assert not validate(r.chromosome, p)
for name, tokens in decode_plan(r.chromosome).items():
    print(name, tokens)
```

CLI defaults: horizon 100, science 3, initial unspecified, exact false, seed 7, population 24, generations 300, visibility-rate 0. API additionally exposes crossover_rate=.8, mutation_rate=.85, tournament_size=3, elite_count=1.

## Preliminary results

For the quick-start command, the baseline reached zero fitness at generation 3 after 96 evaluations. See `example_timeline_plan.txt` for both timelines and supporting token indices. Three Science share a valid Comm; a second redundant Comm is also present, as expected without optimization.

Exploratory runs: 10 seeds (0..9), exact three Science, initial Earth, H=100, population 24, maximum 300 generations:

| Visible inputs (start,duration) | Baseline successes | Guided (.5) successes | Maximum guided generation |
|---|---:|---:|---:|
| (20,25), (70,30) | 10/10 | 10/10 | 4 |
| (40,20) | 6/10 | 10/10 | 9 |
| (0,20) | 0/10 | 10/10 | 181 |
| (80,20) | 10/10 | 10/10 | 3 |

These are exploratory results, not evidence of general superiority. The automated suite tests input validation, exact containment boundaries, partial overlap rejection, shared Comm support, earlier-only Comm rejection, external tampering, empty visibility, local constraints, 1,500 operator/individual checks and 40 guided runs. See `test_results.txt`.

## Research roadmap

Compare random search, mutation-only evolution and full genetic search at equal evaluation/time budgets. Separately ablate visibility-guided mutation and measure success, time to first solution, evaluations and diversity. Introduce distance-to-satisfaction penalties and model-derived dependency weights. External Window is a fixed source of temporal constraints, not a target for repair: conflicts must be resolved on the controllable side. Generalize the two-segment design to arbitrary state variables and generic synchronization rules, then compare direct encoding with hybrid temporal solving. Consider communication count and active-token count as secondary objectives only after feasibility. A late communication is not by itself proof of optimality. Search failure is not an UNSAT certificate.
