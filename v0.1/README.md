# Model-Driven Evolutionary Search for Timeline-Based Planning

**Prototype v0.1 — SATELLITE_SIMPLE, single-timeline feasibility**

This prototype investigates whether evolutionary search can synthesize globally consistent timeline-based plans by combining a model-driven genetic representation, locally feasible initialization, synchronization-aware fitness and constraint-preserving genetic operators. It is a first executable step toward the research approach described in `Evolutionary_Timeline_Planning_Research_Report.docx`.

## 1. Quick start

Requires **Python 3.10 or later**. No third-party dependencies, installation or external constraint solver are required.

Place the following files in the same directory:

| File | Purpose |
|---|---|
| `evolutionary_timeline_planner.py` | Planner and command-line interface |
| `test_evolutionary_timeline_planner.py` | Automated regression tests |
| `satellite_simple_v1.0.ddl` | Original reference planning domain (not parsed at runtime) |
| `example_timeline_plan.txt` | Recorded example output |
| `README.md` | Usage and methodological discussion |

From that directory, run:

```bash
python3 evolutionary_timeline_planner.py \
    --horizon 100 --science 3 --exact --initial Earth \
    --population 12 --seed 0
```

This asks for exactly three Science operations, starting in Earth, within a 100-unit horizon. The selected seed illustrates actual evolution rather than immediate success in the initial population.

For the default problem (at least three Science tokens, no forced initial value):

```bash
python3 evolutionary_timeline_planner.py
```

To inspect the complete fixed-length chromosome, including inactive genes:

```bash
python3 evolutionary_timeline_planner.py --science 3 --exact --initial Earth --show-chromosome
```

Run the regression tests:

```bash
python3 -m unittest -v test_evolutionary_timeline_planner.py
```

The planner exits with status 0 when a valid plan is found, and 1 when the search budget is exhausted without a valid plan. Invalid parameters or impossible local initialization may raise an exception. Budget exhaustion is not a proof of unsatisfiability.

## 2. Reduced planning model

The original DDL defines two components: `PointingMode.pm` and `Window.channel`. This experiment retains only PointingMode and the Science-to-Comm synchronization. Window is an external, uncontrollable timeline and is deliberately excluded, together with the Comm-to-Visible synchronization. The original DDL is unchanged; the reduced model is transcribed directly into Python.

| Value | Minimum duration | Maximum duration | Allowed successors |
|---|---:|---:|---|
| Earth | 1 | unbounded | Slewing, _Comm, _Maintenance |
| Slewing | 1 | 1 | Earth, Science |
| Science | 3 | 3 | Slewing |
| _Comm | 1 | 8 | Earth, _Maintenance |
| _Maintenance | 1 | 9 | Earth |

Retained synchronization:

```text
VALUE Science() {
    cd0 <!> PointingMode.pm._Comm();
    BEFORE [0, +INF] cd0;
}
```

For every Science token s, there must exist a Comm token c such that `end(s) <= start(c)`. The same communication can support multiple Science occurrences; no one-to-one matching is required. Every Science token, including any beyond the requested minimum, triggers the rule.

### Scope and assumptions

- Discrete integer time; positive token durations; complete, gap-free coverage of [0,H], represented as half-open token intervals [start,end).
- Scheduled plans, not flexible temporal networks. Adjacent tokens must respect the MEETS transitions; no successor beyond the horizon is required.
- Optional initial value; no separate final-state condition. The example explicitly chooses Earth as the initial value.
- Goal interpreted as a cardinality requirement over distinct Science tokens (at least N, or exactly N with `--exact`). No goal-specific time windows.
- All retained token durations are assigned by the planner; uncontrollability and execution uncertainty are not modeled.
- All constraints are hard. No optimization of communications, token counts, makespan or idle time.

Validity refers to this reduced model only, not the original full DDL domain.

## 3. Fixed-length genetic encoding

A gene is a pair `(value, duration)`; the inactive sentinel is `Gene(None, -1)`. A chromosome is an immutable tuple containing an active prefix followed by inactive padding. For a state variable i, the allocated capacity is `K_i = floor(H / min_duration_i)`. Here K = H = 100. The active count k can vary between individuals, but the allocated length remains fixed.

Example active prefix:

```text
(Earth,70), (Slewing,1), (Science,3), (Slewing,1),
(Science,3), (Slewing,1), (Science,3), (Slewing,1),
(Earth,12), (_Comm,5), (None,-1), ...
```

Start times need not be encoded: `start_j = sum(duration_l for l < j)` over active genes, and `end_j = start_j + duration_j`. Decoding therefore guarantees contiguity for positive durations. The selected duration is an actual scheduled duration, not a lower bound on a flexible token.

For multiple timelines, the intended extension is a fixed segment of K_i genes per state variable, with total chromosome length `sum(K_i)`. Reducing the number of active genes `sum(k_i)` is a possible future secondary objective; it is not used for selection in this version. Diversity in active token counts is desirable during initialization.

## 4. Model-driven initialization

`LocalGenerator` generates random paths through the state-transition graph. It chooses admissible values and durations and uses a memoized dynamic-programming feasibility check to ensure that the remaining interval can be filled exactly. Segment generation also supports predecessor and successor boundary constraints, enabling reuse during mutation.

The random generator varies duration sampling between short, uniform and long biases to encourage different token densities. This is not uniform sampling over the space of all feasible timelines.

Initialization guarantees local feasibility (value domain, transitions, durations, horizon coverage and optional initial condition). It does not inspect the Science count or the synchronization rule. Those are handled by fitness and evolutionary search.

## 5. Validation and fitness

`validate()` independently checks the candidate against the reduced model, returning a list of violations. `fitness()` returns the length of this list; smaller is better. The validator is independent of the construction operators, although it shares the hard-coded model and is not an external validation tool.

Conceptually, J = E_encoding + E_transition + E_duration + E_temporal + E_initial + E_sync + E_goal. A zero score means every implemented check passes. With locally feasible individuals, only synchronization and goal violations remain.

For n_S Science occurrences and a goal of N:

- Minimum-count goal: `E_goal = max(0, N - n_S)`.
- Exact-count goal: `E_goal = abs(N - n_S)`.
- Synchronization cost: one violation per Science token lacking a future Comm.

| Candidate (N=3, exact or minimum goal) | Goal cost | Sync cost | Total |
|---|---:|---:|---:|
| No Science | 3 | 0 | 3 |
| One Science, no future Comm | 2 | 1 | 3 |
| Two Science, both supported | 1 | 0 | 1 |
| Three Science, no future Comm | 0 | 3 | 3 |
| Three Science, two supported | 0 | 1 | 1 |
| Three Science, one shared future Comm | 0 | 0 | 0 |
| Three Science, three supporting Comm tokens | 0 | 0 | 0 |

The last two configurations are equally valid. Delaying communication may allow data aggregation, but lateness itself is not necessarily a desirable optimization criterion (e.g. data latency). A future objective could explicitly minimize the number of communications while preserving feasibility.

The current binary/count-based fitness cannot distinguish different degrees of temporal misalignment. Future graded fitness could include the temporal distance to satisfaction, missing-support penalties and joint evaluation of existential bindings for more complex synchronization rules.

## 6. Evolutionary operators

The solver performs generational evolution with tournament selection and elitism. It evaluates the entire population, terminates at the first generation containing a valid candidate, or produces offspring until the generation budget is exhausted.

```text
Model -> locally feasible population -> evaluate -> valid? -> return
                                           ^          |
                                           |          no
                                           +-- selection / crossover / mutation
```

### Selection

Tournament selection samples three candidates by default and selects the lowest-cost candidate. One elite is retained by default. Ties are not resolved using plan quality.

### Crossover

The operator splices a prefix from one parent and a suffix from the other at a shared internal temporal boundary. The transition across the cut must be allowed by the model. Consequently, the child's duration remains H and local feasibility is preserved. If there is no compatible cut, the first parent is returned unchanged. With multiple timelines, crossover must act on corresponding timeline segments rather than mixing unrelated state variables.

### Mutation

Two operators preserve local feasibility:

1. **Boundary shift:** redistribute the combined duration of two adjacent tokens while respecting both duration bounds. For example, `(Earth,20), (_Comm,5), (Earth,75)` can become `(Earth,17), (_Comm,8), (Earth,75)`.
2. **Subsequence replacement:** choose a random contiguous active segment and regenerate a locally feasible path of exactly the same total duration, respecting its external neighbors and any forced initial value. For example, `(Earth,20), (Slewing,1), (Earth,15)` can become `(Earth,12), (Slewing,1), (Science,3), (Slewing,1), (Earth,19)`; both cover 36 units.

When possible, boundary shift is attempted with probability 0.35 within mutation; otherwise the replacement operator is used (up to ten attempts). A mutation may leave the individual unchanged. Replacement implicitly supports insertion, deletion and value changes without changing allocated chromosome capacity. Neither operator explicitly targets Science or Comm violations yet.

## 7. Command-line parameters and Python API

| CLI argument | Default | Description |
|---|---|---|
| `--horizon` | 100 | Fixed temporal horizon |
| `--science` | 3 | Required Science count |
| `--exact` | off | Require exactly N instead of at least N |
| `--initial` | None | Optional initial model value |
| `--seed` | 7 | Random seed |
| `--population` | 24 | Population size (at least 3 with default tournament size) |
| `--generations` | 300 | Maximum number of evolutionary generations after initialization |
| `--show-chromosome` | off | Print all gene slots |

The Python API additionally exposes `crossover_rate=0.8`, `mutation_rate=0.85`, `tournament_size=3` and `elite_count=1` as keyword parameters to `solve()`.

```python
from evolutionary_timeline_planner import Problem, solve, decode, validate

problem = Problem(horizon=100, science_goal=3,
                  initial='Earth', exact_goal=True)
result = solve(problem, seed=0, population_size=12)
errors = validate(result.chromosome, problem)
if not errors:
    for token in decode(result.chromosome):
        print(token.value, token.start, token.end, token.duration)
else:
    print('No valid plan found:', errors)
```

Main components: `ValueSpec` and `MODEL` define the domain; `Gene` and `Chromosome` encode candidates; `Token` represents decoded intervals; `Problem` specifies the instance; `LocalGenerator` constructs feasible segments; `encode()`, `active()` and `decode()` implement representation conversion; `validate()` and `fitness()` evaluate solutions; `crossover()` and `mutate()` generate offspring; `solve()` returns a `Result` containing chromosome, generation, evaluation count and best-fitness history.

## 8. Reproducible example and preliminary results

For the quick-start command, the recorded output is:

```text
VALID PLAN
Seed: 0; generation: 3; evaluations: 48
Fitness: 0; active genes: 16/100; counts: {'Earth': 5, 'Slewing': 7, 'Science': 3, '_Comm': 1}
Best-fitness history: [2, 1, 1, 0]
  # Value            Start    End  Duration
  0 Earth                0     57        57
  1 Slewing             57     58         1
  2 Earth               58     66         8
  3 Slewing             66     67         1
  4 Science             67     70         3
  5 Slewing             70     71         1
  6 Science             71     74         3
  7 Slewing             74     75         1
  8 Earth               75     77         2
  9 Slewing             77     78         1
 10 Earth               78     79         1
 11 Slewing             79     80         1
 12 Science             80     83         3
 13 Slewing             83     84         1
 14 Earth               84     95        11
 15 _Comm               95    100         5
Science #4 -> _Comm #15
Science #6 -> _Comm #15
Science #12 -> _Comm #15
```

The best fitness progresses from 2 to 1 to 1 to 0 in three evolutionary generations (48 evaluations, including the initial population and reevaluated elites). Sixteen out of 100 genes are active. All three Science operations share the single communication at [95,100). This aggregation emerges without an explicit optimization objective; it is not guaranteed in other runs. Some Slewing operations could be unnecessary, and the plan is not certified optimal.

### Regression tests

The five tests verify shared communication, rejection of exclusively earlier communication, detection of invalid duration and transition, preservation of local feasibility by initialization/crossover/mutation, and successful search over multiple seeds.

The multi-seed test uses seeds 0–29, Earth as initial value, population 12 and a maximum of 300 generations:

| Goal interpretation | Successful runs | Tested runs |
|---|---:|---:|
| At least three Science | 30 | 30 |
| Exactly three Science | 30 | 30 |

The local-feasibility test checks 1,200 candidates (three seeds, 100 iterations and four candidates per iteration). These are regression checks on a small instance, not evidence of general scalability or superiority to other planning methods.

## 9. Research discussion and incremental roadmap

The key methodological hypothesis is that explicit domain knowledge can improve evolutionary search by constraining the representation, generation and variation of candidates rather than merely penalizing invalid plans. The current prototype demonstrates how local constraints can be preserved by construction while synchronization and goals remain search objectives.

### Next experiment: isolate the contribution of evolution

Compare model-driven random search, mutation-only evolution and full genetic search under identical fitness-evaluation budgets, across multiple seeds and increasingly demanding Science counts and horizons. These baseline variants are proposed experiments, not implemented benchmark modes in the present CLI. Record success rate, time to first solution, evaluations to solution, residual violations, diversity, active token count and wall-clock costs. Include initialization and local feasibility computation costs in timing. Report failures as censored/budget-limited runs rather than unsatisfiability.

### Dependency-aware fitness

With multiple state variables, derive a directed dependency graph from synchronization rules. A possible structural influence score is the number r_i of distinct other variables reachable from variable i, with weight `w_i = 1 + alpha * r_i / max(1,N-1)`, where N is the number of state variables. The direction of influence and attribution of violations spanning multiple variables must be defined explicitly; a trigger-to-support edge is one possible convention, not necessarily causal influence. Cycles can be analyzed using strongly connected components.

A future graded cost could be `J(C) = sum_e w(e) * (1 + lambda * delta(e))`, over violated constraints, where delta measures violation severity. Positive weights preserve the zero-cost validity condition. Structural influence is a search heuristic, not logical priority among hard constraints. Compare uniform, distance-aware, dependency-weighted and combined fitness in an ablation study. This is not implemented in the single-timeline example.

### Other planned extensions

- Generalize to multiple controllable timelines and arbitrary synchronization rules, including jointly bound existential tokens and disjunctions.
- Add a DDL parser and separate problem specification instead of hard-coding the satellite domain.
- Represent external timelines as fixed inputs and restore the Comm/Visible DURING rule; distinguish known external schedules from uncertain durations.
- Use structured violation records for conflict-driven mutations and repairs; preserve satisfied cross-timeline patterns through dependency-aware crossover.
- Explore hybrid genetic/temporal-solver encodings in which token sequences are evolved and timing is solved separately (STN for fixed conjunctive temporal constraints; additional combinatorial reasoning for unresolved support choices).
- Introduce secondary optimization only after feasibility: e.g. lexicographic minimization of violations, then communication count or active token count. With fixed full-horizon coverage, makespan is constant unless redefined.
- Compare against a conventional timeline planner on a common semantic fragment and review related evolutionary planning literature before claiming novelty.

### Current limitations

This is a specialized research prototype, not a general-purpose or complete planner. The DDL is not parsed; synchronizations and the goal are hard-coded; no external timeline, flexible temporal bounds, controllability reasoning, dependency weighting or optimality criterion is implemented. Large horizons may expose recursive DP depth and computational costs. A locally impossible problem may fail during initialization; a globally impossible problem may merely exhaust the budget. The preliminary results establish feasibility only for the tested reduced model and do not establish scientific novelty.

**Research question:** Can model-aware evolutionary search improve the effectiveness of synthesizing consistent timeline-based plans compared with model-driven random generation, and how does its performance change as structural dependencies and synchronization complexity increase?
