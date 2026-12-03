"""Run a DDL domain with a JSON planning instance."""
import argparse
import json
import platform
from hashlib import sha256
from pathlib import Path

from . import Bounds, Count, Gene, Problem, Ref, Token, decode_plan, load_ddl, solve, validate

from .reporting import RunReport
from .visualize import gantt_svg, lineage_html


def fixed_segment(name, specification, horizon):
    if not isinstance(specification, dict):
        return tuple(Gene(*gene) for gene in specification)
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Expected a positive integer horizon")
    gap_value = specification["gap_value"]
    intervals = []
    for value, start, duration in specification["intervals"]:
        if (type(start) is not int or type(duration) is not int
                or duration < 1 or not 0 <= start <= horizon - duration):
            raise ValueError(f"{name}: invalid interval [{value!r}, {start}, {duration}] for horizon {horizon}")
        intervals.append((value, start, duration))

    genes = []
    end = 0
    for value, start, duration in sorted(intervals, key=lambda interval: interval[1]):
        if start < end:
            raise ValueError(f"{name}: overlapping fixed intervals at time {start}")
        if start > end:
            genes.append(Gene(gap_value, start - end))
        genes.append(Gene(value, duration))
        end = start + duration
    if end < horizon:
        genes.append(Gene(gap_value, horizon - end))
    return tuple(genes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", type=Path)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--guided-rate", type=float, default=0.0)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    try:
        instance = json.loads(args.instance.read_text(encoding="utf-8"))
        domain = load_ddl(args.domain)
        horizon = instance.get("horizon")
        if horizon is None:
            horizon = domain.horizon
        problem = Problem(
            domain,
            initial=instance.get("initial", {}),
            fixed={name: fixed_segment(name, segment, horizon)
                   for name, segment in instance.get("fixed", {}).items()},
            goals=tuple(Count(Ref(goal["timeline"], goal["value"]),
                              Bounds(goal["minimum"], goal.get("maximum")))
                        for goal in instance.get("goals", ())),
            horizon=horizon,
            anchors={name: tuple(Token(*token) for token in tokens)
                     for name, tokens in instance.get("anchors", {}).items()},
        )
        output = instance.get("report", {})
        if not isinstance(output, dict):
            raise ValueError("report must be a JSON object")
        gantt, lineage = output.get("gantt", False), output.get("lineage", False)
        if type(gantt) is not bool or type(lineage) is not bool:
            raise ValueError("report.gantt and report.lineage must be booleans")
        directory = args.report_dir or output.get("directory")
        if directory is None and (gantt or lineage):
            directory = "gentl-report"
        report = RunReport(directory, lineage=lineage) if directory is not None else None
        settings = dict(seed=args.seed, population_size=args.population,
                        max_generations=args.generations, guided_rate=args.guided_rate,
                        crossover_rate=0.8, mutation_rate=0.85, tournament_size=3, elite_count=1)
        result = solve(problem, **settings, observer=report.observe if report else None,
                       trace_lineage=lineage)
        if report:
            summary = report.finish(result, problem, dict(
                settings=settings, domain=str(args.domain), instance=str(args.instance),
                domain_sha256=sha256(args.domain.read_bytes()).hexdigest(),
                instance_sha256=sha256(args.instance.read_bytes()).hexdigest(),
                python=platform.python_version(), platform=platform.platform(),
            ))
            if gantt:
                gantt_svg(report.directory / "plan.svg", result, problem)
            if lineage:
                lineage_html(report.directory / "lineage.html", report.directory / "lineage.jsonl")
            print(f"Report in {report.directory}")
            print(f"Plan tokens {summary['token_count']}, makespan {summary['makespan']}")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print("VALID PLAN" if result.valid else "NO VALID PLAN FOUND WITHIN BUDGET")
    print(f"Generation {result.generation}, evaluations {result.evaluations}")
    print(f"Best fitness history {list(result.history)}")
    for name, tokens in decode_plan(result.chromosome, problem).items():
        print(name)
        for token in tokens:
            print(f"  {token.value} [{token.start}, {token.end})")
    for error in validate(result.chromosome, problem):
        print(error)
    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
