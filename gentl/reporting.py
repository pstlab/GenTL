"""Write machine-readable search measurements and scheduled plan data."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median, pstdev

from .model import decode_plan, validate


class RunReport:
    def __init__(self, directory, *, lineage=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lineage = lineage
        self.last_event = None
        self.first_valid = None

    def observe(self, event):
        self.last_event = event
        row = dict(generation=event.index, evaluations=event.evaluations,
                   elapsed_seconds=event.elapsed_seconds, best_score=min(event.scores),
                   mean_score=mean(event.scores), median_score=median(event.scores),
                   score_stddev=pstdev(event.scores), worst_score=max(event.scores),
                   valid_candidates=sum(event.valid), distinct_candidates=event.distinct_candidates)
        if row["valid_candidates"] and self.first_valid is None:
            self.first_valid = {key: row[key] for key in ("generation", "evaluations", "elapsed_seconds")}
        append_csv(self.directory / "generations.csv", row, first=event.index == 0)
        if self.lineage:
            mode = "w" if event.index == 0 else "a"
            with (self.directory / "lineage.jsonl").open(mode, encoding="utf-8") as stream:
                stream.write(json.dumps(dict(generation=event.index, scores=event.scores,
                                             valid=event.valid, parents=event.parents,
                                             operators=event.operators)) + "\n")

    def finish(self, result, problem, metadata):
        plan = decode_plan(result.chromosome, problem)
        timelines, rows = [], []
        for name, tokens in plan.items():
            start = min((token.start for token in tokens), default=0)
            end = max((token.end for token in tokens), default=0)
            timelines.append(dict(timeline=name, fixed=name in problem.fixed,
                                  tokens=len(tokens), start=start, end=end, makespan=end - start,
                                  value_counts=dict(Counter(token.value for token in tokens))))
            rows.extend(dict(timeline=name, index=i, value=token.value, start=token.start,
                             end=token.end, duration=token.duration) for i, token in enumerate(tokens))
        with (self.directory / "tokens.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("timeline", "index", "value", "start", "end", "duration"))
            writer.writeheader()
            writer.writerows(rows)
        start = min((row["start"] for row in rows), default=0)
        end = max((row["end"] for row in rows), default=0)
        elapsed = self.last_event.elapsed_seconds
        errors = validate(result.chromosome, problem)
        summary = dict(**metadata, status="valid" if result.valid else "budget_exhausted",
                       generation=result.generation, evaluations=result.evaluations,
                       elapsed_seconds=elapsed, evaluations_per_second=result.evaluations / elapsed if elapsed else None,
                       first_valid=self.first_valid, horizon=problem.horizon, timeline_count=len(plan),
                       controllable_timeline_count=len(plan) - len(problem.fixed),
                       rule_count=len(problem.domain.rules), goal_count=len(problem.goals),
                       makespan=end - start, token_count=len(rows), violations=errors, timelines=timelines)
        (self.directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


def append_csv(path, row, *, first):
    with path.open("w" if first else "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if first:
            writer.writeheader()
        writer.writerow(row)
