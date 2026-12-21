import random

import torch

from .decode import Model, batches, generate, score
from .grids import Grid
from .views import Task, View, build_views
from .vote import RESCORED, Candidate, guard, render, rerank, restore, tally

Case = tuple[str, int]
Attempts = dict[str, list[list[Grid]]]


def solve(
    model: Model, tasks: dict[str, Task], device: torch.device, views: int = 80, batch_size: int = 32, seed: int = 42
) -> Attempts:
    cases: dict[Case, list[View]] = {
        (name, test): build_views(name, task, test, views, seed)
        for name, task in tasks.items()
        for test in range(len(task["test"]))
    }
    plan = batches([view for case in cases.values() for view in case], batch_size)
    outputs: dict[Case, list[Grid | None]] = {case: [] for case in cases}
    for batch in plan:
        for view, tokens in zip(batch.views, generate(model, batch, device)):
            outputs[view.task, view.test].append(restore(view, tokens))
    rng = random.Random(seed)
    ranked: dict[Case, list[Candidate]] = {}
    for name, test in sorted(cases):
        test_input = tasks[name]["test"][test]["input"]
        ranked[name, test] = guard(tally(outputs[name, test], test_input, rng), tasks[name]["train"], test_input)
    totals = {case: [0.0] * min(RESCORED, len(candidates)) for case, candidates in ranked.items()}
    for batch in plan:
        batch.views = [view for view in batch.views if ranked[view.task, view.test]]
        if not batch.views:
            continue
        options = [
            [render(view, candidate.grid) for candidate in ranked[view.task, view.test][:RESCORED]]
            for view in batch.views
        ]
        for view, values in zip(batch.views, score(model, batch, options, device)):
            for index, value in enumerate(values):
                totals[view.task, view.test][index] += float("-inf") if value is None else value
    attempts: Attempts = {name: [] for name in tasks}
    for name, test in sorted(cases):
        best = [candidate.grid for candidate in rerank(ranked[name, test], totals[name, test])[:2]] or [[[0]]]
        attempts[name].append([best[0], best[-1]])
    return attempts


def pass_at_2(tasks: dict[str, Task], attempts: Attempts) -> float:
    solved = 0.0
    for name, task in tasks.items():
        correct = sum(pair["output"] in tries for pair, tries in zip(task["test"], attempts[name]))
        solved += correct / len(task["test"])
    return solved / len(tasks)
