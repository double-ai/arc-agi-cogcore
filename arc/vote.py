import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .grids import (
    END,
    IDENTITY_SCALE,
    INVERSE,
    MAX_SIDE,
    VOCABULARY,
    Grid,
    colours,
    downscale,
    is_rectangular,
    oriented,
    to_grid,
    to_tokens,
    transform,
    upscale,
)
from .views import Pair, View

RESCORED = 20


@dataclass
class Candidate:
    grid: Grid
    votes: int


@dataclass
class Invariants:
    non_empty: bool = True
    changed: bool = True
    row_ratio: Fraction | None = None
    column_ratio: Fraction | None = None
    same_colours: bool = False
    same_counts: bool = False
    crop: bool = False
    single_colour: bool = False
    dropped_colour: int | None = None


def restore(view: View, tokens: list[int]) -> Grid | None:
    grid = to_grid(tokens)
    if not is_rectangular(grid):
        return None
    original = list(range(VOCABULARY))
    for colour in range(10):
        original[view.palette[colour]] = colour
    grid = [[original[value] for value in row] for row in grid]
    if view.scale != IDENTITY_SCALE:
        grid = downscale(grid, oriented(view.scale, view.dihedral))
        if grid is None:
            return None
    return transform(grid, INVERSE[view.dihedral])


def render(view: View, grid: Grid) -> list[int]:
    scaled = grid if view.scale == IDENTITY_SCALE else upscale(grid, view.scale)
    return [view.palette[token] for token in to_tokens(transform(scaled, view.dihedral), END)]


def tally(outputs: list[Grid | None], test_input: Grid, rng: random.Random) -> list[Candidate]:
    votes: Counter[tuple[tuple[int, ...], ...]] = Counter()
    for grid in outputs:
        if grid is not None and grid != test_input:
            votes[tuple(tuple(row) for row in grid)] += 1
    ballots = list(votes.items())
    rng.shuffle(ballots)
    ballots.sort(key=lambda ballot: ballot[1], reverse=True)
    return [Candidate([list(row) for row in grid], count) for grid, count in ballots]


def foreground(grid: Grid) -> Counter[int]:
    return Counter(value for row in grid for value in row if value)


def contains(grid: Grid, part: Grid) -> bool:
    outer, inner = np.asarray(grid), np.asarray(part)
    if inner.shape[0] > outer.shape[0] or inner.shape[1] > outer.shape[1]:
        return False
    windows = np.lib.stride_tricks.sliding_window_view(outer, inner.shape)
    return bool((windows == inner).all(axis=(2, 3)).any())


def invariants(solved: list[Pair]) -> Invariants:
    pairs = [(pair["input"], pair["output"]) for pair in solved]
    if not pairs:
        return Invariants()
    row_ratios = {Fraction(len(output), len(grid)) for grid, output in pairs}
    column_ratios = {Fraction(len(output[0]), len(grid[0])) for grid, output in pairs}
    dropped = {
        next(iter(colours(grid) - colours(output)))
        if len(colours(grid) - colours(output)) == 1 and colours(output) <= colours(grid)
        else None
        for grid, output in pairs
    }
    return Invariants(
        non_empty=all(any(value for row in output for value in row) for _, output in pairs),
        changed=all(grid != output for grid, output in pairs),
        row_ratio=row_ratios.pop() if len(row_ratios) == 1 else None,
        column_ratio=column_ratios.pop() if len(column_ratios) == 1 else None,
        same_colours=all(colours(grid) == colours(output) for grid, output in pairs),
        same_counts=all(foreground(grid) == foreground(output) for grid, output in pairs),
        crop=all(contains(grid, output) for grid, output in pairs),
        single_colour=all(len(colours(output) - {0}) == 1 for _, output in pairs),
        dropped_colour=dropped.pop() if len(dropped) == 1 else None,
    )


def wrong_size(size: int, input_size: int, ratio: Fraction | None) -> bool:
    if ratio is None:
        return False
    expected = input_size * ratio
    return expected.denominator == 1 and 1 <= expected <= MAX_SIDE and size != expected


def violates(rules: Invariants, grid: Grid, test_input: Grid) -> bool:
    expected = colours(test_input) - {rules.dropped_colour}
    return (
        (rules.non_empty and not any(value for row in grid for value in row))
        or (rules.changed and grid == test_input)
        or wrong_size(len(grid), len(test_input), rules.row_ratio)
        or wrong_size(len(grid[0]), len(test_input[0]), rules.column_ratio)
        or (rules.single_colour and len(colours(grid) - {0}) > 1)
        or (rules.crop and not contains(test_input, grid))
        or (rules.same_colours and colours(grid) != colours(test_input))
        or (rules.same_counts and foreground(grid) != foreground(test_input))
        or (rules.dropped_colour is not None and bool(colours(grid) - expected or expected - colours(grid) - {0}))
    )


def guard(candidates: list[Candidate], solved: list[Pair], test_input: Grid) -> list[Candidate]:
    rules = invariants(solved)
    return [candidate for candidate in candidates if not violates(rules, candidate.grid, test_input)] or candidates


def rerank(candidates: list[Candidate], likelihoods: list[float]) -> list[Candidate]:
    order = sorted(range(len(likelihoods)), key=lambda index: -likelihoods[index])
    return [candidates[index] for index in order] + candidates[len(likelihoods) :]
