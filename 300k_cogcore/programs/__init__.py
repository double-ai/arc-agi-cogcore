import numpy as np

from . import basic, constraints, drawing, motion
from .basic import Board, Rule

FAMILIES = (basic, motion, constraints, drawing)
OPERATIONS = {name: operation for family in FAMILIES for name, operation in family.OPERATIONS.items()}
START, NEW_LINE, SEPARATOR, END = 10, 11, 12, 13
MAX_SIDE = 30
Demonstration = tuple[Board, Board]


def apply(rule: Rule, grid: Board) -> Board | None:
    kind, arguments = rule
    return OPERATIONS[kind](grid, *arguments)


def consistent(demonstrations: list[Demonstration]) -> list[Rule]:
    informative = [(grid, target) for grid, target in demonstrations if not np.array_equal(grid, target)]
    if not informative:
        return []
    grid, target = min(informative, key=lambda pair: pair[0].size)
    rules = [rule for family in FAMILIES for rule in family.candidates(grid, target)]
    return [rule for rule in rules if all(np.array_equal(apply(rule, grid), target) for grid, target in demonstrations)]


def predict(demonstrations: list[Demonstration], grid: Board) -> Board | None:
    agreed: Board | None = None
    for rule in consistent(demonstrations):
        prediction = apply(rule, grid)
        if prediction is None or min(prediction.shape) < 1 or max(prediction.shape) > MAX_SIDE:
            continue
        if agreed is not None and not (agreed.shape == prediction.shape and agreed.tobytes() == prediction.tobytes()):
            return None
        agreed = prediction
    return agreed


def parse(tokens: list[int]) -> tuple[list[Demonstration], Board] | None:
    if not tokens or tokens[0] != START or tokens[-1] != SEPARATOR:
        return None
    grids: list[Board] = []
    rows: list[list[int]] = [[]]
    for token in tokens[1:]:
        if token < START:
            rows[-1].append(token)
        elif token == NEW_LINE:
            rows.append([])
        else:
            expected = END if len(grids) % 2 else SEPARATOR
            ragged = any(len(row) != len(rows[0]) for row in rows)
            if token != expected or not rows[0] or max(len(rows), len(rows[0])) > MAX_SIDE or ragged:
                return None
            grids.append(np.asarray(rows, dtype=np.int8))
            rows = [[]]
    if len(grids) < 3 or len(grids) % 2 != 1:
        return None
    return list(zip(grids[:-1:2], grids[1::2])), grids[-1]


def cue_field(tokens: list[int]) -> Board:
    field = np.full((MAX_SIDE + 1, MAX_SIDE + 1), -1, dtype=np.int8)
    parsed = parse(tokens)
    prediction = None if parsed is None else predict(*parsed)
    if prediction is not None:
        height, width = prediction.shape
        field[:height, :width] = prediction
        field[: height - 1, width] = NEW_LINE
        field[height - 1, width] = END
    return field
