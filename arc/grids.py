from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

Grid = list[list[int]]
Scale = tuple[int, int]

START, NEW_LINE, SEPARATOR, END = 10, 11, 12, 13
VOCABULARY = 14
MAX_SIDE = 30
MAX_OUTPUT_TOKENS = MAX_SIDE * (MAX_SIDE + 1)
MAX_CONTEXT_PAIRS = 6
CAPACITY = 1 + (MAX_CONTEXT_PAIRS + 1) * 2 * MAX_OUTPUT_TOKENS
IDENTITY_SCALE: Scale = (1, 1)
TRANSPOSING = frozenset({1, 3, 6, 7})
INVERSE = (0, 3, 2, 1, 4, 5, 6, 7)


def copy(grid: Grid) -> Grid:
    return [list(row) for row in grid]


def rotate(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1])]


def transpose(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid)]


def mirror(grid: Grid) -> Grid:
    return [row[::-1] for row in grid]


def flip(grid: Grid) -> Grid:
    return [list(row) for row in grid[::-1]]


TRANSFORMS: tuple[Callable[[Grid], Grid], ...] = (
    copy,
    rotate,
    lambda grid: mirror(flip(grid)),
    lambda grid: flip(transpose(grid)),
    mirror,
    flip,
    transpose,
    lambda grid: flip(rotate(grid)),
)


def transform(grid: Grid, index: int) -> Grid:
    return TRANSFORMS[index](grid)


def upscale(grid: Grid, scale: Scale) -> Grid:
    rows, columns = scale
    return [[value for value in row for _ in range(columns)] for row in grid for _ in range(rows)]


def downscale(grid: Grid, scale: Scale) -> Grid | None:
    rows, columns = scale
    if len(grid) % rows or len(grid[0]) % columns:
        return None
    small = [row[::columns] for row in grid[::rows]]
    return small if upscale(small, scale) == grid else None


def oriented(scale: Scale, index: int) -> Scale:
    return (scale[1], scale[0]) if index in TRANSPOSING else scale


def is_rectangular(grid: Grid) -> bool:
    return bool(grid) and bool(grid[0]) and all(len(row) == len(grid[0]) for row in grid)


def colours(grid: Grid) -> set[int]:
    return {value for row in grid for value in row}


def to_tokens(grid: Grid, final: int) -> list[int]:
    tokens = [token for row in grid for token in (*row, NEW_LINE)]
    tokens[-1] = final
    return tokens


def to_grid(tokens: Sequence[int]) -> Grid:
    rows: Grid = []
    row: list[int] = []
    for token in tokens:
        if token == NEW_LINE:
            if row:
                rows.append(row)
            row = []
        elif token < START:
            row.append(token)
        else:
            break
    return rows + [row] if row else rows


def positions(tokens: Sequence[int]) -> Tensor:
    ids = np.asarray(tokens)
    index = np.arange(len(ids))
    boundary = (ids == SEPARATOR) | (ids == END)
    restart = boundary | (ids == START)
    new_line = ids == NEW_LINE
    last_restart = np.concatenate(([-1], np.maximum.accumulate(np.where(restart, index, -1))[:-1]))
    last_break = np.concatenate(([-1], np.maximum.accumulate(np.where(restart | new_line, index, -1))[:-1]))
    lines = np.cumsum(new_line)
    x = index - last_break - 1
    y = lines - new_line - np.where(last_restart >= 0, lines[last_restart], 0)
    z = 1 + np.cumsum(boundary) - boundary
    cells = np.stack((np.minimum(x, MAX_SIDE), np.minimum(y, MAX_SIDE - 1), z), axis=-1)
    cells[ids == START] = 0
    return torch.from_numpy(cells.astype(np.int32))


def advance(state: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor]:
    x, y, z = state.unbind(-1)
    zero = torch.zeros_like(x)
    start = tokens == START
    boundary = (tokens == SEPARATOR) | (tokens == END)
    new_line = tokens == NEW_LINE
    reset = boundary | start
    position = torch.stack((x.clamp(0, MAX_SIDE), y.clamp(0, MAX_SIDE - 1), torch.where(start, zero, z)), dim=-1)
    following = torch.stack(
        (
            torch.where(new_line | reset, zero, x + 1),
            torch.where(reset, zero, torch.where(new_line, y + 1, y)),
            torch.where(start, zero + 1, torch.where(boundary, z + 1, z)),
        ),
        dim=-1,
    )
    return following, position
