from collections.abc import Iterable, Iterator
from itertools import product

import numpy as np

from .basic import Board, Rule, Step
from .constraints import unique_order

Extent = tuple[tuple[int, int], tuple[int, int]]


def majority(grid: Board) -> int | None:
    counts = np.bincount(grid.ravel(), minlength=10)
    labels = np.flatnonzero(counts == counts.max())
    return int(labels[0]) if len(labels) == 1 else None


def hull(points: Iterable[Step]) -> list[Step]:
    ordered = sorted((int(row), int(column)) for row, column in points)

    def chain(stream: Iterable[Step]) -> list[Step]:
        line: list[Step] = []
        for row, column in stream:
            while len(line) > 1:
                (first_row, first_column), (last_row, last_column) = line[-2], line[-1]
                if (last_row - first_row) * (column - first_column) > (last_column - first_column) * (row - first_row):
                    break
                line.pop()
            line.append((row, column))
        return line[:-1]

    return chain(ordered) + chain(reversed(ordered))


def contour(rows: Board, columns: Board, bevelled: bool) -> int | None:
    band = hull(zip(rows, columns))
    if len(band) < 3:
        return None
    edges = list(zip(band, band[1:] + band[:1]))
    used = np.zeros(len(rows), dtype=bool)
    for (row, column), (next_row, next_column) in edges:
        used |= (columns - column) * (next_row - row) == (rows - row) * (next_column - column)
    if not used.all():
        return None
    if not bevelled:
        return len(band)
    sides = sum(
        max(abs(next_row - row), abs(next_column - column)) > 1 for (row, column), (next_row, next_column) in edges
    )
    return None if sides < 3 else sides


def measure(grid: Board, background: int, ink: int, vertical: int, mode: int) -> Board | None:
    rows, columns = np.nonzero(grid != background)
    if not len(rows):
        return None
    if ink < 0:
        pigment = np.unique(grid[rows, columns])
        if len(pigment) != 1:
            return None
        ink = int(pigment[0])
    if mode == 0:
        length = len(rows)
    elif mode in (1, 2):
        size = grid.shape[mode - 1]
        if size % 2 != 1:
            return None
        length = int(((rows if mode == 1 else columns) == size // 2).sum())
    else:
        length = contour(rows, columns, bevelled=mode == 4)
    if length is None or not 0 < length <= 30:
        return None
    return np.full((length, 1) if vertical else (1, length), ink, dtype=grid.dtype)


def weave(grid: Board, transpose: int) -> Board | None:
    board = grid.T if transpose else grid
    background = majority(board)
    if background is None or min(board.shape) < 3:
        return None
    rows = (board != background).all(1)
    columns = (board != background).all(0)
    if rows.all() or columns.all() or not rows.any() or not columns.any():
        return None
    if not np.array_equal(board != background, rows[:, None] | columns[None, :]):
        return None
    vertical = board[~rows][:, columns]
    horizontal = board[rows][:, ~columns]
    if (vertical != vertical[:1]).any() or (horizontal != horizontal[:, :1]).any():
        return None
    out = board.copy()
    out[:, columns] = vertical[:1]
    return out.T if transpose else out


def alternate(grid: Board, background: int, ink: int, orientation: int, period: int, offset: int) -> Board | None:
    board = np.rot90(grid, orientation)
    used = board != background
    counts = used.sum(0)
    if counts.max() != 1:
        return None
    out = board.copy()
    rank = counts.cumsum() - 1
    out[used & (rank[None, :] % period == offset)] = ink
    return np.rot90(out, -orientation)


def unstack(grid: Board, vertical: int, height: int, width: int, *indices: int) -> Board | None:
    background = majority(grid)
    if background is None:
        return None
    rows, columns = grid.shape
    distinct, counts = np.unique(grid, return_counts=True)
    offsets = np.column_stack(np.unravel_index(indices, (height, width)))
    if len(offsets) < 2:
        return None
    layers: set[int] = set()
    edges: set[tuple[int, int]] = set()
    for colour, count in zip(distinct, counts):
        if colour == background or count > len(offsets) or count < 2:
            continue
        ys, xs = np.nonzero(grid == colour)
        covers = set()
        for down, across in offsets:
            y, x = (offsets + np.array([ys[0] - down, xs[0] - across])).T
            inside = (y >= 0) & (y < rows) & (x >= 0) & (x < columns)
            marks = grid[y[inside], x[inside]]
            if (marks == colour).sum() == count and not (marks == background).any():
                covers.add(frozenset(marks) - {colour})
        if len(covers) > 1:
            return None
        if covers:
            layers.add(colour)
            edges.update((above, colour) for above in covers.pop())
    if len(layers) < 2 or any(above not in layers for above, _ in edges):
        return None
    order = unique_order(layers, edges)
    if order is None or len(order) * (height if vertical else width) > 30:
        return None
    mask = np.zeros((height, width), bool)
    mask.ravel()[list(indices)] = True
    return np.concatenate([np.where(mask, ink, background) for ink in order], axis=0 if vertical else 1).astype(
        grid.dtype
    )


def extent(mask: Board) -> Extent:
    rows, columns = mask.nonzero()
    return (int(rows.min()), int(rows.max())), (int(columns.min()), int(columns.max()))


def halves(grid: Board, background: int, orientation: int, anchor: int) -> tuple[Board, Board, int, int] | None:
    board = np.rot90(grid, orientation)
    bars = np.flatnonzero((board[:, 0] != background) & (board == board[:, :1]).all(1))
    if len(bars) != 1 or 2 * bars[0] + 1 != len(board):
        return None
    divider = int(bars[0])
    strip = board[divider + 1 :]
    colours = np.setdiff1d(strip, [background, anchor])
    if len(colours) != 1 or (board[:divider] != background).any() or not (strip == anchor).any():
        return None
    return board, strip, int(colours[0]), divider


def align(
    grid: Board, background: int, orientation: int, anchor: int, a: int, b: int, c: int, d: int, down: int, across: int
) -> Board | None:
    found = halves(grid, background, orientation, anchor)
    if found is None:
        return None
    board, strip, mover, divider = found
    rows, columns = np.nonzero(strip == mover)
    reference, part = extent(strip == anchor), extent(strip == mover)
    rows = rows + reference[0][a] + down - part[0][b]
    columns = columns + reference[1][c] + across - part[1][d]
    if (rows < 0).any() or (rows >= divider).any() or (columns < 0).any() or (columns >= board.shape[1]).any():
        return None
    out = board.copy()
    out[divider + 1 :, :] = background
    out[:divider][strip == anchor] = anchor
    out[rows, columns] = mover
    return np.rot90(out, -orientation)


OPERATIONS = {"measure": measure, "weave": weave, "alternate": alternate, "unstack": unstack, "align": align}


def stencil_rules(grid: Board, target: Board) -> Iterator[Rule]:
    background = majority(grid)
    if background is None or min(target.shape) < 2 or background not in target:
        return
    colours = np.setdiff1d(target, [background])
    if len(colours) < 2 or not np.isin(colours, grid).all():
        return
    for axis in (0, 1):
        if target.shape[axis] % len(colours):
            continue
        masks = np.split(target, len(colours), axis=axis)
        stencil = masks[0] != background
        uniform = all(
            np.array_equal(mask != background, stencil) and len(np.unique(mask[stencil])) == 1 for mask in masks
        )
        if stencil.sum() < 2 or not uniform:
            continue
        yield "unstack", (int(axis == 0), *stencil.shape, *np.flatnonzero(stencil.ravel()).tolist())


def measure_rules(grid: Board, target: Board) -> Iterator[Rule]:
    ink = int(target.ravel()[0])
    majority_colour = majority(grid)
    for background in np.unique(grid).tolist():
        if background == ink or (background != majority_colour and ink not in grid):
            continue
        for mode in range(5):
            yield "measure", (background, -1 if ink in grid else ink, int(target.shape[0] > 1), mode)


def align_rules(grid: Board, target: Board) -> Iterator[Rule]:
    background = majority(grid)
    if background is None or len(np.unique(grid)) != 4:
        return
    for orientation in range(4):
        if grid.shape[orientation % 2] % 2 == 0:
            continue
        for anchor in np.setdiff1d(grid, [background]).tolist():
            found = halves(grid, background, orientation, anchor)
            if found is None:
                continue
            _, strip, mover, divider = found
            goal = np.rot90(target, orientation)[:divider]
            if not np.array_equal((strip == anchor) & (goal != mover), goal == anchor) or not (goal == mover).any():
                continue
            reference, position = extent(strip == anchor), extent(goal == mover)
            for a, b, c, d in product((0, 1), repeat=4):
                yield (
                    "align",
                    (
                        background,
                        orientation,
                        anchor,
                        a,
                        b,
                        c,
                        d,
                        position[0][b] - reference[0][a],
                        position[1][d] - reference[1][c],
                    ),
                )


def candidates(grid: Board, target: Board) -> Iterator[Rule]:
    if grid.shape != target.shape:
        yield from stencil_rules(grid, target)
        if 1 in target.shape and target.size >= 2 and len(np.unique(target)) == 1:
            yield from measure_rules(grid, target)
        return
    changed = grid != target
    before, after = np.unique(grid[changed]), np.unique(target[changed])
    if len(before) == len(after) == 1 and changed.any():
        if after[0] in grid:
            for axis in (0, 1):
                yield "weave", (axis,)
        background = majority(grid)
        if background is not None and background != before[0] and after[0] not in grid and len(np.unique(grid)) == 2:
            for orientation in range(4):
                for period in (2, 3):
                    for offset in range(period):
                        yield "alternate", (background, int(after[0]), orientation, period, offset)
    if np.array_equal(np.unique(grid), np.unique(target)):
        yield from align_rules(grid, target)
