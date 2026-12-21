from collections.abc import Iterable, Iterator
from itertools import permutations

import numpy as np

from .basic import Board, Rule
from .motion import components


def unique_order(nodes: Iterable[int], edges: set[tuple[int, int]]) -> list[int] | None:
    remaining = set(nodes)
    order = []
    while remaining:
        free = remaining - {after for before, after in edges if before in remaining}
        if len(free) != 1:
            return None
        node = free.pop()
        remaining.remove(node)
        order.append(node)
    return order


def depth(grid: Board, background: int, vertical: int, reverse: int) -> Board | None:
    colours = set(grid.ravel()) - {background}
    if len(colours) < 2:
        return None
    edges = set()
    for ink in colours:
        rows, columns = np.nonzero(grid == ink)
        top, bottom, left, right = rows.min(), rows.max(), columns.min(), columns.max()
        if top == bottom or left == right:
            return None
        if ((rows != top) & (rows != bottom) & (columns != left) & (columns != right)).any():
            return None
        border = np.r_[grid[[top, bottom], left : right + 1].ravel(), grid[top : bottom + 1, [left, right]].ravel()]
        occupants = set(border)
        if background in occupants:
            return None
        edges.update((ink, other) for other in occupants if other != ink)
    order = unique_order(colours, edges)
    if order is None:
        return None
    if reverse:
        order.reverse()
    strip = np.asarray(order, dtype=grid.dtype)
    return strip[:, None] if vertical else strip[None, :]


def panels(grid: Board, rows: int, columns: int, row_gap: int, column_gap: int) -> Board | None:
    height, width = grid.shape
    tall, row_rest = divmod(height - (rows - 1) * row_gap, rows)
    wide, column_rest = divmod(width - (columns - 1) * column_gap, columns)
    if row_rest or column_rest or tall <= 0 or wide <= 0:
        return None
    if row_gap and len(np.unique(grid[tall :: tall + row_gap, :])) > 1:
        return None
    if column_gap and len(np.unique(grid[:, wide :: wide + column_gap])) > 1:
        return None
    return np.stack(
        [
            grid[top : top + tall, left : left + wide]
            for top in range(0, height, tall + row_gap)
            for left in range(0, width, wide + column_gap)
        ]
    )


def stack(layers: Board, background: int, order: Iterable[int]) -> Board:
    out = np.full_like(layers[0], background)
    for index in order:
        mask = layers[index] != background
        out[mask] = layers[index][mask]
    return out


def overlay(
    grid: Board, rows: int, columns: int, row_gap: int, column_gap: int, background: int, *order: int
) -> Board | None:
    layers = panels(grid, rows, columns, row_gap, column_gap)
    return None if layers is None else stack(layers, background, order)


def boolean(
    grid: Board, rows: int, columns: int, row_gap: int, column_gap: int, background: int, *table: int
) -> Board | None:
    layers = panels(grid, rows, columns, row_gap, column_gap)
    if layers is None:
        return None
    code = (layers[0] != background).astype(int) + 2 * (layers[1] != background)
    return np.asarray(table, dtype=grid.dtype)[code]


def trace(grid: Board, background: int, wall: int, alternating: int) -> Board | None:
    out = grid.copy()
    period = 1 + alternating
    for part in components(grid != wall):
        seeds = {(cell, grid[cell]) for cell in part if grid[cell] != background}
        if not seeds:
            continue
        colours: dict[int, int] = {}
        for (row, column), ink in seeds:
            if colours.setdefault((column + row) % period, ink) != ink:
                return None
        if len(set(colours.values())) != period:
            return None
        for row, column in part:
            out[row, column] = colours[(column + row) % period]
    return out


def mosaic(
    grid: Board, background: int, height: int, width: int, row_gap: int, column_gap: int, transpose: int
) -> Board | None:
    if transpose:
        picture = mosaic(grid.T, background, width, height, column_gap, row_gap, 0)
        return None if picture is None else picture.T
    if not grid.shape[0] % 2 or not grid.shape[1] % 2 or min(grid.shape) < 3:
        return None
    if (grid[::2] != background).any() or (grid[:, ::2] != background).any():
        return None
    centres = grid[1::2, 1::2]
    rows, columns = centres.shape
    tall, row_rest = divmod(height - row_gap, rows)
    wide, column_rest = divmod(width - column_gap, columns)
    if row_rest or column_rest or tall <= row_gap or wide <= column_gap:
        return None
    out = np.full((height, width), background, dtype=grid.dtype)
    previous: set[tuple[int, int, int]] = set()
    for row in range(rows):
        starts = np.r_[0, np.flatnonzero(centres[row, 1:] != centres[row, :-1]) + 1, columns]
        intervals = {
            (left, right, centres[row, left])
            for left, right in zip(starts, starts[1:])
            if centres[row, left] != background
        }
        for left, right, ink in intervals:
            top = 0 if (left, right, ink) in previous else row_gap
            out[row * tall + top : (row + 1) * tall, left * wide + column_gap : right * wide] = ink
        previous = intervals
    return out


OPERATIONS = {"depth": depth, "overlay": overlay, "boolean": boolean, "trace": trace, "mosaic": mosaic}


def layouts(grid: Board, target: Board) -> Iterator[tuple[int, int, int, int]]:
    for rows in (1, 2, 3, 4):
        for columns in (1, 2, 3, 4):
            if not 2 <= rows * columns <= 4:
                continue
            for row_gap in range(1 + (rows > 1)):
                if target.shape[0] * rows + row_gap * (rows - 1) != grid.shape[0]:
                    continue
                for column_gap in range(1 + (columns > 1)):
                    if target.shape[1] * columns + column_gap * (columns - 1) == grid.shape[1]:
                        yield rows, columns, row_gap, column_gap


def panel_rules(grid: Board, target: Board) -> Iterator[Rule]:
    if target.shape[0] > grid.shape[0] or target.shape[1] > grid.shape[1] or grid.shape == target.shape:
        return
    for layout in layouts(grid, target):
        layers = panels(grid, *layout)
        if layers is None:
            continue
        colours = np.unique(layers)
        if np.isin(target, colours).all():
            for background in colours.tolist():
                for order in permutations(range(len(layers))):
                    if np.array_equal(stack(layers, background, order), target):
                        yield "overlay", (*layout, background, *order)
        if len(layers) != 2 or len(np.unique(target)) != 2:
            continue
        for background in colours.tolist():
            codes = (layers[0] != background).astype(int) + 2 * (layers[1] != background)
            table = []
            for code in range(4):
                outputs = np.unique(target[codes == code])
                if len(outputs) != 1:
                    break
                table.append(int(outputs[0]))
            if len(table) == 4:
                yield "boolean", (*layout, background, *table)


def resized(grid: Board, target: Board) -> Iterator[Rule]:
    height, width = grid.shape
    rows, columns = target.shape
    if min(rows, columns) == 1 and max(rows, columns) > 1:
        for background in np.setdiff1d(grid, target):
            for reverse in (0, 1):
                yield "depth", (int(background), int(rows > 1), reverse)
    yield from panel_rules(grid, target)
    if height % 2 and width % 2 and min(height, width) >= 3 and rows >= height and columns >= width:
        background = int(grid[0, 0])
        inked_rows, inked_columns = np.nonzero(target != background)
        if len(inked_rows):
            for row_gap in range(1, int(inked_rows.min()) + 1):
                for column_gap in range(1, int(inked_columns.min()) + 1):
                    for transpose in (0, 1):
                        yield "mosaic", (background, rows, columns, row_gap, column_gap, transpose)


def candidates(grid: Board, target: Board) -> Iterator[Rule]:
    if grid.shape != target.shape:
        yield from resized(grid, target)
        return
    changed = grid != target
    source = np.unique(grid[changed])
    ink = np.unique(target[changed])
    if len(source) == 1 and len(ink) in (1, 2) and np.isin(ink, grid).all():
        for wall in np.setdiff1d(grid, np.r_[source, ink]):
            yield "trace", (int(source[0]), int(wall), len(ink) - 1)
