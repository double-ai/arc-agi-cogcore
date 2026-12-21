from collections import deque
from collections.abc import Callable, Iterator

import numpy as np

from .basic import Board, Rule, Step


def components(mask: Board, diagonal: bool = False) -> Iterator[set[Step]]:
    height, width = mask.shape
    live = set(zip(*mask.nonzero()))
    steps: tuple[Step, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
    if diagonal:
        steps += ((1, 1), (1, -1), (-1, 1), (-1, -1))
    while live:
        piece = {live.pop()}
        queue = deque(piece)
        while queue:
            row, column = queue.popleft()
            for down, across in steps:
                cell = row + down, column + across
                if 0 <= cell[0] < height and 0 <= cell[1] < width and cell in live:
                    live.remove(cell)
                    piece.add(cell)
                    queue.append(cell)
        yield piece


def centred_bar(grid: Board, background: int, framed: bool) -> Board | None:
    height, width = grid.shape
    ink = set(grid.ravel()) - {background}
    out = np.full_like(grid, background)
    row, column = height // 2, width // 2
    if framed:
        full = np.flatnonzero((grid[:, :1] == grid).all(1) & (grid[:, 0] != background))
        if len(full) != 2 or len(ink) != 2 or grid[full[0], 0] != grid[full[1], 0]:
            return None
        guide = grid[full[0], 0]
        ink.remove(guide)
        row = int(full.sum()) // 2
        columns = np.flatnonzero((grid == guide).sum(0) > len(full))
        if len(columns) != 1 or not 0 < row < height - 1:
            return None
        column = int(columns[0])
        out[:, column] = guide
        out[row] = background
        out[[row - 1, row + 1]] = guide
    if len(ink) != 1:
        return None
    pigment = ink.pop()
    count = int((grid == pigment).sum())
    left = column - count // 2 if framed else (width - count) // 2
    if left < 0 or left + count > width:
        return None
    out[row, left : left + count] = pigment
    return out


def bar(grid: Board, background: int, framed: int) -> Board | None:
    result = centred_bar(grid, background, bool(framed))
    if result is None and framed:
        upright = centred_bar(grid.T, background, True)
        if upright is not None:
            result = upright.T
    return result


def pour(grid: Board, background: int) -> Board | None:
    height, width = grid.shape
    seeds = np.flatnonzero(grid[0] != background)
    if len(seeds) != 1 or height < 3:
        return None
    column = int(seeds[0])
    pigment = grid[0, column]
    if np.count_nonzero(grid == pigment) != 1:
        return None
    out = grid.copy()
    out[0, column] = background

    def spill() -> Board:
        out[out == pigment] = background
        out[-1, out[-1] == background] = pigment
        return out

    row = 0
    while row + 1 < height and out[row + 1, column] == background:
        row += 1
    filled = False
    while 0 <= row < height - 1 and out[row, column] == background:
        left = right = column
        while left > 0 and out[row, left - 1] == background:
            left -= 1
        while right + 1 < width and out[row, right + 1] == background:
            right += 1
        holes = np.flatnonzero(out[row + 1, left : right + 1] == background) + left
        if len(holes):
            if filled:
                return out
            distances = np.abs(holes - column)
            nearest = holes[distances == distances.min()]
            if len(nearest) > 1:
                return spill() if left == 0 and right == width - 1 else None
            column = int(nearest[0])
            while row + 1 < height and out[row + 1, column] == background:
                row += 1
            continue
        if left == 0 or right == width - 1:
            return out if filled else spill()
        out[row, left : right + 1] = pigment
        filled = True
        row -= 1
    return out if filled else spill()


def elbows(grid: Board, part: set[Step]) -> list[Step]:
    return [
        (row, column)
        for row, column in part
        if any((row + down, column) in part and grid[row + down, column] == grid[row, column] for down in (-1, 1))
        and any(
            (row, column + across) in part and grid[row, column + across] == grid[row, column] for across in (-1, 1)
        )
    ]


def anchor(grid: Board, background: int, diagonal: int, bend: int) -> Board | None:
    parts = list(components(grid != background, bool(diagonal)))
    singles = [next(iter(part)) for part in parts if len(part) == 1]
    if not singles:
        return None
    moves: list[tuple[set[Step], dict[Step, int]]] = []
    targets: set[Step] = set()
    for part in parts:
        if len(part) < 2:
            continue
        matched = [(cell, single) for cell in part for single in singles if grid[cell] == grid[single]]
        if not matched:
            continue
        if len(matched) != 1:
            return None
        (row, column), (goal_row, goal_column) = matched[0]
        if bend:
            turns = elbows(grid, part)
            if len(turns) != 1:
                return None
            row, column = turns[0]
        moved = {(y + goal_row - row, x + goal_column - column): grid[y, x] for y, x in part}
        outside = any(y < 0 or x < 0 or y >= grid.shape[0] or x >= grid.shape[1] for y, x in moved)
        if targets.intersection(moved) or outside:
            return None
        targets.update(moved)
        moves.append((part, moved))
    if not moves:
        return None
    out = grid.copy()
    for part, _ in moves:
        for cell in part:
            out[cell] = background
    for cell in singles:
        if cell in targets:
            out[cell] = background
    for _, moved in moves:
        for cell, value in moved.items():
            if out[cell] != background and out[cell] != value:
                return None
            out[cell] = value
    return out


def across(grid: Board, background: int, mode: int) -> Board | None:
    height = grid.shape[0]
    dividers = np.flatnonzero((grid == grid[:, :1]).all(1) & (grid[:, 0] != background))
    if len(dividers) != 1:
        return None
    divider = int(dividers[0])
    mask = (grid != background) & (grid != grid[divider, 0])
    if not mask.any() or divider == 0 or divider == height - 1:
        return None
    out = grid.copy()
    out[mask] = background
    rows, columns = mask.nonzero()
    if mode == 0:
        if (rows < divider).all():
            moved = rows + height - 1 - rows.max()
        elif (rows > divider).all():
            moved = rows - rows.min()
        else:
            return None
    elif mode == 1:
        moved = 2 * divider - rows
    elif height == 2 * divider + 1:
        moved = (rows + divider + 1) % (height + 1)
    else:
        return None
    if moved.min() < 0 or moved.max() >= height or (moved == divider).any():
        return None
    out[moved, columns] = grid[rows, columns]
    return out


def periods(grid: Board, background: int) -> list[int]:
    return [
        shift
        for shift in range(1, len(grid) + 1)
        if not ((grid[:-shift] != grid[shift:]) & (grid[:-shift] != background) & (grid[shift:] != background)).any()
    ]


def lattice(grid: Board, background: int) -> Board | None:
    height, width = grid.shape
    rows, columns = (grid != background).nonzero()
    known = grid[rows, columns]
    if len(known) < 2 or min(height, width) < 2:
        return None
    sizes = sorted(
        (tall * wide, tall, wide)
        for tall in periods(grid, background)
        for wide in periods(grid.T, background)
        if tall * wide <= len(known)
    )
    for area, tall, wide in sizes:
        addresses = (rows % tall) * wide + columns % wide
        cell = np.full(area, -1, dtype=np.int16)
        cell[addresses] = known
        if cell.min() >= 0 and (cell[addresses] == known).all():
            return cell.reshape(tall, wide)[np.arange(height)[:, None] % tall, np.arange(width)[None, :] % wide].astype(
                grid.dtype
            )
    return None


def rotated(operation: Callable[..., Board | None]) -> Callable[..., Board | None]:
    def run(grid: Board, background: int, orientation: int, *arguments: int) -> Board | None:
        result = operation(np.rot90(grid, orientation), background, *arguments)
        return None if result is None else np.rot90(result, -orientation)

    return run


OPERATIONS = {
    name: rotated(operation)
    for name, operation in (("bar", bar), ("pour", pour), ("anchor", anchor), ("across", across), ("lattice", lattice))
}


def candidates(grid: Board, target: Board) -> Iterator[Rule]:
    if grid.shape != target.shape or min(grid.shape) < 2:
        return
    before = np.bincount(grid.ravel(), minlength=10)
    after = np.bincount(target.ravel(), minlength=10)
    background = int(np.argmax(before))
    palette = np.count_nonzero(before)
    others = np.arange(10) != background
    changes = np.unique(grid[grid != target])
    if len(changes) == 1 and not after[changes[0]]:
        yield "lattice", (int(changes[0]), 0)
    if palette >= 3 and after[background] >= before[background] and ((after <= before) | ~others).all():
        for diagonal in (0, 1):
            for bend in (0, 1):
                yield "anchor", (background, 0, diagonal, bend)
    for orientation in range(4):
        if palette <= 3 and ((before > 0) & (before == after) & others).any():
            yield "bar", (background, orientation, int(palette == 3))
        if palette == 3 and (before == 1).any():
            yield "pour", (background, orientation)
        if palette >= 3 and (before == after).all() and orientation < 2:
            for mode in range(3):
                yield "across", (background, orientation, mode)
