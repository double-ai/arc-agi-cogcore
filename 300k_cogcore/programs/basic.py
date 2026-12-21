from collections import deque
from collections.abc import Iterator

import numpy as np

Board = np.ndarray
Rule = tuple[str, tuple[int, ...]]
Step = tuple[int, int]

AXES: tuple[Step, ...] = ((0, 1), (1, 0))
DIAGONALS: tuple[Step, ...] = ((1, 1), (1, -1))
CARDINAL = AXES + ((0, -1), (-1, 0))
OBLIQUE = DIAGONALS + ((-1, -1), (-1, 1))


def exterior(background: Board) -> Board:
    height, width = background.shape
    outside = np.zeros_like(background)
    outside[[0, -1], :] = background[[0, -1], :]
    outside[:, [0, -1]] = background[:, [0, -1]]
    queue = deque(zip(*outside.nonzero()))
    while queue:
        row, column = queue.popleft()
        for down, across in CARDINAL:
            y, x = row + down, column + across
            if 0 <= y < height and 0 <= x < width and background[y, x] and not outside[y, x]:
                outside[y, x] = True
                queue.append((y, x))
    return outside


def ray(grid: Board, source: Step, step: Step, background: int) -> tuple[list[Step], Step | None]:
    row, column = source
    height, width = grid.shape
    cells = []
    while True:
        row, column = row + step[0], column + step[1]
        if row < 0 or row >= height or column < 0 or column >= width:
            return cells, None
        if grid[row, column] != background:
            return cells, (row, column)
        cells.append((row, column))


def draw(
    grid: Board, background: int, kind: str, directions: tuple[Step, ...], wall: int | None = None
) -> Board | None:
    out = grid.copy()
    height, width = grid.shape
    for row, column in zip(*(grid != background).nonzero()):
        value = grid[row, column]
        if wall is not None and value == wall:
            continue
        for down, across in directions:
            start = row, column
            if kind == "corner":
                y, x = row + down, column + across
                inside = 0 <= y < height and 0 <= x < width
                if not (inside and grid[row, x] == grid[y, column] == value and grid[y, x] == background):
                    continue
                start = y, x
            cells, stop = ray(grid, start, (down, across), background)
            if kind == "connect" and (stop is None or grid[stop] != value):
                continue
            if kind == "wall" and (stop is None or grid[stop] != wall):
                continue
            for y, x in cells:
                if out[y, x] != background and out[y, x] != value:
                    return None
                out[y, x] = value
    return out


def dihedral(grid: Board, index: int) -> Board:
    return np.rot90(grid[:, ::-1] if index >= 4 else grid, index % 4)


def scale(grid: Board, rows: int, columns: int) -> Board:
    return grid.repeat(rows, 0).repeat(columns, 1)


def tile(grid: Board, rows: int, columns: int) -> Board:
    return np.tile(grid, (rows, columns))


def stamp(grid: Board, background: int, trigger: int, inverted: bool = False) -> Board:
    mask = grid != trigger if inverted else grid == trigger
    height, width = grid.shape
    return np.where(mask[:, None, :, None], grid[None, :, None, :], background).reshape(height * height, width * width)


def stamp_except(grid: Board, background: int, trigger: int) -> Board:
    return stamp(grid, background, trigger, inverted=True)


def crop(grid: Board, background: int) -> Board | None:
    rows, columns = (grid != background).nonzero()
    if not len(rows):
        return None
    return grid[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]


def fill(grid: Board, background: int, ink: int) -> Board:
    mask = grid == background
    return np.where(mask & ~exterior(mask), ink, grid)


def stripe(grid: Board, background: int, down: int, across: int) -> Board | None:
    rows, columns = np.indices(grid.shape)
    phase = down * rows + across * columns
    known = grid != background
    colours = grid[known]
    shortest = len(set(colours.tolist()))
    if shortest < 2:
        return None
    for period in range(shortest, min(phase.max() - phase.min(), len(colours)) + 1):
        codes = phase[known] % period
        values = np.full(period, -1, dtype=np.int16)
        values[codes] = colours
        if values.min() >= 0 and (values[codes] == colours).all():
            return values[phase % period].astype(grid.dtype)
    return None


def wall(grid: Board, background: int, barrier: int) -> Board | None:
    return draw(grid, background, "wall", CARDINAL, wall=barrier)


def corner(grid: Board, background: int) -> Board | None:
    return draw(grid, background, "corner", OBLIQUE)


def connect(grid: Board, background: int, family: int) -> Board | None:
    return draw(grid, background, "connect", (AXES, DIAGONALS, AXES + DIAGONALS)[family])


def beam(grid: Board, background: int, family: int) -> Board | None:
    return draw(grid, background, "beam", (CARDINAL, OBLIQUE, CARDINAL + OBLIQUE)[family])


OPERATIONS = {
    "dihedral": dihedral,
    "scale": scale,
    "tile": tile,
    "stamp": stamp,
    "stamp_except": stamp_except,
    "crop": crop,
    "fill": fill,
    "stripe": stripe,
    "wall": wall,
    "corner": corner,
    "connect": connect,
    "beam": beam,
}


def resized(grid: Board, target: Board) -> Iterator[Rule]:
    height, width = grid.shape
    rows, columns = target.shape
    if rows <= height and columns <= width:
        for background in np.unique(grid):
            yield "crop", (int(background),)
    if rows % height == columns % width == 0:
        for kind in ("scale", "tile"):
            yield kind, (rows // height, columns // width)
    if rows == height * height and columns == width * width:
        for background in np.unique(target):
            for trigger in np.unique(grid):
                for kind in ("stamp", "stamp_except"):
                    yield kind, (int(background), int(trigger))


def candidates(grid: Board, target: Board) -> Iterator[Rule]:
    if target.shape in (grid.shape, grid.shape[::-1]):
        for index in range(1, 8):
            yield "dihedral", (index,)
    if grid.shape != target.shape:
        yield from resized(grid, target)
        return
    changed = grid != target
    if not changed.any():
        return
    sources = np.unique(grid[changed])
    if len(sources) != 1:
        return
    background = int(sources[0])
    targets = np.unique(target[changed])
    if len(targets) == 1:
        yield "fill", (background, int(targets[0]))
    if not np.isin(targets, grid).all():
        return
    if not (target == background).any():
        for down, across in AXES + DIAGONALS:
            yield "stripe", (background, down, across)
    for family in range(3):
        yield "connect", (background, family)
        yield "beam", (background, family)
    yield "corner", (background,)
    for barrier in np.unique(grid):
        if barrier != background and barrier not in targets:
            yield "wall", (background, int(barrier))
