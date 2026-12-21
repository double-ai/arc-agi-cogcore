from functools import cache

import numpy as np

RADIUS = 280
SIDE = 33
BLOCK = 16


def prefixes(counts: np.ndarray) -> np.ndarray:
    return np.pad(counts.cumsum(-1), [(0, 0)] * (counts.ndim - 1) + [(1, 0)])


@cache
def tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes = np.arange(SIDE**4)
    points = np.stack([codes // SIDE**axis % SIDE - SIDE // 2 for axis in (3, 2, 1, 0)], axis=1)
    energy = (points**2).sum(1)
    inside = np.flatnonzero(energy <= RADIUS)
    inside = inside[np.argsort(energy[inside], kind="stable")]
    shell = np.bincount(energy[inside], minlength=RADIUS + 1).astype(np.int64)
    levels = np.arange(RADIUS + 1)
    rest = levels[:, None] - levels[None, :]
    spheres = prefixes(shell * np.where(rest >= 0, shell[rest], 0))
    balls = prefixes(shell * np.where(rest >= 0, shell.cumsum()[rest], 0))
    roots = prefixes(spheres[:, -1] * balls[::-1, -1])
    return roots, spheres, balls, prefixes(shell), points[inside].astype(np.int8)


def split(rank: np.ndarray, energy: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.zeros_like(rank)
    for bit in range(8, -1, -1):
        candidate = np.minimum(left + (1 << bit), RADIUS)
        left = np.where(table[energy, candidate] <= rank, candidate, left)
    return left, rank - table[energy, left]


def unrank(rank: np.ndarray) -> np.ndarray:
    roots, spheres, balls, starts, points = tables()
    head = np.searchsorted(roots, rank, side="right") - 1
    tail = RADIUS - head
    rank = rank - roots[head]
    first, last = np.divmod(rank, balls[tail, -1])
    a, left = split(first, head, spheres)
    c, right = split(last, tail, balls)
    b, d = head - a, tail - c
    width_b, width_d = starts[b + 1] - starts[b], starts[d + 1]
    quads = np.stack(
        (starts[a] + left // width_b, starts[b] + left % width_b, starts[c] + right // width_d, right % width_d),
        axis=-1,
    )
    return points[quads].reshape(*rank.shape, BLOCK)
