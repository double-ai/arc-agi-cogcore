import hashlib
import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction

from torch import Tensor

from .grids import (
    END,
    IDENTITY_SCALE,
    MAX_CONTEXT_PAIRS,
    MAX_SIDE,
    SEPARATOR,
    START,
    VOCABULARY,
    Grid,
    Scale,
    colours,
    positions,
    to_tokens,
    transform,
    upscale,
)

Pair = dict[str, Grid]
Task = dict[str, list[Pair]]
Palette = tuple[int, ...]
Node = tuple[object, ...]

MAX_SCALES = 12
SOURCE: Node = ("source",)
SINK: Node = ("sink",)


@dataclass
class View:
    task: str
    test: int
    prompt: list[int]
    positions: Tensor
    dihedral: int
    palette: list[int]
    scale: Scale


def digest(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def joined_seed(*parts: object) -> int:
    return digest("|".join(str(part) for part in parts))


def tuple_seed(*parts: object) -> int:
    return digest(repr(parts))


def shuffled(size: int, seed: int) -> list[int]:
    order = list(range(size))
    random.Random(seed).shuffle(order)
    return order


def demonstrations(count: int, visit: int, seed: int) -> list[int]:
    shown = min(count - 1, MAX_CONTEXT_PAIRS)
    if shown <= 0:
        return []
    block, turn = divmod(visit, count)
    order = shuffled(count, joined_seed(seed, "pairs", block))
    offsets = shuffled(count, joined_seed(seed, "offsets", block))
    return sorted(order[offsets[(turn * shown + step) % count]] for step in range(shown))


def dihedrals(colour_count: int, views: int, seed: int) -> list[int]:
    injections = math.perm(10, colour_count)
    palettes = min(injections, views)
    palette_rng = random.Random(joined_seed(seed, 7, 0))
    dihedral_rng = random.Random(joined_seed(seed, 8, 0))
    palette_pool: list[int] = []
    dihedral_pool: list[int] = []
    seen: set[tuple[int, int]] = set()
    schedule: list[int] = []
    while len(schedule) < min(views, injections * 8):
        if not palette_pool:
            palette_pool = list(range(palettes))
            palette_rng.shuffle(palette_pool)
        if not dihedral_pool:
            dihedral_pool = list(range(8))
            dihedral_rng.shuffle(dihedral_pool)
        choice = (palette_pool.pop(), dihedral_pool.pop())
        if choice not in seen:
            seen.add(choice)
            schedule.append(choice[1])
    return schedule


def palette_pool(legal: list[int], count: int, seed: int) -> list[Palette]:
    rng = random.Random(seed)
    period = len(legal)
    ring = list(legal)
    rng.shuffle(ring)
    place = {colour: index for index, colour in enumerate(ring)}
    distinct = math.perm(period - 1, period - 1)
    offsets: list[tuple[int, ...]] = [tuple((place[colour] - place[legal[0]]) % period for colour in legal)]
    seen = {offsets[0]}
    for block in range(1, count // period):
        if block % distinct == 0:
            seen.clear()
        while True:
            drawn = (0, *rng.sample(range(1, period), period - 1))
            if drawn not in seen:
                break
        seen.add(drawn)
        offsets.append(drawn)
    pool: list[Palette] = []
    for block, shifts in enumerate(offsets):
        rows = [tuple(ring[(start + shift) % period] for shift in shifts) for start in range(period)]
        if block == 0:
            rows.remove(tuple(legal))
            rng.shuffle(rows)
            rows.insert(0, tuple(legal))
        else:
            rng.shuffle(rows)
        pool.extend(rows)
    return pool


def max_flow(residual: dict[Node, dict[Node, int]], demand: int) -> int:
    flow = 0
    while flow < demand:
        parents: dict[Node, Node | None] = {SOURCE: None}
        queue = deque([SOURCE])
        while queue and SINK not in parents:
            node = queue.popleft()
            for neighbour, capacity in residual[node].items():
                if capacity > 0 and neighbour not in parents:
                    parents[neighbour] = node
                    queue.append(neighbour)
        if SINK not in parents:
            break
        path: list[tuple[Node, Node]] = []
        node = SINK
        while (parent := parents[node]) is not None:
            path.append((parent, node))
            node = parent
        pushed = min(demand - flow, *(residual[parent][child] for parent, child in path))
        for parent, child in path:
            residual[parent][child] -= pushed
            residual[child][parent] += pushed
        flow += pushed
    return flow


def spread(
    palettes: Counter[Palette], slots: Counter[int], used: Counter[tuple[int, Palette]], seed: int
) -> dict[int, list[Palette]]:
    demand = sum(palettes.values())
    allocation: dict[int, list[Palette]] = {dihedral: [] for dihedral in slots}
    if demand == 0:
        return allocation
    rng = random.Random(seed)
    palette_order = list(palettes)
    dihedral_order = list(slots)
    rng.shuffle(palette_order)
    rng.shuffle(dihedral_order)
    for limit in range(1, demand + 1):
        residual: dict[Node, dict[Node, int]] = {}
        capacities: dict[tuple[Node, Node], int] = {}

        def connect(tail: Node, head: Node, capacity: int) -> None:
            residual.setdefault(tail, {})
            residual.setdefault(head, {})
            residual[tail][head] = residual[tail].get(head, 0) + capacity
            residual[head].setdefault(tail, 0)
            capacities[tail, head] = capacity

        for palette in palette_order:
            connect(SOURCE, ("palette", palette), palettes[palette])
            for dihedral in dihedral_order:
                if (capacity := limit - used[dihedral, palette]) > 0:
                    connect(("palette", palette), ("dihedral", dihedral), capacity)
        for dihedral in dihedral_order:
            connect(("dihedral", dihedral), SINK, slots[dihedral])
        if max_flow(residual, demand) != demand:
            continue
        for palette in palette_order:
            for dihedral in dihedral_order:
                edge = (("palette", palette), ("dihedral", dihedral))
                sent = capacities.get(edge, 0) - residual[edge[0]].get(edge[1], 0)
                allocation[dihedral].extend([palette] * sent)
        return allocation
    raise RuntimeError("no palette assignment exists")


def pair_with_dihedrals(palettes: list[Palette], geometry: list[int], seed: int) -> list[Palette]:
    anchor = geometry.index(0) if 0 in geometry else 0
    assigned: list[Palette | None] = [None] * len(geometry)
    assigned[anchor] = palettes[0]
    remaining = Counter(palettes)
    slots = Counter(geometry)
    remaining[palettes[0]] -= 1
    slots[geometry[anchor]] -= 1
    used = Counter({(geometry[anchor], palettes[0]): 1})
    allocation = spread(+remaining, +slots, used, seed)
    rng = random.Random(seed)
    for dihedral, chosen in allocation.items():
        rng.shuffle(chosen)
        free = [index for index, value in enumerate(geometry) if value == dihedral and assigned[index] is None]
        for index, palette in zip(free, chosen, strict=True):
            assigned[index] = palette
    return [palette for palette in assigned if palette is not None]


def palettes(
    task: Task, test: int, shown: list[list[int]], geometry: list[int], views: int, seed: int, identity: tuple
) -> list[list[int]]:
    known = set().union(*(colours(pair[side]) for pair in task["train"] for side in ("input", "output")))
    known |= set().union(*(colours(pair["input"]) for pair in task["test"]))
    pair_colours = [colours(pair["input"]) | colours(pair["output"]) for pair in task["train"]]
    groups: dict[Palette, list[int]] = {}
    for visit, indices in enumerate(shown):
        visible = colours(task["test"][test]["input"]).union(*(pair_colours[index] for index in indices))
        groups.setdefault(tuple(sorted(known - visible)), []).append(visit)
    result: list[list[int]] = [[] for _ in geometry]
    for protected, visits in groups.items():
        legal = [colour for colour in range(10) if colour not in protected]
        group_seed = tuple_seed(seed, *identity, "context-palette-v1", protected)
        pool = palette_pool(legal, len(legal) * max(1, views // len(legal)), group_seed)
        drawn = [pool[index % len(pool)] for index in range(len(visits))]
        paired = pair_with_dihedrals(
            drawn, [geometry[visit] for visit in visits], tuple_seed(group_seed, "geometry-pairing")
        )
        for visit, targets in zip(visits, paired):
            mapping = list(range(VOCABULARY))
            for colour, target in zip(legal, targets):
                mapping[colour] = target
            result[visit] = mapping
    return result


def scales_for(rows: int, columns: int, output_rows: int, output_columns: int) -> list[Scale]:
    row_cap = max(1, MAX_SIDE // max(rows, output_rows))
    column_cap = max(1, MAX_SIDE // max(columns, output_columns))
    scales: list[Scale] = []
    for factor in range(1, max(row_cap, column_cap) + 1):
        candidates = [(factor, factor)]
        for smaller in range(1, factor):
            candidates += [(factor, smaller), (smaller, factor)]
        scales += [(r, c) for r, c in candidates if r <= row_cap and c <= column_cap]
    return scales


def shape(grid: Grid) -> tuple[int, int]:
    return len(grid), len(grid[0])


def admissible_scales(grid: Grid, solved: list[Pair]) -> list[Scale]:
    size = shape(grid)
    projected = [0, 0]
    for pair in solved:
        for axis in range(2):
            expected = size[axis] * Fraction(shape(pair["output"])[axis], shape(pair["input"])[axis])
            if expected.denominator == 1 and 1 <= expected <= MAX_SIDE:
                projected[axis] = max(projected[axis], int(expected))
    if any(projected):
        projected = [projection or extent for projection, extent in zip(projected, size)]
    scales = scales_for(*size, *projected)
    for pair in solved:
        admitted = set(scales_for(*shape(pair["input"]), *shape(pair["output"])))
        scales = [scale for scale in scales if scale in admitted]
    return scales[:MAX_SCALES]


def scale_schedule(scales: list[Scale], views: int, seed: int) -> list[Scale]:
    scales = scales or [IDENTITY_SCALE]
    schedule: list[Scale] = []
    cycle = 0
    while len(schedule) < views:
        schedule += [scales[index] for index in shuffled(len(scales), tuple_seed(seed, "scale-views-v1", cycle))]
        cycle += 1
    return schedule[:views]


def encode(shown: list[Pair], target: Grid, dihedral: int, palette: list[int], scale: Scale) -> list[int]:
    def view(grid: Grid) -> Grid:
        return transform(grid if scale == IDENTITY_SCALE else upscale(grid, scale), dihedral)

    tokens = [START]
    for pair in shown:
        tokens += to_tokens(view(pair["input"]), SEPARATOR) + to_tokens(view(pair["output"]), END)
    tokens += to_tokens(view(target), SEPARATOR)
    return [palette[token] for token in tokens]


def build_views(name: str, task: Task, test: int, views: int, seed: int) -> list[View]:
    target = task["test"][test]["input"]
    solved = task["train"]
    identity = (name, "test", test)
    task_colours = set().union(*(colours(grid) for pair in solved for grid in pair.values()))
    task_colours |= set().union(*(colours(pair["input"]) for pair in task["test"]))
    geometry = dihedrals(len(task_colours), views, joined_seed(seed, name, test, "augmentation"))
    demo_seed = tuple_seed(seed, *identity)
    shown = [demonstrations(len(solved), visit, demo_seed) for visit in range(len(geometry))]
    mappings = palettes(task, test, shown, geometry, views, seed, identity)
    scale_seed = joined_seed(seed, name, test, "scale-views")
    scales = scale_schedule(admissible_scales(target, solved), len(geometry), scale_seed)
    result = []
    for visit, dihedral in enumerate(geometry):
        pairs = [solved[index] for index in shown[visit]]
        prompt = encode(pairs, target, dihedral, mappings[visit], scales[visit])
        result.append(View(name, test, prompt, positions(prompt), dihedral, mappings[visit], scales[visit]))
    return result
