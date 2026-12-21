from dataclasses import dataclass
from itertools import groupby
from typing import Protocol

import torch
from torch import Tensor

from .grids import CAPACITY, END, MAX_OUTPUT_TOKENS, advance, positions
from .layers import Cache
from .views import View

BUCKET = 512
SLOT_MULTIPLE = 128
TOKEN_BUDGET = 524288
SPARE_SLOTS = 4


class Model(Protocol):
    draft_width: int

    def prefill(self, tokens: Tensor, positions: Tensor, valid: Tensor, room: int) -> tuple[Tensor, Tensor, Cache]: ...

    def extend(self, cache: Cache, tokens: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]: ...

    def draft(self, states: Tensor) -> Tensor: ...


@dataclass
class Batch:
    views: list[View]
    length: int


def padded_length(prompt: int) -> int:
    rounded = (prompt + BUCKET - 1) // BUCKET * BUCKET
    return min(rounded, CAPACITY - min(MAX_OUTPUT_TOKENS, CAPACITY - prompt))


def capacity(length: int, room: int) -> int:
    return min((length + room + SLOT_MULTIPLE - 1) // SLOT_MULTIPLE * SLOT_MULTIPLE, CAPACITY)


def batches(views: list[View], batch_size: int) -> list[Batch]:
    ordered = sorted(views, key=lambda view: len(view.prompt), reverse=True)
    result = []
    for length, group in groupby(ordered, key=lambda view: padded_length(len(view.prompt))):
        members = list(group)
        size = min(batch_size, max(1, TOKEN_BUDGET // length))
        result += [Batch(members[start : start + size], length) for start in range(0, len(members), size)]
    return result


def pad(batch: Batch, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    tokens = torch.full((len(batch.views), batch.length), END, dtype=torch.long, device=device)
    cells = torch.zeros((len(batch.views), batch.length, 3), dtype=torch.int32, device=device)
    valid = torch.zeros((len(batch.views), batch.length), dtype=torch.bool, device=device)
    for row, view in enumerate(batch.views):
        start = batch.length - len(view.prompt)
        tokens[row, start:] = torch.tensor(view.prompt, device=device)
        cells[row, start:] = view.positions.to(device)
        valid[row, start:] = True
    return tokens, cells, valid


@torch.inference_mode()
def generate(model: Model, batch: Batch, device: torch.device) -> list[list[int]]:
    tokens, cells, valid = pad(batch, device)
    width = model.draft_width
    limit = min(MAX_OUTPUT_TOKENS, capacity(batch.length, MAX_OUTPUT_TOKENS) - batch.length)
    logits, anchor, cache = model.prefill(tokens, cells, valid, limit + 2 * width + SPARE_SLOTS)
    rows = len(batch.views)
    written = torch.full((rows, limit + width), END, dtype=torch.long, device=device)
    pending = logits.argmax(dim=-1)
    written[:, 0] = pending
    emitted = torch.ones(rows, dtype=torch.long, device=device)
    finished = (pending == END) | (emitted >= limit)
    state = torch.stack(
        (torch.zeros_like(cells[:, -1, 0]), torch.zeros_like(cells[:, -1, 0]), cells[:, -1, 2] + 1), dim=-1
    )
    columns = torch.arange(width, device=device)[None, :]
    for _ in range(limit):
        if bool(finished.all()):
            break
        draft = model.draft(anchor)[:, : width - 1]
        block = torch.cat((pending[:, None], draft), dim=1)
        states, block_cells = [state], []
        for column in range(width):
            following, cell = advance(states[-1], block[:, column])
            states.append(following)
            block_cells.append(cell)
        logits, hidden = model.extend(cache, block, torch.stack(block_cells, dim=1))
        verified = logits.argmax(dim=-1)
        accepted = (draft == verified[:, :-1]).long().cumprod(dim=1).sum(dim=1)
        correction = verified.gather(1, accepted[:, None]).squeeze(1)
        outgoing = torch.cat((draft, correction[:, None]), dim=1).scatter(1, accepted[:, None], correction[:, None])
        active = ~finished
        is_end = outgoing == END
        before_end = is_end.long().cumsum(dim=1) - is_end.long() == 0
        kept = active[:, None] & (columns <= accepted[:, None]) & before_end & (columns < (limit - emitted)[:, None])
        slots = torch.where(active[:, None], emitted[:, None] + columns, limit + columns)
        written.scatter_(1, slots, torch.where(kept, outgoing, END))
        emitted = emitted + kept.long().sum(dim=1)
        finished = finished | (kept & is_end).any(dim=1) | (emitted >= limit)
        cache.advance(torch.where(active, accepted + 1, 0))
        anchor = hidden.gather(1, accepted[:, None, None].expand(-1, 1, hidden.size(-1))).squeeze(1)
        reached = torch.stack(states, dim=1).gather(1, (accepted + 1)[:, None, None].expand(-1, 1, 3)).squeeze(1)
        state = torch.where(active[:, None], reached, state)
        pending = torch.where(finished, END, correction)
    outputs = []
    for row in written[:, :limit].tolist():
        outputs.append(row[: row.index(END)] if END in row else row)
    return outputs


@torch.inference_mode()
def score(
    model: Model, batch: Batch, continuations: list[list[list[int]]], device: torch.device
) -> list[list[float | None]]:
    tokens, cells, valid = pad(batch, device)
    room = max(1, max(len(option) - 1 for options in continuations for option in options))
    limit = capacity(batch.length, room)
    logits, _, cache = model.prefill(tokens, cells, valid, room)
    first = torch.log_softmax(logits.float(), dim=-1)
    scores: list[list[float | None]] = [[None] * len(options) for options in continuations]
    for choice in range(max(len(options) for options in continuations)):
        fitting = [
            row
            for row, options in enumerate(continuations)
            if choice < len(options)
            and batch.length + len(options[choice]) - 1 <= limit
            and len(batch.views[row].prompt) + len(options[choice]) <= CAPACITY
        ]
        if not fitting:
            continue
        width = max(1, max(len(continuations[row][choice]) - 1 for row in fitting))
        block = torch.full((len(batch.views), width), END, dtype=torch.long, device=device)
        targets = torch.zeros((len(batch.views), width + 1), dtype=torch.long, device=device)
        block_cells = torch.zeros((len(batch.views), width, 3), dtype=torch.int32, device=device)
        lengths = torch.zeros(len(batch.views), dtype=torch.long, device=device)
        for row in fitting:
            continuation, prompt = continuations[row][choice], batch.views[row].prompt
            count = len(continuation)
            block[row, : count - 1] = torch.tensor(continuation[:-1], device=device)
            targets[row, :count] = torch.tensor(continuation, device=device)
            block_cells[row, : count - 1] = positions(prompt + continuation)[len(prompt) : len(prompt) + count - 1].to(
                device
            )
            lengths[row] = count
        logits, _ = model.extend(cache, block, block_cells)
        likelihood = torch.log_softmax(logits.float(), dim=-1).gather(2, targets[:, 1:, None]).squeeze(2)
        counted = torch.arange(width, device=device)[None, :] < (lengths - 1).clamp(min=0)[:, None]
        totals = (first.gather(1, targets[:, :1]).squeeze(1) + (likelihood * counted).sum(dim=1)).tolist()
        for row in fitting:
            scores[row][choice] = totals[row]
    return scores
