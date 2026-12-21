from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .grids import END, START

SLOT_MULTIPLE = 128
TARGET_ROLE = 4
MAX_POSITIONS = (32, 32, 7)
ROTARY_BASE = 1000.0
PRECISION = torch.bfloat16

Entry = tuple[Tensor, Tensor]


@dataclass
class Cache:
    layers: list[tuple[Tensor, Tensor, Tensor, Tensor]]
    demo_lengths: Tensor
    target_lengths: Tensor
    fields: Tensor | None = None

    def advance(self, tokens: Tensor) -> None:
        self.target_lengths += tokens.to(self.target_lengths.dtype)


class RMSNorm(nn.Module):
    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, states: Tensor) -> Tensor:
        return states * torch.rsqrt(states.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class Rotary(nn.Module):
    def __init__(self, head_width: int) -> None:
        super().__init__()
        pairs = head_width // 2
        widths = (2 * (pairs // 3), 2 * (pairs // 3), 2 * (pairs - 2 * (pairs // 3)))
        for axis, width, limit in zip("xyz", widths, MAX_POSITIONS):
            frequency = 1.0 / ROTARY_BASE ** (torch.arange(0, width, 2).float() / width)
            angle = (torch.arange(limit).float()[:, None] * frequency).repeat_interleave(2, dim=-1)
            self.register_buffer(f"cos_{axis}", angle.cos().to(PRECISION), persistent=False)
            self.register_buffer(f"sin_{axis}", angle.sin().to(PRECISION), persistent=False)

    def forward(self, states: Tensor, positions: Tensor) -> Tensor:
        index = [positions[..., axis].clamp(0, limit - 1) for axis, limit in enumerate(MAX_POSITIONS)]
        cos = torch.cat([self.cos_x[index[0]], self.cos_y[index[1]], self.cos_z[index[2]]], dim=-1).unsqueeze(-2)
        sin = torch.cat([self.sin_x[index[0]], self.sin_y[index[1]], self.sin_z[index[2]]], dim=-1).unsqueeze(-2)
        quarter_turn = torch.stack((-states[..., 1::2], states[..., ::2]), dim=-1).flatten(-2)
        return (states.float() * cos + quarter_turn.float() * sin).to(states.dtype)


def loop_schedule(layers: int, start: int, end: int, iterations: int) -> tuple[list[int], set[int]]:
    loop = list(range(start, end))
    schedule = [*range(start), *loop * iterations, *range(end, layers)]
    return schedule, {start + len(loop) * iteration for iteration in range(1, iterations)}


def prompt_groups(tokens: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    ends = (tokens == END) & valid
    pair = ends.long().cumsum(dim=-1) - ends.long()
    hub = valid & ((pair == pair[:, -1:]) | (tokens == START))
    return pair, hub


def prompt_roles(positions: Tensor) -> Tensor:
    grid = positions[..., 2]
    role = (grid - 1).remainder(2) + 1
    role = torch.where(grid >= grid[:, -1:], role + 2, role)
    return torch.cat((positions[..., :2], torch.where(grid > 0, role, 0)[..., None]), dim=-1)


def target_roles(positions: Tensor) -> Tensor:
    return torch.cat((positions[..., :2], torch.full_like(positions[..., 2:], TARGET_ROLE)), dim=-1)


def round_up(value: int) -> int:
    return max(SLOT_MULTIPLE, (value + SLOT_MULTIPLE - 1) // SLOT_MULTIPLE * SLOT_MULTIPLE)


def split_cache(prompt: list[Entry], demo: Tensor, target: Tensor, room: int) -> Cache:
    demo_lengths = demo.sum(dim=1, dtype=torch.int32)
    target_lengths = target.sum(dim=1, dtype=torch.int32)
    longest = int(target_lengths.max())
    length = demo.size(1)
    index = torch.arange(length, device=demo.device)
    demo_slots = round_up(int(demo_lengths.max()))
    demo_order = torch.sort(torch.where(demo, index, index + length), dim=1).indices[:, : min(demo_slots, length)]
    target_order = torch.sort(torch.where(target, index, index + length), dim=1).indices[:, :longest]

    def compact(rows: Tensor, order: Tensor, slots: int) -> Tensor:
        packed = rows.new_zeros((rows.size(0), slots, *rows.shape[2:]))
        packed[:, : order.size(1)] = rows.gather(1, order[:, :, None, None].expand(-1, -1, *rows.shape[2:]))
        return packed

    layers = []
    while prompt:
        keys, values = prompt.pop(0)
        layers.append(
            (
                compact(keys, demo_order, demo_slots),
                compact(values, demo_order, demo_slots),
                compact(keys, target_order, round_up(longest + room)),
                compact(values, target_order, round_up(longest + room)),
            )
        )
    return Cache(layers, demo_lengths, target_lengths)
