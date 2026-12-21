from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from arc.grids import VOCABULARY
from arc.layers import (
    PRECISION,
    Cache,
    Entry,
    RMSNorm,
    Rotary,
    loop_schedule,
    prompt_groups,
    prompt_roles,
    split_cache,
    target_roles,
)


def attention(queries: Tensor, keys: Tensor, values: Tensor, allowed: Tensor) -> Tensor:
    attended = F.scaled_dot_product_attention(
        queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2), attn_mask=allowed
    )
    return attended.transpose(1, 2)


def cached_attention(queries: Tensor, keys: Tensor, values: Tensor, lengths: Tensor, causal: bool) -> Tensor:
    slots = torch.arange(keys.size(1), device=queries.device)
    allowed = slots[None, None, :] < lengths.long()[:, None, None]
    if causal:
        steps = torch.arange(queries.size(1), device=queries.device)
        allowed = allowed & (slots[None, None, :] <= (lengths.long()[:, None] - queries.size(1) + steps)[:, :, None])
    return attention(queries, keys, values, allowed[:, None])


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, value_gate: bool) -> None:
        super().__init__()
        self.heads = heads
        self.qkv_proj = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.target_demo_gate = nn.Linear(width, heads)
        if value_gate:
            self.value_embed_gate = nn.Linear(32, heads, bias=False)
        self.rope = Rotary(width // heads)

    def project(self, states: Tensor, roles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        queries, keys, values = self.qkv_proj(states).unflatten(-1, (3, self.heads, -1)).unbind(-3)
        return self.rope(queries, roles), self.rope(keys, roles), values

    def prompt(self, states: Tensor, roles: Tensor, bias: Tensor, demo: Tensor) -> tuple[Tensor, Entry]:
        queries, keys, values = self.project(states, roles)
        demo_keys = demo[:, None, None, :]
        demo_bias = bias.masked_fill(~demo_keys, float("-inf"))
        everything = attention(queries, keys, values, bias)
        local = attention(queries, keys, values, bias.masked_fill(demo_keys, float("-inf")))
        demos = attention(queries, keys, values, demo_bias)
        gate = self.target_demo_gate(states).sigmoid().unsqueeze(-1)
        gate = torch.where(torch.isfinite(demo_bias).any(dim=-1)[:, 0, :, None, None], gate, torch.zeros_like(gate))
        mixed = torch.where(demo[:, :, None, None], everything, (1 - gate) * local + gate * demos)
        return self.out_proj(mixed.flatten(-2)), (keys, values)

    def extend(self, states: Tensor, roles: Tensor, layer: tuple[Tensor, ...], cache: Cache) -> Tensor:
        queries, keys, values = self.project(states, roles)
        demo_keys, demo_values, target_keys, target_values = layer
        slots = cache.target_lengths.long()[:, None] + torch.arange(states.size(1), device=states.device)[None, :]
        rows = torch.arange(states.size(0), device=states.device)[:, None].expand_as(slots)
        target_keys.index_put_((rows, slots), keys)
        target_values.index_put_((rows, slots), values)
        local = cached_attention(queries, target_keys, target_values, cache.target_lengths + states.size(1), True)
        demos = cached_attention(queries, demo_keys, demo_values, cache.demo_lengths.clamp(min=1), False)
        gate = self.target_demo_gate(states).sigmoid().unsqueeze(-1)
        mixed = torch.where((cache.demo_lengths > 0)[:, None, None, None], (1 - gate) * local + gate * demos, local)
        return self.out_proj(mixed.flatten(-2))


class FeedForward(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.fc_in = nn.Linear(width, 2 * hidden)
        self.fc_out = nn.Linear(hidden, width)

    def forward(self, states: Tensor) -> Tensor:
        value, gate = self.fc_in(states).chunk(2, dim=-1)
        return self.fc_out(value * F.silu(gate))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, value_gate: bool) -> None:
        super().__init__()
        self.hidden_state_scale = nn.Parameter(torch.tensor(1.0))
        self.token_input_skip_scale = nn.Parameter(torch.tensor(0.0))
        self.example_input_skip_scale = nn.Parameter(torch.tensor(0.0))
        self.ln_1 = RMSNorm(torch.ones(width))
        self.attention = Attention(width, heads, value_gate)
        self.ln_2 = RMSNorm(torch.ones(width))
        self.ff = FeedForward(width, hidden)


Attend = Callable[[int, Attention, Tensor], Tensor]


class Transformer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        loop_start_layer: int,
        loop_end_layer: int,
        loop_iterations: int,
        n_predict: int,
    ) -> None:
        super().__init__()
        self.example_gate_logit = nn.Parameter(torch.tensor(-2.0))
        self.loop_input_scale = nn.Parameter(torch.tensor(0.0))
        self.token_embedding = nn.Embedding(VOCABULARY, d_model)
        self.input_norm = RMSNorm(torch.ones(d_model))
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, d_ff, value_gate=index % 2 == (n_layers - 1) % 2) for index in range(n_layers)
        )
        self.norm = RMSNorm(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, VOCABULARY, bias=False)
        self.lm_head_mtp = nn.ModuleList(nn.Linear(d_model, VOCABULARY, bias=False) for _ in range(n_predict - 1))
        self.schedule, self.restarts = loop_schedule(n_layers, loop_start_layer, loop_end_layer, loop_iterations)
        self.loop_entry = loop_start_layer
        self.draft_width = n_predict

    def run(self, tokens: Tensor, attend: Attend, keep: Tensor | None = None) -> Tensor:
        embedded = self.token_embedding(tokens)
        states = self.input_norm(embedded)
        entry = states
        for step, index in enumerate(self.schedule):
            if step == self.loop_entry:
                entry = states
            elif step in self.restarts:
                states = states + self.loop_input_scale * F.rms_norm(entry, entry.shape[-1:])
            block = self.blocks[index]
            states = states * block.hidden_state_scale + embedded * block.token_input_skip_scale
            states = states + attend(step, block.attention, block.ln_1(states))
            states = states + block.ff(block.ln_2(states))
            if keep is not None:
                states = states * keep
        return self.norm(states)

    def prefill(self, tokens: Tensor, positions: Tensor, valid: Tensor, room: int) -> tuple[Tensor, Tensor, Cache]:
        pair, hub = prompt_groups(tokens, valid)
        allowed = (hub[:, :, None] | hub[:, None, :] | (pair[:, :, None] == pair[:, None, :])) & valid[:, None, :]
        bias = torch.zeros(allowed.shape, dtype=PRECISION, device=tokens.device).masked_fill(~allowed, float("-inf"))[
            :, None
        ]
        roles = prompt_roles(positions)
        demo = valid & ~hub
        prompt: list[Entry] = []

        def attend(step: int, layer: Attention, states: Tensor) -> Tensor:
            attended, entry = layer.prompt(states, roles, bias, demo)
            prompt.append(entry)
            return attended

        last = self.run(tokens, attend, None if bool(valid.all()) else valid[..., None])[:, -1]
        return self.lm_head(last), last, split_cache(prompt, demo, hub, room)

    def extend(self, cache: Cache, tokens: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        roles = target_roles(positions)
        states = self.run(tokens, lambda step, layer, states: layer.extend(states, roles, cache.layers[step], cache))
        return self.lm_head(states), states

    def draft(self, states: Tensor) -> Tensor:
        return torch.stack([head(states).argmax(dim=-1) for head in self.lm_head_mtp], dim=-1)


def load(directory: Path, device: torch.device) -> Transformer:
    checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model = Transformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device=device, dtype=PRECISION).eval()
