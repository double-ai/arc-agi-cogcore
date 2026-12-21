from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lattice import unrank
from programs import MAX_SIDE, cue_field
from torch import Tensor, nn

from arc.grids import END, NEW_LINE, SEPARATOR, START, VOCABULARY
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

HEAD_WIDTH = 64
SYMBOL_CLASSES = (1, 2, 5, VOCABULARY)

State = dict[str, Tensor]
Layouts = dict[str, str]
Groups = list[tuple[Tensor, list[Tensor]]]


class Linear(nn.Module):
    def __init__(self, weight: Tensor, gain: Tensor | None, bias: Tensor | None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("gain", gain)
        self.register_buffer("bias", bias)

    def forward(self, states: Tensor) -> Tensor:
        product = states.double() @ self.weight.T
        if self.gain is not None:
            product = product * self.gain
        product = product.to(states.dtype)
        return product if self.bias is None else product + self.bias


def dense_integers(actions: Tensor, layout: str, inputs: int) -> Tensor:
    blocks = torch.from_numpy(unrank(actions.numpy())).double()
    if layout.endswith("+eighth"):
        blocks = blocks[:, :, 0] + blocks[:, :, 1] * 0.125
    if layout.startswith("interleave"):
        blocks = blocks.transpose(1, 2)
    return blocks.flatten(1)[:, :inputs]


def sparse_integers(state: State, name: str, inputs: int) -> Tensor:
    pointers, columns = state[f"{name}.crow_indices"].long(), state[f"{name}.col_indices"].long()
    values = torch.from_numpy(unrank(state[f"{name}.actions"].numpy())).double().flatten()[: len(columns)]
    rows = torch.repeat_interleave(torch.arange(len(pointers) - 1), pointers.diff())
    weight = torch.zeros(len(pointers) - 1, inputs, dtype=torch.float64)
    return weight.index_put((rows, columns), values, accumulate=True)


def matrix(state: State, name: str, inputs: int, layouts: Layouts) -> Tensor:
    if f"{name}.coordinates" in state:
        coordinates = state[f"{name}.coordinates"].long()
        read = matrix(state, f"{name}.read", len(coordinates), layouts)
        return torch.zeros(len(read), inputs, dtype=torch.float64).index_add(1, coordinates, read)
    if f"{name}.crow_indices" in state:
        return sparse_integers(state, name, inputs)
    if f"{name}.actions" in state:
        return dense_integers(state[f"{name}.actions"], layouts[name], inputs)
    return state[f"{name}.weight"].to(PRECISION).double()


def linear(state: State, name: str, inputs: int, layouts: Layouts) -> Linear:
    owner = f"{name}.read" if f"{name}.coordinates" in state else name
    gain, bias = state.get(f"{owner}.gain"), state.get(f"{owner}.bias")
    return Linear(
        matrix(state, name, inputs, layouts),
        None if gain is None else gain.to(PRECISION).double(),
        None if bias is None else bias.to(PRECISION),
    )


def low_rank(state: State, name: str, inputs: int, layouts: Layouts) -> nn.Sequential:
    down = linear(state, f"{name}.down", inputs, layouts)
    return nn.Sequential(down, linear(state, f"{name}.up", len(down.weight), layouts))


class TokenReader(nn.Module):
    def __init__(self, state: State, name: str, heads: int) -> None:
        super().__init__()
        symbols = torch.arange(VOCABULARY)
        classes = {
            1: torch.zeros_like(symbols),
            2: (symbols >= START).long(),
            5: (symbols - START + 1).clamp_min(0),
            VOCABULARY: symbols,
        }
        readers = [
            state[f"{name}.readers.{size}.weight"][classes[size]]
            for size in SYMBOL_CLASSES
            if f"{name}.readers.{size}.weight" in state
        ]
        pairs = torch.cat(readers, dim=-1).to(PRECISION).unflatten(-1, (-1, 2))
        table = pairs.new_zeros((VOCABULARY, heads * HEAD_WIDTH, 2)).index_copy(1, state[f"{name}.dest"].long(), pairs)
        self.register_buffer("addresses", table.flatten(1))
        self.heads = heads
        self.value_width = VOCABULARY

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        histogram = F.one_hot(tokens, VOCABULARY).to(PRECISION)
        return self.addresses[tokens], histogram.unsqueeze(-2).expand(*tokens.shape, self.heads, VOCABULARY)


class SharedReader(nn.Module):
    def __init__(self, state: State, name: str, heads: int, width: int, layouts: Layouts) -> None:
        super().__init__()
        self.down = linear(state, f"{name}.down", width, layouts)
        self.address = linear(state, f"{name}.up.address", len(self.down.weight), layouts)
        self.heads = heads
        self.value_width = len(self.down.weight)

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        features = self.down(states)
        return self.address(features), features.unsqueeze(-2).expand(*features.shape[:-1], self.heads, -1)


class DenseReader(nn.Module):
    def __init__(self, state: State, name: str, heads: int, width: int, layouts: Layouts) -> None:
        super().__init__()
        self.projection = linear(state, name, width, layouts)
        self.heads = heads
        self.value_width = len(self.projection.weight) // heads - 2 * HEAD_WIDTH

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        addresses, values = self.projection(states).split(
            (2 * self.heads * HEAD_WIDTH, self.heads * self.value_width), dim=-1
        )
        return addresses, values.unflatten(-1, (self.heads, -1))


class TokenGate(nn.Module):
    def __init__(self, state: State, name: str, heads: int) -> None:
        super().__init__()
        modulus, residue, invert = state[f"{name}.rules"].long().unbind(1)
        chosen = (torch.arange(heads) % modulus[:, None] == residue[:, None]) ^ invert[:, None].bool()
        logits = torch.full((VOCABULARY, heads), -torch.inf, dtype=PRECISION)
        logits[START:END] = torch.where(chosen, torch.inf, -torch.inf)
        logits[END] = state[f"{name}.terminal"]
        self.register_buffer("logits", logits)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.logits[tokens]


def attend(queries: Tensor, keys: Tensor, values: Tensor, allowed: Tensor | None = None) -> Tensor:
    scores = torch.einsum("...qhd,...khd->...hqk", queries.double(), keys.double()) * HEAD_WIDTH**-0.5
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    return torch.einsum("...hqk,...khd->...qhd", scores.softmax(dim=-1), values.double()).to(queries.dtype)


class Attention(nn.Module):
    def __init__(self, state: State, name: str, heads: int, width: int, layouts: Layouts) -> None:
        super().__init__()
        if f"{name}.qkv_proj.addresses.dest" in state:
            self.reader = TokenReader(state, f"{name}.qkv_proj.addresses", heads)
            self.gate = TokenGate(state, f"{name}.target_demo_gate", heads)
        else:
            shared = f"{name}.qkv_proj.up.address.actions" in state
            self.reader = (SharedReader if shared else DenseReader)(state, f"{name}.qkv_proj", heads, width, layouts)
            self.gate = linear(state, f"{name}.target_demo_gate", width, layouts)
        build = low_rank if any(key.startswith(f"{name}.out_proj.down.") for key in state) else linear
        self.out = build(state, f"{name}.out_proj", heads * self.reader.value_width, layouts)
        self.rotary = Rotary(HEAD_WIDTH)
        self.heads = heads

    def project(self, source: Tensor, roles: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        addresses, values = self.reader(source)
        queries, keys = addresses.unflatten(-1, (2, self.heads, HEAD_WIDTH)).unbind(-3)
        return self.rotary(queries, roles), self.rotary(keys, roles), values

    def prompt(self, source: Tensor, roles: Tensor, groups: Groups) -> tuple[Tensor, Entry]:
        queries, keys, values = self.project(source, roles)
        gates = self.gate(source).sigmoid().unsqueeze(-1)
        mixed = torch.zeros_like(values)
        for row, (hub, pairs) in enumerate(groups):
            local = attend(queries[row, hub], keys[row, hub], values[row, hub])
            if pairs:
                demos = torch.cat(pairs)
                gate = gates[row, hub]
                local = (1 - gate) * local + gate * attend(queries[row, hub], keys[row, demos], values[row, demos])
            mixed[row, hub] = local
            for pair in pairs:
                visible = torch.cat((pair, hub))
                mixed[row, pair] = attend(queries[row, pair], keys[row, visible], values[row, visible])
        return self.out(mixed.flatten(-2)), (keys, values)

    def extend(self, source: Tensor, roles: Tensor, layer: tuple[Tensor, ...], cache: Cache) -> Tensor:
        queries, keys, values = self.project(source, roles)
        demo_keys, demo_values, target_keys, target_values = layer
        width = source.size(1)
        slots = cache.target_lengths.long()[:, None] + torch.arange(width, device=source.device)[None, :]
        rows = torch.arange(source.size(0), device=source.device)[:, None].expand_as(slots)
        target_keys.index_put_((rows, slots), keys)
        target_values.index_put_((rows, slots), values)
        filled = int(slots.max()) + 1
        causal = torch.arange(filled, device=source.device)[None, None, :] <= slots[:, :, None]
        local = attend(queries, target_keys[:, :filled], target_values[:, :filled], causal[:, None])
        lengths = cache.demo_lengths.long().clamp(min=1)
        present = torch.arange(int(lengths.max()), device=source.device)[None, :] < lengths[:, None]
        demos = attend(
            queries, demo_keys[:, : present.size(1)], demo_values[:, : present.size(1)], present[:, None, None, :]
        )
        gate = self.gate(source).sigmoid().unsqueeze(-1)
        mixed = torch.where((cache.demo_lengths > 0)[:, None, None, None], (1 - gate) * local + gate * demos, local)
        return self.out(mixed.flatten(-2))


class GatedFeedForward(nn.Module):
    def __init__(self, state: State, name: str, width: int, forms: tuple[int, int, int], layouts: Layouts) -> None:
        super().__init__()
        dual, affine, unary = forms
        self.sections = (dual, dual, affine, unary)
        self.fc_in = linear(state, f"{name}.fc_in", width, layouts)
        self.fc_out = linear(state, f"{name}.fc_out", sum(forms), layouts)
        self.skip = low_rank(state, f"{name}.linear_skip", width, layouts)

    def forward(self, states: Tensor) -> Tensor:
        skip = self.skip(states)
        value, gate, affine, unary = self.fc_in(states).split(self.sections, dim=-1)
        return self.fc_out(torch.cat((value * F.silu(gate), affine, F.silu(unary)), dim=-1)) + skip


class PolynomialFeedForward(nn.Module):
    def __init__(self, state: State, name: str, width: int, layouts: Layouts) -> None:
        super().__init__()
        self.lin_down = linear(state, f"{name}.lin_down", width, layouts)
        rank = len(self.lin_down.weight)
        self.lin_up = linear(state, f"{name}.lin_up", rank, layouts) if f"{name}.lin_up.actions" in state else None
        self.out_basis = (
            linear(state, f"{name}.out_basis", rank, layouts) if f"{name}.out_basis.actions" in state else None
        )
        self.register_buffer("bias", state[f"{name}.bias"].to(PRECISION) if f"{name}.bias" in state else None)
        self.nonlinear = f"{name}.scale" in state
        if self.nonlinear:
            self.nl_gate = linear(state, f"{name}.nl_gate", width, layouts)
            self.nl_up = linear(state, f"{name}.nl_up", width, layouts)
            self.nl_out = linear(state, f"{name}.nl_out", len(self.nl_up.weight), layouts)
            for coefficient in ("scale", "c0", "c1", "c2", "c4"):
                self.register_buffer(coefficient, state[f"{name}.{coefficient}"].to(PRECISION))

    def polynomial(self, states: Tensor) -> Tensor:
        t = (self.nl_gate(states) / self.scale.clamp(min=0.5)).clamp(-1.5, 1.5)
        square = t * t
        low = self.c0 + self.c1 * t + self.c2 * (2.0 * square - 1.0)
        return low + self.c4 * (8.0 * square * square - 8.0 * square + 1.0)

    def forward(self, states: Tensor) -> Tensor:
        out = self.lin_down(states)
        if self.lin_up is not None:
            out = self.bias.expand_as(states) + self.lin_up(out)
        if self.nonlinear:
            out = out + self.nl_out(self.polynomial(states) * self.nl_up(states))
        return out if self.out_basis is None else self.out_basis(out)


class Block(nn.Module):
    def __init__(
        self, state: State, name: str, heads: int, width: int, forms: tuple[int, int, int] | None, layouts: Layouts
    ) -> None:
        super().__init__()
        self.register_buffer("hidden_scale", state[f"{name}.hidden_state_scale"].to(PRECISION))
        self.register_buffer("token_scale", state[f"{name}.token_input_skip_scale"].to(PRECISION))
        self.ln_1 = RMSNorm(state[f"{name}.ln_1.weight"].to(PRECISION)) if f"{name}.ln_1.weight" in state else None
        self.attention = Attention(state, f"{name}.attention", heads, width, layouts)
        self.ln_2 = RMSNorm(state[f"{name}.ln_2.weight"].to(PRECISION))
        if forms is None:
            self.ff = PolynomialFeedForward(state, f"{name}.ff", width, layouts)
        else:
            self.ff = GatedFeedForward(state, f"{name}.ff", width, forms, layouts)


Attend = Callable[[int, Attention, Tensor], Tensor]
Cue = Callable[[Tensor], Tensor]


class CogCore(nn.Module):
    def __init__(
        self,
        state: State,
        n_heads: list[int],
        loop_start_layer: int,
        loop_end_layer: int,
        loop_iterations: int,
        n_predict: int,
        ff_forms: dict[str, tuple[int, int, int]],
        layouts: Layouts,
    ) -> None:
        super().__init__()
        embedding = state["token_embedding.weight"].to(PRECISION)
        width = embedding.size(1)
        self.register_buffer("embedding", embedding)
        self.register_buffer("loop_scale", state["loop_input_scale"].to(PRECISION))
        self.input_norm = RMSNorm(state["input_norm.weight"].to(PRECISION))
        self.blocks = nn.ModuleList(
            Block(state, f"blocks.{index}", heads, width, ff_forms.get(str(index)), layouts)
            for index, heads in enumerate(n_heads)
        )
        self.norm = RMSNorm(state["norm.weight"].to(PRECISION))
        self.lm_head = linear(state, "lm_head", width, layouts)
        lens = state["lm_head.weight"].to(PRECISION).float() * self.norm.weight.float()
        self.register_buffer("directions", lens / lens.square().sum(dim=-1, keepdim=True).clamp_min(1e-9))
        self.register_buffer("cue_gain", state["grid_vote.gain"].to(PRECISION).float())
        self.schedule, self.restarts = loop_schedule(len(n_heads), loop_start_layer, loop_end_layer, loop_iterations)
        self.loop_entry = loop_start_layer
        self.draft_width = n_predict

    def cue(self, states: Tensor, tokens: Tensor, cells: Tensor, fields: Tensor) -> Tensor:
        opens, breaks = tokens == SEPARATOR, tokens == NEW_LINE
        column = torch.where(opens | breaks, 0, cells[..., 0] + 1)
        row = torch.where(opens, 0, torch.where(breaks, cells[..., 1] + 1, cells[..., 1]))
        address = row.clamp(0, MAX_SIDE).long() * (MAX_SIDE + 1) + column.clamp(0, MAX_SIDE).long()
        votes = fields.flatten(1).gather(1, address).long()
        use = (votes >= 0) & (row < MAX_SIDE) & (column <= MAX_SIDE)
        scale = states.double().square().mean(dim=-1, keepdim=True).sqrt().float()
        nudged = states + (self.cue_gain * scale * self.directions[votes.clamp_min(0)]).to(states.dtype)
        return torch.where(use.unsqueeze(-1), nudged, states)

    def run(self, tokens: Tensor, attend: Attend, cue: Cue) -> Tensor:
        embedded = self.embedding[tokens]
        states = self.input_norm(embedded)
        entry = states
        for step, index in enumerate(self.schedule):
            if step == self.loop_entry:
                entry = states
            elif step in self.restarts:
                states = states + self.loop_scale * F.rms_norm(entry, entry.shape[-1:])
            if step == len(self.schedule) - 1:
                states = cue(states)
            block = self.blocks[index]
            states = states * block.hidden_scale + embedded * block.token_scale
            states = states + attend(step, block.attention, tokens if block.ln_1 is None else block.ln_1(states))
            states = states + block.ff(block.ln_2(states))
        return self.norm(states)

    def prefill(self, tokens: Tensor, positions: Tensor, valid: Tensor, room: int) -> tuple[Tensor, Tensor, Cache]:
        pair, hub = prompt_groups(tokens, valid)
        demo = valid & ~hub
        groups = [
            (
                hub[row].nonzero().flatten(),
                [(demo[row] & (pair[row] == index)).nonzero().flatten() for index in range(int(pair[row, -1]))],
            )
            for row in range(len(tokens))
        ]
        roles = prompt_roles(positions)
        fields = np.stack([cue_field(row[mask].tolist()) for row, mask in zip(tokens.cpu(), valid.cpu())])
        fields = torch.from_numpy(fields).to(tokens.device)
        prompt: list[Entry] = []

        def attend(step: int, layer: Attention, source: Tensor) -> Tensor:
            attended, entry = layer.prompt(source, roles, groups)
            prompt.append(entry)
            return attended

        def cue(states: Tensor) -> Tensor:
            last = self.cue(states[:, -1:], tokens[:, -1:], positions[:, -1:], fields)
            return torch.cat((states[:, :-1], last), dim=1)

        last = self.run(tokens, attend, cue)[:, -1]
        cache = split_cache(prompt, demo, hub, room)
        cache.fields = fields
        return self.lm_head(last), last, cache

    def extend(self, cache: Cache, tokens: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        roles = target_roles(positions)
        states = self.run(
            tokens,
            lambda step, layer, source: layer.extend(source, roles, cache.layers[step], cache),
            lambda states: self.cue(states, tokens, positions, cache.fields),
        )
        return self.lm_head(states), states

    def draft(self, states: Tensor) -> Tensor:
        colour = self.lm_head(states)[..., :10].argmax(dim=-1, keepdim=True)
        return colour.expand(*colour.shape[:-1], self.draft_width - 1)


def load(directory: Path, device: torch.device) -> CogCore:
    checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    return CogCore(checkpoint["model_state"], **checkpoint["config"]).to(device).eval()
