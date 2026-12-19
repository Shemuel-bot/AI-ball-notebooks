"""A causal attention head chooses a starting node for the native BallTrap walk."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

import trunk
from balltrap import BallTrapBrain, TokenizeInput

LAGS = (3, 7, 15, 23)
ROUTES = len(LAGS) + 1
ADDRESS_BITS = 33
BANK_WIDTH = 1 << ADDRESS_BITS
WORD_BITS = 11
HEAD_WIDTH = 32
WIDTH = 30


def route_addresses(windows, lag):
    # Exact triple of a distant word and the final two observed words.
    return ((windows[:, -1-lag].astype(np.uint64) << (2 * WORD_BITS))
            | (windows[:, -2].astype(np.uint64) << WORD_BITS) | windows[:, -1].astype(np.uint64))


def candidate_predictions(windows, base, experts):
    predictions = np.repeat(base[:, None], ROUTES, axis=1)
    available = np.ones_like(predictions, dtype=bool)
    for route, (lag, (buckets, tokens)) in enumerate(zip(LAGS, experts), start=1):
        keys = route_addresses(windows, lag)
        rows = np.searchsorted(buckets, keys).clip(max=len(buckets) - 1)
        present = (buckets[rows] == keys) & (windows[:, -1-lag] != trunk.BOS)
        available[:, route] = present
        predictions[present, route] = tokens[rows[present]]
    return predictions, available


class AttentionHead(nn.Module):
    def __init__(self, context, *, uniform=False):
        super().__init__()
        self.context = context
        self.uniform = uniform
        self.words = nn.Embedding(trunk.BOS + 1, HEAD_WIDTH)
        self.positions = nn.Parameter(torch.zeros(context, HEAD_WIDTH))
        self.query = nn.Linear(HEAD_WIDTH, HEAD_WIDTH, bias=False)
        self.key = nn.Linear(HEAD_WIDTH, HEAD_WIDTH, bias=False)
        self.value = nn.Linear(HEAD_WIDTH, HEAD_WIDTH, bias=False)
        self.router = nn.Linear(2 * HEAD_WIDTH, ROUTES)

    def forward(self, windows, available, *, return_weights=False):
        ids = windows[:, -self.context:]
        embedded = self.words(ids) + self.positions
        query = self.query(embedded[:, -1])
        if self.uniform:
            scores = torch.zeros_like(ids, dtype=embedded.dtype)
        else:
            keys = self.key(embedded)
            scores = (query[:, None, :] * keys).sum(dim=-1) / HEAD_WIDTH ** 0.5
        # A completely empty context uses the final BOS symbol.
        padding = ids == trunk.BOS
        padding[:, -1] = False
        attention = scores.masked_fill(padding, -torch.inf).softmax(dim=-1)
        values = self.value(embedded)
        summary = (attention[:, :, None] * values).sum(dim=1)
        logits = self.router(torch.cat((query, summary), dim=1))
        logits = logits.masked_fill(~available, -torch.inf)
        return (logits, attention) if return_weights else logits


def save_head(path, model, bias):
    arrays = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    np.savez_compressed(path, context=model.context, uniform=model.uniform, fallback_bias=bias, **arrays)


def load_head(path):
    with np.load(path, allow_pickle=False) as data:
        model = AttentionHead(int(data["context"]), uniform=bool(data["uniform"]) if "uniform" in data else False)
        model.load_state_dict({name: torch.from_numpy(data[name]) for name in model.state_dict()})
        return model.eval(), float(data["fallback_bias"])


class RoutedDeflectors:
    """Append sparse emitting routes to an existing native deflector field."""
    def __init__(self, base, experts):
        self.base = base
        self.experts = experts
        self.offset = len(base)
        self.sink = self.offset + len(experts) * BANK_WIDTH + 2

    def __len__(self):
        return self.sink + 1

    def __getitem__(self, node):
        if not 0 <= node < len(self):
            raise IndexError(node)
        if node < self.offset:
            return self.base[node]
        if node < self.sink - 2:
            route, key = divmod(node - self.offset, BANK_WIDTH)
            buckets, tokens = self.experts[route]
            index = buckets.searchsorted(np.uint64(key))
            if index < len(buckets) and buckets[index] == key:
                return self.sink, trunk.ALPHABET[tokens[index]]
        return node, -1


class AttentionBallTrap(BallTrapBrain):
    def __init__(self, base, experts, head, bias):
        self.__dict__.update(base.__dict__)
        self.experts = experts
        self.head = head
        self.fallback_bias = bias
        self.deflectors_list = RoutedDeflectors(base.deflectors_list, experts)
        self.D = len(self.deflectors_list)

    def start_nodes(self, input):
        ids = [self.index[token] for token in TokenizeInput(input, self.alphabet)]
        recent = ids[-WIDTH:]
        window = np.array([[trunk.BOS] * (WIDTH-len(recent)) + recent], dtype=np.uint16)
        _, available = candidate_predictions(window, np.zeros(1, dtype=np.int16), self.experts)
        with torch.inference_mode():
            logits = self.head(torch.from_numpy(window.astype(np.int64)), torch.from_numpy(available))
            logits[0, 0] += self.fallback_bias
            route = int(logits.argmax())
        if route == 0:
            padded = "".join(trunk.ALPHABET[token] for token in window[0])
            return super().start_nodes(padded)
        key = int(route_addresses(window, LAGS[route-1])[0])
        return [self.deflectors_list.offset + (route-1) * BANK_WIDTH + key]


def load_experts(path):
    with np.load(path, allow_pickle=False) as data:
        return [(data[f"keys_{lag}"], data[f"tokens_{lag}"]) for lag in LAGS]


def load_brain(folder, context=30, *, uniform=False):
    folder = Path(folder)
    base, words = trunk.load_model(folder / "trunk.npz")
    experts = load_experts(folder / "experts.npz")
    head, bias = load_head(folder / (f"uniform_{context}.npz" if uniform else f"attention_{context}.npz"))
    return AttentionBallTrap(base, experts, head, bias), words
