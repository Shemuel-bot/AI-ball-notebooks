"""Inference for the three-pass, position-specific two-token BallTrap."""
import numpy as np

from balltrap import BallTrapBrain, TokenizeInput
import trunk

CONTEXT_IDS = len(trunk.ALPHABET)
LABEL_IDS = trunk.BOS
POSITION_TERMS = trunk.WIDTH * CONTEXT_IDS
PAIR_TERMS = CONTEXT_IDS**2


class PairScoreDeflectors:
    def __init__(self, pair_offsets):
        self.pair_offsets = pair_offsets
        self.sink = POSITION_TERMS + len(pair_offsets) - 1

    def __len__(self):
        return self.sink + 1

    def __getitem__(self, node):
        if not 0 <= node <= self.sink:
            raise IndexError(node)
        if node == self.sink:
            return node, -1
        if node >= POSITION_TERMS:
            pair = node - POSITION_TERMS
            if self.pair_offsets[pair] == self.pair_offsets[pair + 1]:
                return self.sink, -1
        return self.sink, str(node)


class PairwiseTokenScoreBrain(BallTrapBrain):
    """Score next tokens from positional tokens plus lag-specific token pairs."""

    def __init__(self, state):
        self.alphabet = trunk.ALPHABET
        self.index = {symbol: i for i, symbol in enumerate(self.alphabet)}
        self.output = self.alphabet[:LABEL_IDS]
        self.max_input_len = trunk.WIDTH
        self.cap = 1
        self.ball_energy = 1
        prior = state["prior"]
        self.bias = np.full(LABEL_IDS, -np.inf, dtype=np.float32)
        np.log(prior, out=self.bias, where=prior > 0)
        mass, half_life = float(state["mass"]), float(state["half_life"])
        scale = np.asarray(mass * prior, dtype=np.float32)
        scale[trunk.UNKNOWN] = 1.0
        self.position_lifts = np.empty(state["position_counts"].shape, dtype=np.float32)
        np.divide(state["position_counts"], scale, out=self.position_lifts)
        np.log1p(self.position_lifts, out=self.position_lifts)
        self.position_lifts *= np.exp2(-np.arange(trunk.WIDTH, dtype=np.float32) / half_life)[:, None, None]
        self.pair_offsets = state["pair_offsets"]
        self.pair_labels = state["pair_labels"]
        self.pair_lifts = state["pair_lifts"]
        self.pair_lags = tuple(int(x) for x in state["pair_lags"])
        self.deflectors_list = PairScoreDeflectors(self.pair_offsets)
        self.D = len(self.deflectors_list)

    def start_nodes(self, text):
        ids = [self.index[token] for token in TokenizeInput(text, self.alphabet)][-trunk.WIDTH:]
        ids = [trunk.BOS] * (trunk.WIDTH - len(ids)) + ids
        nodes = [lag * CONTEXT_IDS + token for lag, token in enumerate(reversed(ids))]
        for slot, lag in enumerate(self.pair_lags):
            pair = slot * PAIR_TERMS + ids[-1 - lag] * CONTEXT_IDS + ids[-1]
            nodes.append(POSITION_TERMS + pair)
        return nodes

    def walk_scores(self, text):
        scores = self.bias.copy()
        for node in self.start_nodes(text):
            feature = self.walk(node)
            if not feature:
                continue
            feature = int(feature)
            if feature < POSITION_TERMS:
                lag, token = divmod(feature, CONTEXT_IDS)
                scores += self.position_lifts[lag, token]
            else:
                pair = feature - POSITION_TERMS
                start, end = self.pair_offsets[pair:pair + 2]
                scores[self.pair_labels[start:end]] += self.pair_lifts[start:end]
        return scores

    def compute_input(self, text):
        return self.output[int(self.walk_scores(text).argmax())]

    def batch_scores(self, windows):
        scores = np.broadcast_to(self.bias, (len(windows), LABEL_IDS)).copy()
        for lag, token_ids in enumerate(windows.T[::-1]):
            scores += self.position_lifts[lag, token_ids]
        for slot, lag in enumerate(self.pair_lags):
            pair = slot * PAIR_TERMS + windows[:, -1 - lag].astype(np.int32) * CONTEXT_IDS + windows[:, -1]
            starts, ends = self.pair_offsets[pair], self.pair_offsets[pair + 1]
            lengths = ends - starts
            rows = np.repeat(np.arange(len(pair)), lengths)
            block_offsets = np.cumsum(lengths) - lengths
            positions = np.arange(len(rows)) + np.repeat(starts - block_offsets, lengths)
            scores[rows, self.pair_labels[positions]] += self.pair_lifts[positions]
        return scores


def load(path):
    with np.load(path, allow_pickle=False) as state:
        brain = PairwiseTokenScoreBrain(state)
        return brain, state["words"].tolist()
