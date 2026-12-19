"""Shared token and phrase coefficients for a BallTrap next-token walk."""
from time import perf_counter

import numpy as np

from balltrap import BallTrapBrain, TokenizeInput
import trunk

PRIOR_MASS = 20.0
HALF_LIFE = 4.0
CONTEXT_IDS = len(trunk.ALPHABET)
LABEL_IDS = trunk.BOS
POSITION_TERMS = trunk.WIDTH * CONTEXT_IDS
PAIR_TERMS = CONTEXT_IDS**2
TRIPLET_TERMS = CONTEXT_IDS**3


class ScoreDeflectors:
    """Each feature ball emits the identifier of one score contribution."""

    def __init__(self, pair_offsets, triplet_offsets=None):
        self.pair_offsets = pair_offsets
        self.triplet_offsets = triplet_offsets
        self.sink = POSITION_TERMS + PAIR_TERMS + (len(triplet_offsets) - 1 if triplet_offsets is not None else 0)

    def __len__(self):
        return self.sink + 1

    def __getitem__(self, node):
        if not 0 <= node <= self.sink:
            raise IndexError(node)
        if node == self.sink:
            return node, -1
        if node >= POSITION_TERMS:
            pair = node - POSITION_TERMS
            if pair < PAIR_TERMS:
                if self.pair_offsets[pair] == self.pair_offsets[pair + 1]:
                    return self.sink, -1
            elif self.triplet_offsets is not None:
                triplet = pair - PAIR_TERMS
                if self.triplet_offsets[triplet] == self.triplet_offsets[triplet + 1]:
                    return self.sink, -1
        return self.sink, str(node)


class TokenScoreBrain(BallTrapBrain):
    """Sum the polynomial's feature scores, then emit the winning next token."""

    def __init__(self, prior, position_counts, pair_offsets, pair_labels, pair_lifts, mass, half_life,
                 triplet_contexts=None, triplet_offsets=None, triplet_labels=None, triplet_lifts=None):
        self.alphabet = trunk.ALPHABET
        self.index = {symbol: index for index, symbol in enumerate(self.alphabet)}
        self.output = self.alphabet[:LABEL_IDS]
        self.max_input_len = trunk.WIDTH
        self.hash_radius = trunk.WIDTH - 1
        self.cap = 1
        self.ball_energy = 1
        self.triplet_contexts = np.asarray([] if triplet_contexts is None else triplet_contexts, dtype=np.uint32)
        self.triplet_offsets = np.asarray([0] if triplet_offsets is None else triplet_offsets, dtype=np.int32)
        self.triplet_labels = np.asarray([] if triplet_labels is None else triplet_labels, dtype=np.uint16)
        self.triplet_lifts = np.asarray([] if triplet_lifts is None else triplet_lifts, dtype=np.float32)
        self.deflectors_list = ScoreDeflectors(pair_offsets, self.triplet_offsets if len(self.triplet_contexts) else None)
        self.D = len(self.deflectors_list)
        self.bias = np.full(LABEL_IDS, -np.inf, dtype=np.float32)
        np.log(prior, out=self.bias, where=prior > 0)
        lag_weights = np.exp2(-np.arange(trunk.WIDTH, dtype=np.float32) / half_life)
        # The omitted unknown label has zero counts. Use a finite divisor for it.
        scale = np.asarray(mass * prior, dtype=np.float32)
        scale[trunk.UNKNOWN] = 1.0
        self.position_lifts = np.empty(position_counts.shape, dtype=np.float32)
        np.divide(position_counts, scale, out=self.position_lifts)
        np.log1p(self.position_lifts, out=self.position_lifts)
        self.position_lifts *= lag_weights[:, None, None]
        self.pair_offsets = pair_offsets
        self.pair_labels = pair_labels
        self.pair_lifts = pair_lifts

    def start_nodes(self, text):
        ids = [self.index[token] for token in TokenizeInput(text, self.alphabet)][-trunk.WIDTH:]
        ids = [trunk.BOS] * (trunk.WIDTH - len(ids)) + ids
        nodes = [lag * CONTEXT_IDS + token for lag, token in enumerate(reversed(ids))]
        pair = ids[-2] * CONTEXT_IDS + ids[-1]
        nodes.append(POSITION_TERMS + pair)
        triplet = (ids[-3] * CONTEXT_IDS + ids[-2]) * CONTEXT_IDS + ids[-1]
        triplet_pos = int(np.searchsorted(self.triplet_contexts, triplet))
        if triplet_pos < len(self.triplet_contexts) and self.triplet_contexts[triplet_pos] == triplet:
            nodes.append(POSITION_TERMS + PAIR_TERMS + triplet_pos)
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
            elif feature < POSITION_TERMS + PAIR_TERMS:
                pair = feature - POSITION_TERMS
                start, end = self.pair_offsets[pair:pair + 2]
                scores[self.pair_labels[start:end]] += self.pair_lifts[start:end]
            else:
                triplet = feature - POSITION_TERMS - PAIR_TERMS
                start, end = self.triplet_offsets[triplet:triplet + 2]
                scores[self.triplet_labels[start:end]] += self.triplet_lifts[start:end]
        return scores

    def compute_input(self, text):
        return self.output[int(self.walk_scores(text).argmax())]

    def batch_scores(self, windows, use_pairs=True, use_triplets=True):
        scores = np.broadcast_to(self.bias, (len(windows), LABEL_IDS)).copy()
        for lag, token_ids in enumerate(windows.T[::-1]):
            scores += self.position_lifts[lag, token_ids]
        if use_pairs:
            pairs = windows[:, -2].astype(np.int32) * CONTEXT_IDS + windows[:, -1]
            starts, ends = self.pair_offsets[pairs], self.pair_offsets[pairs + 1]
            lengths = ends - starts
            rows = np.repeat(np.arange(len(pairs)), lengths)
            block_offsets = np.cumsum(lengths) - lengths
            positions = np.arange(len(rows)) + np.repeat(starts - block_offsets, lengths)
            scores[rows, self.pair_labels[positions]] += self.pair_lifts[positions]
        if use_pairs and use_triplets and len(self.triplet_contexts):
            triplets = (windows[:, -3].astype(np.uint32) * CONTEXT_IDS + windows[:, -2]) * CONTEXT_IDS + windows[:, -1]
            positions = np.searchsorted(self.triplet_contexts, triplets)
            matched = positions < len(self.triplet_contexts)
            matched_rows = np.flatnonzero(matched)
            positions = positions[matched]
            equal = self.triplet_contexts[positions] == triplets[matched_rows]
            matched_rows, positions = matched_rows[equal], positions[equal]
            if len(positions):
                starts, ends = self.triplet_offsets[positions], self.triplet_offsets[positions + 1]
                lengths = ends - starts
                rows = np.repeat(matched_rows, lengths)
                block_offsets = np.cumsum(lengths) - lengths
                entries = np.arange(len(rows)) + np.repeat(starts - block_offsets, lengths)
                scores[rows, self.triplet_labels[entries]] += self.triplet_lifts[entries]
        return scores


def load(path):
    with np.load(path, allow_pickle=False) as state:
        brain = TokenScoreBrain(
            state["prior"], state["position_counts"], state["pair_offsets"],
            state["pair_labels"], state["pair_lifts"], float(state["mass"]), float(state["half_life"]),
            state["triplet_contexts"] if "triplet_contexts" in state else None,
            state["triplet_offsets"] if "triplet_offsets" in state else None,
            state["triplet_labels"] if "triplet_labels" in state else None,
            state["triplet_lifts"] if "triplet_lifts" in state else None,
        )
        return brain, state["words"].tolist()


def fit_scores(batches, vocabulary, output, *, mass=PRIOR_MASS, half_life=HALF_LIFE):
    started = perf_counter()
    position_counts = np.zeros((trunk.WIDTH, CONTEXT_IDS, LABEL_IDS), dtype=np.uint32)
    packed_pairs = []
    total = stories = eligible = 0
    for windows, labels, target_count, story_count in batches:
        total += target_count
        stories += story_count
        eligible += len(labels)
        for lag, column in enumerate(windows.T[::-1]):
            keys = column.astype(np.int32) * LABEL_IDS + labels
            batch_counts = np.bincount(keys, minlength=CONTEXT_IDS * LABEL_IDS)
            position_counts[lag] += batch_counts.reshape(CONTEXT_IDS, LABEL_IDS).astype(np.uint32)
        pairs = windows[:, -2].astype(np.uint32) * CONTEXT_IDS + windows[:, -1]
        packed_pairs.append(pairs * LABEL_IDS + labels)
    if not eligible:
        raise ValueError("At least one known next-token target is required.")
    assert int(position_counts[0].sum()) == eligible
    prior = position_counts[0].sum(axis=0, dtype=np.float64) + 0.5
    prior[trunk.UNKNOWN] = 0.0
    prior /= prior.sum()
    keys, counts = np.unique(np.concatenate(packed_pairs), return_counts=True)
    pair_ids, pair_labels = np.divmod(keys, LABEL_IDS)
    offsets = np.r_[0, np.bincount(pair_ids, minlength=PAIR_TERMS).cumsum()].astype(np.int32)
    recent_ids = pair_ids % CONTEXT_IDS
    recent_totals = position_counts[0].sum(axis=1)
    recent_probabilities = (
        (position_counts[0, recent_ids, pair_labels] + mass * prior[pair_labels])
        / (recent_totals[recent_ids] + mass)
    )
    pair_lifts = np.log1p(counts / (mass * recent_probabilities)).astype(np.float32)
    fit_seconds = perf_counter() - started

    np.savez_compressed(
        output, words=vocabulary, prior=prior, position_counts=position_counts,
        pair_offsets=offsets, pair_labels=pair_labels.astype(np.uint16), pair_lifts=pair_lifts,
        mass=mass, half_life=half_life,
    )
    return {
        "stories": stories,
        "total_training_targets": total,
        "trained_terms": eligible,
        "smoothing_mass": mass,
        "lag_half_life": half_life,
        "observed_position_features": int(np.count_nonzero(position_counts.any(axis=-1))),
        "observed_pair_features": int(np.count_nonzero(np.diff(offsets))),
        "observed_position_coefficients": int(np.count_nonzero(position_counts)),
        "observed_pair_coefficients": len(pair_labels),
        "count_fit_seconds": fit_seconds,
        "fit_and_save_seconds": perf_counter() - started,
        "checkpoint_bytes": output.stat().st_size,
    }
