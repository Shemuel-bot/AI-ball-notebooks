"""Binary image diffusion with a compiled Ball Trap pixel denoiser."""
from pathlib import Path

import numpy as np
from PIL import Image

from ball_trap import load_brain

STEPS = 12
BETA = np.r_[0.0, np.linspace(0.045, 0.24, STEPS - 1), 0.5]
RETENTION = np.cumprod(1.0 - 2.0 * BETA)
NEIGHBORS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
CARDINAL = (1, 3, 4, 6)
LOCAL_BUCKETS = 128


def alphabet_for(groups):
    # The first block uniquely identifies a class and a pixel position.
    return [chr(0xE000 + i) for i in range(groups)] + list("ABCDqrst01")


def token_ids(group, time, patch, center, groups):
    stage = np.minimum((np.asarray(time) - 1) // 3, 3)
    count = np.minimum(np.asarray(patch).sum(axis=-1) // 2, 3)
    tokens = np.column_stack((group, groups + stage, groups + 4 + count,
                              groups + 8 + patch[:, CARDINAL], groups + 8 + center))
    return tokens.astype(np.int64, copy=False)


def reverse_probability(clean_probability, noisy, step):
    """Marginalize the exact binary reverse posterior over the two clean bits."""
    def one_given_clean(clean):
        prior = 0.5 + (clean - 0.5) * RETENTION[step - 1]
        likely_1 = np.where(noisy, 1 - BETA[step], BETA[step])
        likely_0 = np.where(noisy, BETA[step], 1 - BETA[step])
        return prior * likely_1 / (prior * likely_1 + (1 - prior) * likely_0)

    zero, one = one_given_clean(0), one_given_clean(1)
    return zero + clean_probability * (one - zero)


class Diffusion:
    def __init__(self, checkpoint):
        folder = Path(__file__).resolve().parent
        self.model = load_brain(folder / f"{checkpoint}.json.gz")
        with np.load(folder / f"{checkpoint}.npz") as data:
            self.ones = data["ones"]
            self.counts = data["counts"]
            self.prior = data["prior"]
            self.side = int(data["side"])
        self.groups = self.prior.size
        self.direction = self.model.hash_directions[:self.model.hash_radius]
        final_slot = (self.model.max_input_len - 1) * self.model.local_D
        self.hard_table = np.array(
            [self.model.walk(final_slot + bucket) for bucket in range(self.model.local_D)]
        ) == "1"

    def addresses(self, ids):
        columns = np.arange(ids.shape[1] - 1)
        offsets = self.direction[columns[None, :], ids[:, :-1]].sum(axis=1)
        return (offsets + self.model.hash_start_positions[ids[:, -1]]) % self.model.local_D

    def sample(self, labels, seed, mode="posterior", return_steps=False):
        labels = np.asarray(labels, dtype=np.int64).reshape(-1, 1, 1)
        rng = np.random.default_rng(seed)
        pixels = rng.integers(0, 2, size=(len(labels), self.side, self.side), dtype=np.uint8).astype(bool)
        groups = (labels * self.side**2 + np.arange(self.side**2).reshape(self.side, self.side)).ravel()
        states = [pixels.copy()] if return_steps else []
        for t in range(STEPS, 0, -1):
            padded = np.pad(pixels, ((0, 0), (1, 1), (1, 1)))
            neighbors = np.column_stack([
                padded[:, 1 + dy:1 + dy + self.side, 1 + dx:1 + dx + self.side].ravel()
                for dy, dx in NEIGHBORS
            ]).astype(np.int64)
            ids = token_ids(groups, np.full(len(groups), t), neighbors,
                            pixels.ravel().astype(np.int64), self.groups)
            if mode == "prior":
                p_clean = self.prior[groups]
            elif mode == "hard":
                p_clean = self.hard_table[self.addresses(ids)].astype(float)
            else:
                landing = self.addresses(ids)
                p_clean = (self.ones[landing] + 6 * self.prior[groups]) / (self.counts[landing] + 6)
            p = reverse_probability(p_clean, pixels.ravel(), t)
            pixels = (rng.random(len(p)) < p).reshape(pixels.shape)
            if return_steps:
                states.append(pixels.copy())
        return (pixels, states) if return_steps else pixels


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=("digits", "dogs"))
    parser.add_argument("label", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default=66, type=int)
    parser.add_argument("--mode", default="posterior", choices=("posterior", "hard", "prior"))
    args = parser.parse_args()
    model = Diffusion(args.checkpoint)
    if not 0 <= args.label < model.groups // model.side**2:
        parser.error("The label is outside the checkpoint's supported classes.")
    sample, = model.sample([args.label], args.seed, args.mode)
    Image.fromarray(np.where(sample, 32, 248).astype(np.uint8)).resize(
        (256, 256), Image.Resampling.NEAREST,
    ).save(args.output)
