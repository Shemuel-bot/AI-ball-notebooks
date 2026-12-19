"""Run the trained TinyStories next-token BallTrap."""
import argparse
from pathlib import Path

import numpy as np
import tiktoken


class BallTrap:
    def __init__(self, brain_path):
        with np.load(brain_path, allow_pickle=False) as model:
            self.emissions = model["emissions"]
            self.destinations = model["destinations"]
            self.offsets = model["offsets"]
            self.directions = model["directions"].astype(np.int64)
            self.to_model = model["gpt2_to_model"]
            self.to_gpt2 = model["model_to_gpt2"]
            self.bos = int(model["bos"])
            self.buckets = int(model["buckets"])
            self.sink = int(model["sink"])
        self.encoder = tiktoken.get_encoding("gpt2")

    def walk(self, node):
        """Follow an address to its deflector. Return an emission if it has one."""
        emitted = -1
        while node != self.sink:
            value = int(self.emissions[node])
            if value >= 0:
                emitted = value
            node = int(self.destinations[node])
        return emitted

    def predict_id(self, context_ids):
        """Return the next GPT-2 token ID. Context consists of GPT-2 token IDs."""
        ids = [int(self.to_model[i]) for i in context_ids[-3:]]
        previous, prior, older = reversed(([self.bos] * 3 + ids)[-3:])
        base = previous * self.buckets
        shift2 = int(self.directions[0, prior])
        shift3 = int(self.directions[1, prior] + self.directions[2, older]) % self.buckets
        addresses = (int(self.offsets[2]) + base + shift3,
                     int(self.offsets[1]) + base + shift2, previous)
        for node in addresses:
            emitted = self.walk(node)
            if emitted >= 0:
                return int(self.to_gpt2[emitted])
        return self.encoder.eot_token

    def generate(self, prompt, max_new_tokens=20):
        context_ids = self.encoder.encode_ordinary(prompt)
        new_ids = []
        for _ in range(max_new_tokens):
            token = self.predict_id(context_ids)
            if token == self.encoder.eot_token:
                break
            context_ids.append(token)
            new_ids.append(token)
        return self.encoder.decode(new_ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--tokens", type=int, default=20)
    parser.add_argument("--brain", type=Path, default=Path(__file__).with_name("brain.npz"))
    args = parser.parse_args()
    model = BallTrap(args.brain)
    print(args.prompt + model.generate(args.prompt, args.tokens))
