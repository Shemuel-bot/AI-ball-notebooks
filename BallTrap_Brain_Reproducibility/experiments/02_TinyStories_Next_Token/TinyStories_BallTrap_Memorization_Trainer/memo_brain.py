"""Query the trained 100-token BallTrap memorization bank."""
import argparse
from pathlib import Path
import sys

import numpy as np
import tiktoken

WINDOW, BOS, MASK = 100, 4096, (1 << 64) - 1
BASE1, BASE2 = 1315423911, 1099511628211
ROW_DTYPE = np.dtype([("a", "<u8"), ("b", "<u8")])


class MemoryBank:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.to_model = np.fromfile(self.directory / "gpt2_to_model.u16", dtype="<u2")
        self.to_gpt2 = np.full(BOS, -1, dtype=np.int32)
        retained = np.flatnonzero(self.to_model != 1)
        self.to_gpt2[self.to_model[retained]] = retained
        self.tables = {}
        self.eos = int(self.to_gpt2[0])
        for partition in range(64):
            if not (self.directory / f"memo{partition}.bin").is_file():
                raise FileNotFoundError(f"Missing bank partition {partition}. Train or restore the model first.")

    def fingerprint(self, raw_history):
        symbols = []
        for raw_id in reversed(raw_history[-WINDOW:]):
            if raw_id == self.eos:
                break
            symbols.append(int(self.to_model[raw_id]) + 1)
        padding = WINDOW - len(symbols)
        a = b = 0
        for _ in range(padding):
            a = (a * BASE1 + BOS + 1) & MASK
            b = (b * BASE2 + BOS + 1) & MASK
        for value in reversed(symbols):
            a = (a * BASE1 + value) & MASK
            b = (b * BASE2 + value) & MASK
        return a, b & ((1 << 48) - 1)

    def lookup(self, raw_history):
        a, b = self.fingerprint(raw_history)
        partition = (a ^ (a >> 23) ^ (a >> 41)) & 63
        if partition not in self.tables:
            path = self.directory / f"memo{partition}.bin"
            rows = np.memmap(path,mode="r",dtype=ROW_DTYPE) if path.stat().st_size else np.empty(0,dtype=ROW_DTYPE)
            self.tables[partition] = rows
        rows = self.tables[partition]
        lower, upper = 0, len(rows)
        while lower < upper:
            mid = (lower + upper) // 2
            row = rows[mid]
            key = int(row["a"]), int(row["b"]) >> 16
            if key < (a, b):
                lower = mid + 1
            else:
                upper = mid
        if lower == len(rows):
            return None
        row = rows[lower]
        if int(row["a"]) != a or int(row["b"]) >> 16 != b:
            return None
        return int(self.to_gpt2[int(row["b"]) & 65535])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--bank", type=Path, default=Path(__file__).with_name("bank"))
    parser.add_argument("--base", type=Path, help="folder of the extracted Context100 model, for fallback")
    parser.add_argument("--tokens", type=int, default=1)
    args = parser.parse_args()
    encoder = tiktoken.get_encoding("gpt2")
    memory = MemoryBank(args.bank)
    fallback = None
    if args.base is not None:
        sys.path.insert(0, str(args.base.resolve()))
        from story import StoryBrain
        fallback = StoryBrain(args.base / "story_brain.npz")
        if not np.array_equal(fallback.to_model,memory.to_model):
            raise ValueError("The fallback and memorization bank use different vocabularies.")
    history = encoder.encode_ordinary(args.prompt)
    emitted = []
    for _ in range(args.tokens):
        prediction = memory.lookup(history)
        if prediction is None:
            if fallback is None:
                break
            prediction = fallback.predict_id(history)
        if prediction == encoder.eot_token:
            break
        history.append(prediction)
        emitted.append(prediction)
    print(args.prompt + encoder.decode(emitted))
