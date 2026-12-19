"""Generate a next-token continuation with the expanded-pair BallTrap."""
import argparse
from pathlib import Path

import numpy as np

from pairwise_token_scores import load
from story_model import prompt_ids
import trunk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=360)
    args = parser.parse_args()
    brain, vocabulary = load(args.model)
    vocab = {word: i for i, word in enumerate(vocabulary)}
    context = prompt_ids(args.prompt, vocab).tolist()
    generated = []
    for _ in range(args.max_tokens):
        token = trunk.native_prediction(brain, np.asarray(context, dtype=np.uint16))
        if token == trunk.EOS:
            break
        generated.append(vocabulary[token])
        context = context[1:] + [token]
    print(" ".join(generated))


if __name__ == "__main__":
    main()
