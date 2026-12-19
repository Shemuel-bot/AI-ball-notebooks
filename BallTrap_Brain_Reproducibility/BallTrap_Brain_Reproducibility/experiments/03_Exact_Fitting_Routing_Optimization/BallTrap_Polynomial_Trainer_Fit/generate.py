"""Continue a story with the compiled BallTrap next-token walk."""
import argparse
from pathlib import Path

from story_model import prompt_ids
import trunk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=360)
    parser.add_argument("--scoring", choices=("address", "token"), default="address")
    args = parser.parse_args()
    if args.max_tokens < 0:
        parser.error("--max-tokens must be nonnegative")
    if args.scoring == "token":
        from token_scores import load
    else:
        load = trunk.load_model
    brain, vocabulary = load(args.model)
    vocab = {word: index for index, word in enumerate(vocabulary)}
    context = prompt_ids(args.prompt, vocab).tolist()
    answer = []
    for _ in range(args.max_tokens):
        prediction = trunk.native_prediction(brain, context)
        if prediction == trunk.EOS:
            break
        answer.append(vocabulary[prediction])
        context = context[1:] + [prediction]
    print(" ".join(answer))


if __name__ == "__main__":
    main()
