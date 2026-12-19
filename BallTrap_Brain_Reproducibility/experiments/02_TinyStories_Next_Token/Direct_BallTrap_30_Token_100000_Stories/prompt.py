"""Generate one token at a time through the compiled BallTrapBrain."""
import argparse
from pathlib import Path

from direct_train import BOS, EOS, TOKEN, UNKNOWN, load_model, native_prediction


def generate(brain, words, prompt, limit):
    vocabulary = {token: index for index, token in enumerate(words)}
    history = [BOS] * brain.max_input_len
    history.extend(vocabulary.get(token, UNKNOWN) for token in TOKEN.findall(prompt.casefold()))
    for _ in range(limit):
        token = native_prediction(brain, history[-brain.max_input_len:])
        if token == EOS:
            break
        history.append(token)
        yield words[token]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("direct_balltrap.npz"))
    parser.add_argument("--tokens", type=int, default=20)
    args = parser.parse_args()
    brain, words = load_model(args.model)
    continuation = " ".join(generate(brain, words, args.prompt, args.tokens))
    print(continuation)
