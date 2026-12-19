"""Generate from a trained additive-direction BallTrap snapshot."""
import argparse
from pathlib import Path

from direction_trainer import load_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, default=Path('trained_directions.npz'))
    parser.add_argument('--tokens', type=int, default=1)
    parser.add_argument('prompt')
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error('--tokens must be at least one')
    brain = load_snapshot(args.notebook, args.snapshot)
    context = brain.encode(args.prompt)
    output = []
    for _ in range(args.tokens):
        token = brain.compute_input(context)
        output.append(token)
        if token == '<eos>':
            break
        context.append(brain.token_id[token])
    print(' '.join(output))


if __name__ == '__main__':
    main()
