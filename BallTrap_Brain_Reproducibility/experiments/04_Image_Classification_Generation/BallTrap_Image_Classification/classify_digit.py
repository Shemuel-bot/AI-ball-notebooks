"""Classify centered 8×8 grayscale digits in the scikit-learn digits format."""
from pathlib import Path

import numpy as np

from ball_trap import load_brain

MODEL_FOLDER = Path(__file__).resolve().parent
ALPHABET = "ABCDEFGHIJKLMNOPQ"


def encode_digit(pixels, encoder):
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.shape != (8, 8) or not np.all(np.isfinite(pixels) & (pixels >= 0) & (pixels <= 16)):
        raise ValueError("Use an 8×8 array of grayscale intensities in the range 0–16.")
    projection = pixels.reshape(1, 64) @ encoder["components"].T - encoder["offset"]
    bins = np.sum(projection.reshape(-1, 1) >= encoder["edges"], axis=1)
    return "".join(ALPHABET[int(i)] for i in bins)


def classify_digit(pixels):
    with np.load(MODEL_FOLDER / "digit_encoder.npz") as encoder:
        encoded = encode_digit(pixels, encoder)
    brain = load_brain(MODEL_FOLDER / "BallTrap_Digits.json.gz")
    prediction = brain.compute_input(encoded)
    return int(prediction) if prediction else None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="An 8×8 NumPy .npy grayscale array")
    args = parser.parse_args()
    print(classify_digit(np.load(args.image)))
