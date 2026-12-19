"""Render a shape using pixels predicted by a compiled Ball Trap model."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ball_trap import load_brain

SIDE = 16
SHAPES = ("circle", "square", "diamond")
RADII = (2, 3, 4, 5)
CHECKPOINT = Path(__file__).with_name("BallTrap_Shape_Generator.json.gz")


def pixel_prompt(shape, radius, dx, dy):
    return f"<shape:{shape}><radius:{radius}><x:{dx}><y:{dy}>"


def generate(shape, radius, center_x, center_y, brain=None):
    if shape not in SHAPES:
        raise ValueError("Choose circle, square, or diamond.")
    if radius not in RADII or not (3 <= center_x <= 12 and 3 <= center_y <= 12):
        raise ValueError("Choose a radius from 2 through 5 and center coordinates from 3 through 12.")
    if brain is None:
        brain = load_brain(CHECKPOINT)
    pixels = [
        brain.compute_input(pixel_prompt(shape, radius, abs(x - center_x), abs(y - center_y))) == "1"
        for y in range(SIDE) for x in range(SIDE)
    ]
    return np.array(pixels, dtype=np.uint8).reshape(SIDE, SIDE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=SHAPES)
    parser.add_argument("radius", type=int, choices=RADII)
    parser.add_argument("center_x", type=int, choices=range(3, 13))
    parser.add_argument("center_y", type=int, choices=range(3, 13))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pixels = generate(args.shape, args.radius, args.center_x, args.center_y)
    Image.fromarray(pixels * 255).resize((256, 256), Image.Resampling.NEAREST).save(args.output)
