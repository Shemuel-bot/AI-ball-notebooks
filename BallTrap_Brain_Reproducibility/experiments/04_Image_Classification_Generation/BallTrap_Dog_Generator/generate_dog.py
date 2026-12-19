"""Render a pixel-art dog with the compiled Ball Trap models."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ball_trap import load_brain

SIDE = 24
EARS = ("floppy", "pointed", "rounded")
EXPRESSIONS = ("happy", "sleepy", "curious")
CHECKPOINT = Path(__file__).with_name("BallTrap_Dog_Generator.json.gz")
PALETTES = {
    "golden": ("#f4ede1", "#332321", "#c88342", "#f0b966", "#ffe3ae", "#95522d", "#dc9282",
               "#27807c", "#8bd5cd", "#fff8e7", "#e45c70"),
    "gray": ("#edefef", "#292d38", "#657481", "#9eabb0", "#e4e0dc", "#465665", "#b68792",
             "#93518b", "#e3acda", "#fffcf3", "#e45c70"),
    "chocolate": ("#f6eee7", "#251816", "#8e5639", "#bd8252", "#edc597", "#674132", "#d49387",
                  "#4268ab", "#a6c4ed", "#fffbec", "#e45c70"),
}
SYMBOLS = "0123456789A"


def layer_prompt(style, x, y):
    return f"<{style}><x{x}><y{y}>"


def generate(ears, expression, coat, brain=None):
    if ears not in EARS or expression not in EXPRESSIONS or coat not in PALETTES:
        raise ValueError("Use a supported ear style, expression, and coat color.")
    model = load_brain(CHECKPOINT) if brain is None else brain
    palette = np.array([tuple(bytes.fromhex(c[1:])) for c in PALETTES[coat]], dtype=np.uint8)
    image = np.zeros((SIDE, SIDE), dtype=np.uint8)
    for y in range(SIDE):
        for x in range(SIDE // 2):
            base = model.compute_input(layer_prompt(f"ears-{ears}", x, y))
            detail = model.compute_input(layer_prompt(f"face-{expression}", x, y))
            color = detail if detail not in ("", "0") else base or "0"
            image[y, x] = image[y, SIDE - 1 - x] = SYMBOLS.index(color)
    return Image.fromarray(palette[image])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ears", choices=EARS)
    parser.add_argument("expression", choices=EXPRESSIONS)
    parser.add_argument("coat", choices=PALETTES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image = generate(args.ears, args.expression, args.coat)
    image.resize((384, 384), Image.Resampling.NEAREST).save(args.output)
