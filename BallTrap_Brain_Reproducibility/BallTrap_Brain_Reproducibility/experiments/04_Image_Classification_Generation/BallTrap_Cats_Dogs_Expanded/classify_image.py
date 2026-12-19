"""Classify a color image with the compiled Cat/Dog Ball Trap model."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

from ball_trap import load_brain

MODEL_FOLDER = Path(__file__).resolve().parent
WEIGHTS = MODEL_FOLDER / "mobilenet_v3_small-047dcff4.pth"
TOKENS = "ABCDEFGHIJKLMNO"


def load_encoder():
    model = mobilenet_v3_small(weights=None)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.features.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def image_features(model, pixels, batch_size=128):
    """Extract pooled features from uint8 RGB arrays in CIFAR's 32×32 format."""
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    batches = []
    for first in range(0, len(pixels), batch_size):
        values = torch.from_numpy(np.array(pixels[first:first + batch_size], copy=True))
        values = values.permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255)
        values = F.interpolate(values, size=(128, 128), mode="bilinear", align_corners=False)
        values = ((values - mean) / std).contiguous(memory_format=torch.channels_last)
        batches.append(model(values).mean(dim=(2, 3)).numpy())
    return np.concatenate(batches, axis=0)


def encode_features(features, components, offset, edges):
    projected = features @ components.T - offset
    bins = np.sum(projected[:, :, None] >= edges[None, :, :], axis=2)
    return ["".join(TOKENS[rank] for rank in sample) for sample in bins]


def classify_image(image_path):
    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = np.asarray(rgb.resize((32, 32), Image.Resampling.BILINEAR))
    features = image_features(load_encoder(), pixels[None])
    with np.load(MODEL_FOLDER / "feature_quantizer.npz") as quantizer:
        prompt, = encode_features(features, quantizer["components"], quantizer["offset"],
                                  quantizer["edges"])
    brain = load_brain(MODEL_FOLDER / "BallTrap_Cats_Dogs.json.gz")
    return {"C": "cat", "D": "dog", "": "unclassified"}[brain.compute_input(prompt)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(classify_image(args.image))
