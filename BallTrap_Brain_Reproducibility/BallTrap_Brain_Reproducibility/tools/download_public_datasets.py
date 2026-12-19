"""Fetch public upstream datasets into the excluded data_cache directory.

The generated files are public upstream samples, not claimed to match
historical custom splits. See DATASETS.md for recovering exact artifacts.
"""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
HF_REPOS = {
    "tinystories": "roneneldan/TinyStories",
    "math": "qwedsacf/competition_math",
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["tinystories", "math", "cifar10", "digits", "mobilenet"])
    p.add_argument("--out", type=Path, default=ROOT / "data_cache")
    p.add_argument("--split", default="train")
    p.add_argument("--revision", default="main", help="HF branch/tag/commit; resolved commit is recorded")
    p.add_argument("--limit", type=int, help="Maximum exported HF rows; omit for all rows")
    p.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    out = a.out / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": a.dataset, "downloaded_utc": datetime.now(timezone.utc).isoformat()}
    if a.dataset in HF_REPOS:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        repo = HF_REPOS[a.dataset]
        resolved = HfApi().dataset_info(repo, revision=a.revision).sha
        ds = load_dataset(repo, split=a.split, streaming=True, revision=resolved)
        target = out / f"{a.split}.{a.format}"
        if target.exists() and not a.overwrite:
            raise FileExistsError(f"{target}; pass --overwrite to replace")
        count = 0
        with target.open("w", encoding="utf-8", newline="") as f:
            writer = None
            for row in ds:
                if a.limit is not None and count >= a.limit:
                    break
                if a.format == "jsonl":
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                        writer.writeheader()
                    writer.writerow(row)
                count += 1
        meta.update(repo=repo, revision=resolved, split=a.split, rows=count, output=target.name)
    elif a.dataset == "cifar10":
        from torchvision.datasets import CIFAR10
        train = CIFAR10(root=str(out), train=True, download=True)
        test = CIFAR10(root=str(out), train=False, download=True)
        meta.update(source="https://www.cs.toronto.edu/~kriz/cifar.html",
                    train=len(train), test=len(test), cat_label=3, dog_label=5)
    elif a.dataset == "digits":
        from sklearn.datasets import load_digits
        import numpy as np
        data = load_digits()
        target = out / "digits_upstream.npz"
        if target.exists() and not a.overwrite:
            raise FileExistsError(f"{target}; pass --overwrite to replace")
        np.savez_compressed(target, images=data.images, target=data.target)
        meta.update(source="sklearn.datasets.load_digits", rows=len(data.target), output=target.name)
    else:
        from torchvision.models import MobileNet_V3_Small_Weights
        from torch.hub import download_url_to_file
        url = MobileNet_V3_Small_Weights.IMAGENET1K_V1.url
        target = out / url.rsplit("/", 1)[-1]
        if target.exists() and not a.overwrite:
            raise FileExistsError(f"{target}; pass --overwrite to replace")
        download_url_to_file(url, str(target), hash_prefix=target.stem.rsplit("-", 1)[-1])
        meta.update(source=url, output=target.name)
    meta_path = out / ("provenance_" + a.split + ".json" if a.dataset in HF_REPOS else "provenance.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
