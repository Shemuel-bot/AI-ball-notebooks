from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen, Request

ROOT = Path(__file__).with_name("corpus")
DATASET = "roneneldan/TinyStories"
HASHES = (
    "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b",
    "e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f",
    "cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef",
)
with urlopen(f"https://datasets-server.huggingface.co/parquet?dataset={DATASET}", timeout=30) as response:
    files = sorted((row for row in json.load(response)["parquet_files"] if row["split"] == "train"),
                   key=lambda row: row["filename"])[:len(HASHES)]


def fetch(item):
    index, row = item
    path = ROOT / row["filename"]
    if path.is_file():
        with path.open("rb") as src:
            if sha256(src.read()).hexdigest() == HASHES[index]:
                return
    for attempt in range(3):
        try:
            digest = sha256()
            tmp = path.with_suffix(".partial")
            request = Request(row["url"]+"?download=true", headers={"User-Agent": "BallTrap-research/1"})
            with urlopen(request, timeout=50) as response, tmp.open("wb") as output:
                while chunk := response.read(4 << 20):
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != HASHES[index]:
                raise ValueError("TinyStories training shard checksum mismatch")
            tmp.replace(path)
            print(f"Verified {path.name}", flush=True)
            return
        except OSError:
            if attempt == 2:
                raise


with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(fetch, enumerate(files)))
