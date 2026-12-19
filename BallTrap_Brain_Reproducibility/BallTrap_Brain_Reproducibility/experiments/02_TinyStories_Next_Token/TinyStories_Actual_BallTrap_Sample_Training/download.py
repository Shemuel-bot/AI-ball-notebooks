import concurrent.futures
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen
root = Path(__file__).resolve().parent
dataset = "roneneldan/TinyStories"
with urlopen(f"https://datasets-server.huggingface.co/parquet?dataset={dataset}",timeout=30) as response:
    files = json.load(response)["parquet_files"]

def download(entry):
    name = entry["split"] + "-" + entry["filename"]
    path = root / name
    size = entry["size"]
    if path.exists() and path.stat().st_size == size:
        return entry | {"file": name}
    for attempt in range(3):
        try:
            started = time.perf_counter()
            temp = path.with_suffix(".partial")
            req = Request(entry["url"] + "?download=true", headers={"User-Agent":"TinyStories-training/1"})
            with urlopen(req,timeout=45) as response, temp.open("wb") as f:
                shutil.copyfileobj(response, f, 2**20)
            if temp.stat().st_size != size:
                raise IOError(f"expected {size}, read {temp.stat().st_size}")
            temp.replace(path)
            print(f"{name}: {size:,} bytes in {time.perf_counter()-started:.1f}s",flush=True)
            return entry | {"file": name}
        except (OSError, TimeoutError) as err:
            print(f"{name} attempt {attempt+1}: {err}",flush=True)
            if attempt == 2:
                raise

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    files = list(pool.map(download,files))
(root / "sources.json").write_text(json.dumps(files, indent=2))
