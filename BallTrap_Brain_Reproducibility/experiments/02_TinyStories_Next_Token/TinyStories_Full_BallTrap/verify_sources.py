import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
repo = "https://huggingface.co/api/datasets/roneneldan/TinyStories/tree/refs%2Fconvert%2Fparquet/default/"
audit = {}
for split in ("train", "validation"):
    with urlopen(repo + split, timeout=30) as f:
        entries = json.load(f)
    for row in entries:
        name = split + "-" + Path(row["path"]).name
        path = ROOT / name
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        expected = row.get("lfs", {}).get("oid")
        if expected is None:
            raise ValueError(f"Hugging Face did not provide a checksum for {name}")
        if digest != expected or path.stat().st_size != row["size"]:
            raise ValueError(f"Hash or size mismatch for {name}")
        audit[name] = {"bytes":row["size"],"sha256":digest}
        print(f"Verified {name}", flush=True)
(ROOT / "verified_sources.json").write_text(json.dumps(audit,indent=2))
