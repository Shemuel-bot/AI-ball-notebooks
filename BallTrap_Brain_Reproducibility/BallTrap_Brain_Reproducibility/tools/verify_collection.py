"""Check retained original files against the SHA-256 manifest."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent
manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
members = [m for r in manifest["original_sources"] for m in r["included"]] + manifest["supplemental_sources"]
bad = []
for m in members:
    p = ROOT / m["path"]
    if not p.is_file() or p.stat().st_size != m["size_bytes"]:
        bad.append(m["path"])
        continue
    with p.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != m["sha256"]:
        bad.append(m["path"])
if bad:
    raise SystemExit("Missing or altered: " + ", ".join(bad))
print(f"Verified {len(members)} unchanged retained source members.")
