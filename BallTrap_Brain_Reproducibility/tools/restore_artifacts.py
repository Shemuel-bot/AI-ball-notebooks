"""Recover selected intentionally omitted members from their original saved ZIP.

This performs no network requests. Download the original archive linked in
MANIFEST.json first (or extract it from the earlier full category ZIP).
"""
import argparse
import fnmatch
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="Exact original source filename from MANIFEST.json")
    p.add_argument("--archive", type=Path, help="Local path to the original archive/file")
    p.add_argument("--pattern", action="append", help="Match original archive member (repeatable; use '*' explicitly for all)")
    p.add_argument("--list", action="store_true", help="List omitted members and source link only")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--root", type=Path, default=ROOT, help="Destination collection root")
    a = p.parse_args()
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    rows = [r for r in manifest["original_sources"] if r["original"] == a.source]
    if len(rows) != 1:
        p.error("Unknown or ambiguous source filename; see MANIFEST.json")
    row = rows[0]
    print("Original source:", row["original_link"])
    members = [m for m in row["omitted"] if not a.pattern or any(
        fnmatch.fnmatchcase(m["original_member"], x) for x in a.pattern)]
    if a.list:
        for m in members:
            print(f'{m["size_bytes"]:>12,d}  {m["role"]:30}  {m["original_member"]}')
        return
    if not a.archive or not a.pattern:
        p.error("Restoration requires --archive and an explicit --pattern")
    if not members:
        p.error("No omitted members match")
    if a.archive.stat().st_size != row["original_bytes"]:
        p.error("Original byte count does not match; choose the exact source archive")
    root = a.root.resolve()
    for m in members:
        dest = (root / m["path"]).resolve()
        if not dest.is_relative_to(root):
            raise ValueError("Unsafe destination")
        if dest.exists() and not a.overwrite:
            raise FileExistsError(dest)
        print(f'{m["original_member"]} -> {dest} ({m["size_bytes"]:,} bytes)')
    if a.dry_run:
        return
    if a.source.endswith(".zip"):
        with zipfile.ZipFile(a.archive) as z:
            for m in members:
                inf = z.getinfo(m["original_member"])
                if inf.file_size != m["size_bytes"] or f"{inf.CRC:08x}" != m["crc32"]:
                    raise ValueError(f'Archived member does not match manifest: {inf.filename}')
                dest = (root / m["path"]).resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(inf) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
    else:
        if len(members) != 1:
            raise ValueError("Standalone input should have one member")
        dest = (root / members[0]["path"]).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.archive, dest)
    print(f"Restored {len(members)} original artifact(s).")

if __name__ == "__main__":
    main()
