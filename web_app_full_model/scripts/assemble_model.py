"""Reassemble and verify the single ACET-Net demo model from Git LFS parts."""

import hashlib
import json
import os
from pathlib import Path


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
PARTS = WEIGHTS / "stage2_parts"
DEST = WEIGHTS / "stage2_acet_seed44.pt"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def assemble():
    manifest = json.loads((PARTS / "manifest.json").read_text(encoding="utf-8"))
    if DEST.exists() and digest(DEST) == manifest["sha256"]:
        return
    temporary = DEST.with_suffix(".assemble.tmp")
    try:
        combined = hashlib.sha256()
        with temporary.open("wb") as output:
            for part in manifest["parts"]:
                path = PARTS / part["name"]
                if path.stat().st_size != part["size"] or digest(path) != part["sha256"]:
                    raise ValueError(f"Invalid or unhydrated LFS part {path.name}")
                with path.open("rb") as source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        output.write(block)
                        combined.update(block)
        if combined.hexdigest() != manifest["sha256"] or temporary.stat().st_size != manifest["size"]:
            raise ValueError("Assembled model has an unexpected checksum or size")
        os.replace(temporary, DEST)
        print(f"Assembled and verified {DEST.name}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    assemble()
