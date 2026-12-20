"""Restore the two web-demo weights from the public Hugging Face repository."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json
import os
import tempfile
import assemble_model
from assemble_model import assemble

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/resolve/main"
FILES = {
    "stage1_unet16.pt": ("stage1/stage1_unet16.pt", "ffd5b9be4f9cc860503b516dd59aaf8d5c86f3b7bac5daa3d53d74b075625c82"),
    "stage2_acet_seed44.pt": ("web/parts", "b76e3d02bd73fb0953fe7169903583ed34cd98104751f2c597d80b765f9c71e6"),
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_web_parts(destination, expected):
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        directory = Path(temporary)
        with urlopen(f"{BASE}/web/parts/manifest.json", timeout=120) as response:
            manifest = json.load(response)
        if manifest["sha256"] != expected:
            raise ValueError("Unexpected web model manifest checksum")
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for part in manifest["parts"]:
            name = part["name"]
            if Path(name).name != name:
                raise ValueError("Invalid model part name")
            with urlopen(f"{BASE}/web/parts/{name}?download=true", timeout=120) as response, (directory / name).open("wb") as output:
                while block := response.read(8 * 1024 * 1024):
                    output.write(block)
        assemble_model.PARTS = directory
        assemble_model.DEST = destination
        assemble()


def main():
    directory = ROOT / "weights"
    directory.mkdir(exist_ok=True)
    for name, (remote, expected) in FILES.items():
        dest = directory / name
        if dest.exists():
            if sha256(dest) == expected:
                print(f"Verified {name}")
                continue
            with dest.open("rb") as f:
                if not f.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError(f"Existing {name} has an unexpected checksum")
        if name == "stage2_acet_seed44.pt" and (directory / "stage2_parts" / "manifest.json").exists():
            try:
                assemble()
                if sha256(dest) == expected:
                    continue
            except (FileNotFoundError, ValueError) as error:
                print(f"Local parts unavailable: {error}. Trying Hugging Face.")
        if name == "stage2_acet_seed44.pt":
            download_web_parts(dest, expected)
            continue
        tmp = dest.with_suffix(".download.tmp")
        try:
            with urlopen(f"{BASE}/{remote}?download=true", timeout=120) as response, tmp.open("wb") as f:
                while chunk := response.read(8 * 1024 * 1024):
                    f.write(chunk)
            if sha256(tmp) != expected:
                raise ValueError(f"Downloaded {name} has an unexpected checksum")
            os.replace(tmp, dest)
            print(f"Downloaded and verified {name}")
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
