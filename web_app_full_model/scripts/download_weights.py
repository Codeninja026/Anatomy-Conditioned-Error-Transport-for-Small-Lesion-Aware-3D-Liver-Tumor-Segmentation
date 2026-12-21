"""Restore and verify the two ACET web demo weights from Hugging Face."""
from pathlib import Path
import hashlib
import os
import tempfile

# These two demo weights also support the Hub HTTP download path.
# Set HF_HUB_DISABLE_XET=0 before running to use Xet if preferred.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import hf_hub_download

import assemble_model

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "Codeninja026/Liver_Tumor_Segmentation_Models_ACET"
FILES = {
    "stage1_unet16.pt": ("stage1/stage1_unet16.pt", "ffd5b9be4f9cc860503b516dd59aaf8d5c86f3b7bac5daa3d53d74b075625c82"),
    "stage2_acet_seed44.pt": ("web/stage2_acet_seed44.pt", "b76e3d02bd73fb0953fe7169903583ed34cd98104751f2c597d80b765f9c71e6"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    directory = ROOT / "weights"
    directory.mkdir(exist_ok=True)
    for name, (remote, expected) in FILES.items():
        destination = directory / name
        if destination.exists():
            if sha256(destination) == expected:
                print(f"Verified {name}")
                continue
            with destination.open("rb") as stream:
                if not stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError(f"Existing {name} has an unexpected checksum")
        if name == "stage2_acet_seed44.pt" and (directory / "stage2_parts" / "manifest.json").exists():
            try:
                assemble_model.assemble()
                if sha256(destination) != expected:
                    raise ValueError("Unexpected assembled model checksum")
                continue
            except (FileNotFoundError, ValueError) as error:
                print(f"Local parts unavailable: {error}. Downloading from Hugging Face.")
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            downloaded = Path(hf_hub_download(
                repo_id=REPO_ID, filename=remote, local_dir=temporary
            ))
            if sha256(downloaded) != expected:
                raise ValueError(f"Downloaded {name} has an unexpected checksum")
            os.replace(downloaded, destination)
            print(f"Downloaded and verified {name}", flush=True)


if __name__ == "__main__":
    main()
