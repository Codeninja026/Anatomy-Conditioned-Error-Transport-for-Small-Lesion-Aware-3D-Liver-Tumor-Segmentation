"""Package the current manuscript for Overleaf."""
import argparse
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [ROOT / name for name in ("main.tex", "links.tex", "references.bib", "README.md")]
    for folder, suffixes in (("figures", {".pdf", ".png"}), ("generated", {".tex"})):
        files.extend(p for p in (ROOT / folder).iterdir() if p.is_file() and p.suffix.lower() in suffixes)
    names = {p.relative_to(ROOT).as_posix() for p in files}
    tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    for name in re.findall(r"\\input\{([^}]+)\}", tex):
        if name not in names:
            raise ValueError(f"Missing input {name}")
    for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        if f"figures/{name}" not in names:
            raise ValueError(f"Missing figure {name}")
    if args.output.resolve() in {p.resolve() for p in files}:
        raise ValueError("Output must be separate from the source files")
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() or set(archive.namelist()) != names:
            raise ValueError("ZIP verification failed")
    print(f"Verified {args.output} with {len(files)} files")


if __name__ == "__main__":
    main()
