"""Convert 3DIRCADb-01 DICOM directories or ZIP archives to NIfTI.

This is an external-evaluation preparation step only. IRCADb must remain
unseen during model selection and threshold tuning. The Kaggle dataset exposes
the DICOM archives as nested directories, while other copies use ZIP files;
both layouts are supported here.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from contextlib import ExitStack
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom


def _slice_order(dataset, fallback: int) -> tuple[float, int]:
    """Use position along the slice normal when available; otherwise instance number."""
    if hasattr(dataset, "ImagePositionPatient"):
        position = np.asarray(dataset.ImagePositionPatient, dtype=np.float64)
        orientation = getattr(dataset, "ImageOrientationPatient", None)
        if orientation is not None and len(orientation) >= 6:
            orientation = np.asarray(orientation, dtype=np.float64)
            normal = np.cross(orientation[:3], orientation[3:6])
            return float(np.dot(position, normal)), fallback
        if len(position) >= 3:
            return float(position[2]), fallback
    if hasattr(dataset, "SliceLocation"):
        return float(dataset.SliceLocation), fallback
    return float(getattr(dataset, "InstanceNumber", fallback)), fallback


def _decode_dicom(data: bytes, label: str):
    try:
        dataset = pydicom.dcmread(io.BytesIO(data), force=True)
        # Ignore non-image sidecars and directory metadata files.
        if not hasattr(dataset, "PixelData"):
            return None
        _ = dataset.pixel_array
        return dataset
    except Exception as error:
        # The Kaggle directory export may include LICENSE/readme files beside
        # the DICOMs. Skip those; fail later if the series has no image slices.
        return None


def read_series(source, prefix: str = ""):
    """Read and sort image DICOMs from a directory tree or an open ZIP file."""
    rows = []
    if isinstance(source, zipfile.ZipFile):
        names = [name for name in source.namelist() if name.startswith(prefix) and not name.endswith("/")]
        for index, name in enumerate(names):
            dataset = _decode_dicom(source.read(name), name)
            if dataset is not None:
                rows.append((_slice_order(dataset, index), name, dataset))
    else:
        root = Path(source)
        if root.is_file() and zipfile.is_zipfile(root):
            with zipfile.ZipFile(root) as archive:
                return read_series(archive, prefix)
        if root.is_dir():
            files = sorted(path for path in root.rglob("*") if path.is_file())
            for index, path in enumerate(files):
                try:
                    dataset = pydicom.dcmread(str(path), force=True)
                    if not hasattr(dataset, "PixelData"):
                        continue
                    _ = dataset.pixel_array
                except Exception:
                    continue
                rows.append((_slice_order(dataset, index), path.as_posix(), dataset))
    rows.sort(key=lambda row: (row[0], row[1]))
    return [(order, dataset) for order, _, dataset in rows]


def _source(patient_dir: Path, name: str, stack: ExitStack):
    """Prefer a materialized directory, otherwise use its ZIP archive."""
    directory = patient_dir / name
    if directory.is_dir():
        return directory
    archive = patient_dir / f"{name}.zip"
    if archive.is_file():
        return stack.enter_context(zipfile.ZipFile(archive))
    raise FileNotFoundError(
        f"Missing {name} directory or {name}.zip under {patient_dir}. "
        f"Available entries: {[item.name for item in patient_dir.iterdir()]}"
    )


def _mask_series_sources(mask_source):
    """Return (series name, source) pairs for liver and all tumor masks."""
    if isinstance(mask_source, zipfile.ZipFile):
        names = set()
        prefix = "MASKS_DICOM/"
        for member in mask_source.namelist():
            if member.startswith(prefix) and not member.endswith("/"):
                relative = member[len(prefix):]
                if "/" in relative:
                    names.add(relative.split("/", 1)[0])
        return [(name, mask_source, f"MASKS_DICOM/{name}/") for name in sorted(names)]

    root = Path(mask_source)
    dirs = [path for path in root.iterdir() if path.is_dir()]
    # In case the dataset has one wrapper directory around all named masks,
    # find the canonical liver/livertumor series recursively as well.
    dirs.extend(path for path in root.rglob("*") if path.is_dir() and path not in dirs)
    found = {}
    for path in dirs:
        lower = path.name.casefold()
        if lower == "liver" or lower.startswith("livertumor"):
            found[path.relative_to(root).as_posix()] = path
    return [(name, path, "") for name, path in sorted(found.items())]


def convert_patient(patient_dir: Path, out_dir: Path):
    patient_dir = Path(patient_dir)
    patient = patient_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        image_source = _source(patient_dir, "PATIENT_DICOM", stack)
        images = read_series(image_source, "PATIENT_DICOM/" if isinstance(image_source, zipfile.ZipFile) else "")
        if not images:
            raise RuntimeError(f"No pixel-bearing patient DICOM slices found for {patient} in {image_source}")

        image_arrays = [np.asarray(dataset.pixel_array) for _, dataset in images]
        if any(array.shape != image_arrays[0].shape for array in image_arrays):
            raise RuntimeError(f"Inconsistent DICOM slice dimensions for {patient}")
        volume = np.stack(image_arrays, axis=-1).astype(np.float32)
        masks = np.zeros(volume.shape, dtype=np.uint8)

        mask_source = _source(patient_dir, "MASKS_DICOM", stack)
        series_sources = _mask_series_sources(mask_source)
        liver_sources = [(src, prefix) for name, src, prefix in series_sources if Path(name).name.casefold() == "liver"]
        tumor_sources = [(name, src, prefix) for name, src, prefix in series_sources if Path(name).name.casefold().startswith("livertumor")]
        if not liver_sources:
            raise RuntimeError(f"No liver mask DICOM series found under {mask_source} for {patient}")

        def apply_mask(source, prefix, label):
            rows = read_series(source, prefix)
            if not rows:
                return
            arrays = [np.asarray(dataset.pixel_array) for _, dataset in rows]
            if any(array.shape != volume.shape[:2] for array in arrays):
                raise RuntimeError(f"Mask slice dimensions do not match patient image for {patient} ({label})")
            mask_volume = np.stack(arrays, axis=-1)
            depth = min(masks.shape[2], mask_volume.shape[2])
            masks[:, :, :depth][mask_volume[:, :, :depth] > 0] = label

        # Liver first, then tumor so tumor voxels keep their class label.
        for source, prefix in liver_sources:
            apply_mask(source, prefix, 1)
        for _, source, prefix in tumor_sources:
            apply_mask(source, prefix, 2)

        first = images[0][1]
        pixel_spacing = getattr(first, "PixelSpacing", [1.0, 1.0])
        slice_spacing = getattr(first, "SpacingBetweenSlices", getattr(first, "SliceThickness", 1.0))
        spacing = [float(pixel_spacing[0]), float(pixel_spacing[1]), float(slice_spacing)]
        affine = np.diag([*spacing, 1.0])
        nib.save(nib.Nifti1Image(volume, affine), out_dir / f"volume-{patient}.nii.gz")
        nib.save(nib.Nifti1Image(masks, affine), out_dir / f"segmentation-{patient}.nii.gz")
    return volume.shape, int((masks == 2).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="dataset/3Dircadb1")
    parser.add_argument("--output", default="prepared/3Dircadb1")
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    rows = []
    for patient_dir in sorted(root.glob("3Dircadb1.*")):
        shape, tumor_voxels = convert_patient(patient_dir, output / patient_dir.name)
        rows.append({"patient": patient_dir.name, "shape": shape, "tumor_voxels": tumor_voxels})
        print(patient_dir.name, shape, tumor_voxels)
    (output / "manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
