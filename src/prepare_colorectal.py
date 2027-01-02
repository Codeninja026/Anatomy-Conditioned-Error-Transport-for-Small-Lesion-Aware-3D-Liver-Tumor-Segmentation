"""Convert TCIA CT and every referencing DICOM SEG object to aligned NIfTI.

This is a preprocessing utility for frozen external evaluation. It is not used
for training, checkpoint selection, or threshold tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
from nibabel.orientations import axcodes2ornt, aff2axcodes, io_orientation, ornt_transform
import numpy as np
import pydicom
from tqdm.auto import tqdm


def _hash_uid(value: str) -> str:
    return hashlib.sha256(value.encode('ascii')).hexdigest()[:16]


def _to_lits_las(array: np.ndarray, affine: np.ndarray) -> nib.Nifti1Image:
    """Reorient a converted DICOM array from its NIfTI affine to LAS."""
    img = nib.Nifti1Image(array, affine)
    transform = ornt_transform(io_orientation(affine), axcodes2ornt(('L', 'A', 'S')))
    reoriented = img.as_reoriented(transform)
    if aff2axcodes(reoriented.affine) != ('L', 'A', 'S'):
        raise ValueError('LAS reorientation failed')
    return reoriented


def _reference_series(seg) -> set[str]:
    return {str(item.SeriesInstanceUID) for item in getattr(seg, 'ReferencedSeriesSequence', [])
            if getattr(item, 'SeriesInstanceUID', None)}


def _series_normal(ds):
    orientation = np.asarray(ds.ImageOrientationPatient, dtype=np.float64)
    if orientation.shape != (6,):
        raise ValueError('invalid CT orientation')
    normal = np.cross(orientation[:3], orientation[3:])
    norm = np.linalg.norm(normal)
    if norm < 0.999 or norm > 1.001:
        raise ValueError('non-unit CT slice normal')
    return orientation, normal


def _read_ct(files):
    slices = [pydicom.dcmread(str(path)) for _, path in sorted(files.items())]
    if not slices:
        raise ValueError('empty CT series')
    rows, cols = int(slices[0].Rows), int(slices[0].Columns)
    if any((int(ds.Rows), int(ds.Columns)) != (rows, cols) for ds in slices):
        raise ValueError('CT matrix dimensions differ across slices')
    orientation, normal = _series_normal(slices[0])
    spacing_xy = np.asarray(slices[0].PixelSpacing, dtype=np.float64)
    if spacing_xy.shape != (2,) or np.any(spacing_xy <= 0):
        raise ValueError('invalid CT pixel spacing')
    if any(not np.allclose(ds.ImageOrientationPatient, orientation, atol=1e-4) for ds in slices):
        raise ValueError('CT orientation varies across slices')
    if any(not np.allclose(ds.PixelSpacing, spacing_xy, atol=1e-3) for ds in slices):
        raise ValueError('CT pixel spacing varies across slices')
    positions = np.asarray([ds.ImagePositionPatient for ds in slices], dtype=np.float64)
    order = np.argsort(positions @ normal, kind='stable')
    slices = [slices[int(i)] for i in order]
    positions = positions[order]
    projected = positions @ normal
    if len(slices) < 2:
        raise ValueError('fewer than two CT slices')
    dz = np.diff(projected)
    median_dz = float(np.median(dz))
    if median_dz <= 0 or not np.allclose(dz, median_dz, atol=0.15, rtol=0.01):
        raise ValueError('irregular CT slice spacing')
    step = (positions[-1] - positions[0]) / (len(slices) - 1)
    if not np.allclose(positions, positions[0] + np.arange(len(slices))[:, None] * step, atol=0.2):
        raise ValueError('nonlinear CT slice positions')
    pixels = []
    for ds in slices:
        values = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, 'RescaleSlope', 1.0))
        intercept = float(getattr(ds, 'RescaleIntercept', 0.0))
        pixels.append(values * slope + intercept)
    volume = np.stack(pixels, axis=2)
    affine_lps = np.eye(4, dtype=np.float64)
    affine_lps[:3, 0] = orientation[3:] * spacing_xy[0]
    affine_lps[:3, 1] = orientation[:3] * spacing_xy[1]
    affine_lps[:3, 2] = step
    affine_lps[:3, 3] = positions[0]
    affine_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps
    spacing_xyz = (float(spacing_xy[0]), float(spacing_xy[1]), float(np.linalg.norm(step)))
    return slices, positions, orientation, volume, affine_ras, spacing_xyz


def _apply_seg(seg_path: Path, seg, slices, positions, orientation, mask) -> dict:
    labels = {int(item.SegmentNumber): str(item.SegmentLabel).strip().casefold()
              for item in seg.SegmentSequence}
    liver = {number for number, label in labels.items() if label == 'liver'}
    tumor = {number for number, label in labels.items()
             if label.startswith('tumor') or label in {'mass', 'lesion'}}
    if not liver and not tumor:
        raise ValueError(f'{seg_path.name}: no recognized liver or tumor segments')
    frames = np.asarray(seg.pixel_array)
    if frames.ndim == 2:
        frames = frames[None, ...]
    groups = getattr(seg, 'PerFrameFunctionalGroupsSequence', None)
    if groups is None or len(groups) != len(frames):
        raise ValueError(f'{seg_path.name}: SEG frame count mismatch')
    rows, cols = mask.shape[:2]
    shared = seg.SharedFunctionalGroupsSequence[0] if getattr(seg, 'SharedFunctionalGroupsSequence', None) else None
    shared_measures = getattr(shared, 'PixelMeasuresSequence', None) if shared is not None else None
    shared_orientation = getattr(shared, 'PlaneOrientationSequence', None) if shared is not None else None
    ct_row, ct_col = orientation[3:], orientation[:3]
    ct_spacing = np.asarray(slices[0].PixelSpacing, dtype=np.float64)
    if shared_measures:
        shared_spacing = np.asarray(shared_measures[0].PixelSpacing, dtype=np.float64)
        if shared_spacing.shape != (2,) or np.any(shared_spacing <= 0):
            raise ValueError(f'{seg_path.name}: invalid SEG pixel spacing')
    else:
        shared_spacing = ct_spacing

    def axis_assignment(seg_iop, seg_spacing):
        seg_row, seg_col = seg_iop[3:], seg_iop[:3]
        row_row, row_col = float(np.dot(seg_row, ct_row)), float(np.dot(seg_row, ct_col))
        col_row, col_col = float(np.dot(seg_col, ct_row)), float(np.dot(seg_col, ct_col))
        matrix = np.asarray([[row_row, col_row], [row_col, col_col]])
        dominant = np.abs(matrix) > 0.999
        if not np.all(dominant.sum(axis=0) == 1) or not np.all(dominant.sum(axis=1) == 1):
            raise ValueError(f'{seg_path.name}: SEG in-plane orientation is oblique to CT grid')
        seg_to_ct = np.zeros((2, 2), dtype=np.float64)
        for seg_axis in range(2):
            ct_axis = int(np.argmax(np.abs(matrix[:, seg_axis])))
            seg_to_ct[ct_axis, seg_axis] = np.sign(matrix[ct_axis, seg_axis]) * seg_spacing[seg_axis] / ct_spacing[ct_axis]
        return seg_to_ct

    applied = 0
    for frame, functional_group in zip(frames, groups):
        identifier = getattr(functional_group, 'SegmentIdentificationSequence', None)
        position_seq = getattr(functional_group, 'PlanePositionSequence', None)
        if not identifier or not position_seq:
            raise ValueError(f'{seg_path.name}: missing frame segment or plane position')
        segment_number = int(identifier[0].ReferencedSegmentNumber)
        if segment_number not in liver | tumor:
            continue
        per_orientation = getattr(functional_group, 'PlaneOrientationSequence', None)
        frame_iop = np.asarray(per_orientation[0].ImageOrientationPatient if per_orientation
                               else shared_orientation[0].ImageOrientationPatient if shared_orientation
                               else orientation, dtype=np.float64)
        if frame_iop.shape != (6,):
            raise ValueError(f'{seg_path.name}: invalid SEG orientation')
        per_measures = getattr(functional_group, 'PixelMeasuresSequence', None)
        frame_spacing = np.asarray(per_measures[0].PixelSpacing if per_measures else shared_spacing,
                                   dtype=np.float64)
        if frame_spacing.shape != (2,) or np.any(frame_spacing <= 0):
            raise ValueError(f'{seg_path.name}: invalid per-frame SEG pixel spacing')
        if frame.shape != (rows, cols):
            raise ValueError(f'{seg_path.name}: SEG frame matrix mismatch')
        frame_position = np.asarray(position_seq[0].ImagePositionPatient, dtype=np.float64)
        normal = np.cross(orientation[:3], orientation[3:])
        distances = np.abs((positions - frame_position) @ normal)
        slice_index = int(np.argmin(distances))
        if distances[slice_index] > 0.2:
            raise ValueError(f'{seg_path.name}: SEG frame does not align to a CT slice')
        transform = axis_assignment(frame_iop, frame_spacing)
        delta = frame_position - positions[slice_index]
        offset = np.asarray([np.dot(delta, ct_row) / ct_spacing[0],
                             np.dot(delta, ct_col) / ct_spacing[1]], dtype=np.float64)
        if not np.allclose(offset, np.rint(offset), atol=0.05):
            raise ValueError(f'{seg_path.name}: SEG frame origin is off the CT pixel grid')
        selected_rows, selected_cols = np.nonzero(frame > 0)
        rr = np.rint(offset[0] + transform[0, 0] * selected_rows + transform[0, 1] * selected_cols).astype(np.int64)
        cc = np.rint(offset[1] + transform[1, 0] * selected_rows + transform[1, 1] * selected_cols).astype(np.int64)
        if np.any((rr < 0) | (rr >= rows) | (cc < 0) | (cc >= cols)):
            raise ValueError(f'{seg_path.name}: SEG foreground lies outside the CT grid')
        if segment_number in tumor:
            mask[rr, cc, slice_index] = 2
        else:
            region = mask[:, :, slice_index]
            region[rr, cc] = np.where(region[rr, cc] == 0, 1, region[rr, cc])
        applied += len(rr)
    return {'liver_segment_numbers': sorted(liver), 'tumor_segment_numbers': sorted(tumor),
            'frames': int(len(frames)), 'foreground_voxels': int(applied)}


def prepare(root: Path, out: Path) -> dict:
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = list(root.rglob('*.dcm'))
    if not files:
        raise RuntimeError(f'No DICOM files found under {root}')
    ct_series: dict[str, dict[str, Path]] = defaultdict(dict)
    ct_study, seg_paths, errors = {}, [], Counter()
    for path in tqdm(files, desc='Index DICOM headers', unit='file'):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True,
                                 specific_tags=['Modality', 'SeriesInstanceUID', 'SOPInstanceUID', 'StudyInstanceUID'])
            modality = str(ds.get('Modality', ''))
            if modality == 'CT':
                series_uid = str(ds.SeriesInstanceUID)
                ct_series[series_uid][str(ds.SOPInstanceUID)] = path
                ct_study[series_uid] = str(ds.get('StudyInstanceUID', ''))
            elif modality == 'SEG':
                seg_paths.append(path)
        except Exception:
            errors['unreadable_header'] += 1

    seg_by_ct: dict[str, list[Path]] = defaultdict(list)
    seg_types_by_ct: dict[str, list[list[str]]] = defaultdict(list)
    unmatched_seg = 0
    for path in tqdm(seg_paths, desc='Pair SEG references', unit='SEG'):
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True)
            references = _reference_series(ds)
            matched = sorted(references.intersection(ct_series))
            if len(matched) != 1:
                unmatched_seg += 1
                errors['SEG_without_unique_CT_reference'] += 1
                continue
            seg_by_ct[matched[0]].append(path)
            seg_types_by_ct[matched[0]].append(sorted({str(getattr(item, 'SegmentAlgorithmType', 'UNKNOWN')).upper() for item in getattr(ds, 'SegmentSequence', [])}))
        except Exception:
            unmatched_seg += 1
            errors['unreadable_SEG_header'] += 1

    studies = defaultdict(list)
    for series_uid in ct_series:
        studies[ct_study[series_uid]].append(series_uid)
    duplicated_studies = {study: series for study, series in studies.items() if study and len(series) > 1}
    case_audit, exclusions, converted = [], Counter(), []
    for series_uid, sop_files in tqdm(sorted(ct_series.items()), desc='Convert paired CT and SEG', unit='series'):
        segs = sorted(seg_by_ct.get(series_uid, []))
        series_hash = _hash_uid(series_uid)
        study_hash = _hash_uid(ct_study.get(series_uid, 'unknown'))
        # Match the prior evaluation ID construction so prepared cases can be
        # reconciled against archived aggregate records without exposing UIDs.
        case_id = series_hash
        entry = {'case_hash': case_id, 'ct_slice_count': len(sop_files), 'seg_object_count': len(segs)}
        try:
            if not segs:
                raise ValueError('no SEG references this CT series')
            ct_slices, positions, orientation, volume, affine, spacing = _read_ct(sop_files)
            target = out / case_id
            target.mkdir(parents=True, exist_ok=True)
            seg_details = []
            annotation_files = []
            mask_hash_to_index = {}
            for seg_path in segs:
                header = pydicom.dcmread(str(seg_path), stop_before_pixels=True)
                refs = _reference_series(header)
                if refs != {series_uid}:
                    raise ValueError(f'{seg_path.name}: inconsistent CT reference')
                algorithm_types = sorted({str(getattr(item, 'SegmentAlgorithmType', 'UNKNOWN')).upper()
                                          for item in getattr(header, 'SegmentSequence', [])})
                label_text = {int(item.SegmentNumber): str(item.SegmentLabel).strip()
                              for item in getattr(header, 'SegmentSequence', [])}
                seg_identity = {'segment_labels': label_text,
                                'algorithm_types': algorithm_types,
                                'seg_sop_hash': _hash_uid(str(header.SOPInstanceUID)),
                                'selected_as_reference': 'MANUAL' in algorithm_types}
                if 'MANUAL' not in algorithm_types:
                    seg_details.append(seg_identity)
                    continue
                seg = pydicom.dcmread(str(seg_path))
                mask = np.zeros(volume.shape, dtype=np.uint8)
                detail = _apply_seg(seg_path, seg, ct_slices, positions, orientation, mask)
                if not np.any(mask == 1) or not np.any(mask == 2):
                    raise ValueError(f'{seg_path.name}: manual SEG annotation has empty liver or tumor')
                mask_digest = hashlib.sha256(mask.tobytes()).hexdigest()
                if mask_digest in mask_hash_to_index:
                    unique_index = mask_hash_to_index[mask_digest]
                    relative = annotation_files[unique_index]
                    duplicate_of = unique_index
                else:
                    unique_index = len(annotation_files)
                    relative = f'segmentation-{unique_index}.nii.gz'
                    nib.save(_to_lits_las(mask, affine), target / relative)
                    annotation_files.append(relative)
                    mask_hash_to_index[mask_digest] = unique_index
                    duplicate_of = None
                seg_identity.update(detail)
                seg_identity.update({'annotation_index': unique_index,
                                     'annotation_file': relative,
                                     'duplicate_exact_mask_of': duplicate_of,
                                     'mask_sha256': mask_digest,
                                     'tumor_voxels': int(np.count_nonzero(mask == 2)),
                                     'liver_voxels': int(np.count_nonzero(mask == 1))})
                seg_details.append(seg_identity)
            if not annotation_files:
                raise ValueError('no manual SEG annotation')
            volume_las = _to_lits_las(volume.astype(np.float32), affine)
            nib.save(volume_las, target / 'volume-0.nii.gz')
            first_mask = nib.load(str(target / annotation_files[0])).get_fdata(dtype=np.float32)
            ready = {'case_hash': case_id, 'study_hash': study_hash, 'series_hash': series_hash,
                     'ct_slices': len(ct_slices), 'seg_object_count': len(segs),
                     'manual_annotation_count': len(annotation_files),
                     'annotation_files': annotation_files,
                     'annotation_policy': 'Use manual DICOM SEG objects as reference annotations; ignore automatic and semiautomatic objects; average distinct manual references within patient; deduplicate exact masks.',
                     'orientation': 'LAS',
                     'orientation_codes': list(aff2axcodes(volume_las.affine)),
                     'shape': list(volume_las.shape), 'spacing_mm': list(spacing),
                     'labels': {'0': 'background', '1': 'liver', '2': 'tumor'},
                     'seg_details': seg_details}
            (target / 'ready.json').write_text(json.dumps(ready, indent=2), encoding='utf-8')
            case_audit.append({**entry, 'status': 'converted', 'orientation': 'LAS',
                               'shape': list(volume_las.shape),
                               'spacing_mm': list(spacing), 'manual_annotation_count': len(annotation_files), 'tumor_voxels_first_annotation': int(np.count_nonzero(first_mask == 2))})
            converted.append(series_uid)
        except Exception as exc:
            reason = str(exc).split(':')[-1].strip() if ':' in str(exc) else str(exc)
            exclusions[reason] += 1
            case_audit.append({**entry, 'status': 'excluded', 'reason': reason})

    report = {'source_dicom_files': len(files), 'ct_series': len(ct_series),
              'ct_studies': len(studies), 'unique_studies_with_multiple_CT_series': len(duplicated_studies),
              'seg_objects': len(seg_paths), 'ct_series_with_at_least_one_SEG': len(seg_by_ct),
              'ct_series_with_multiple_SEG_objects': sum(len(v) > 1 for v in seg_by_ct.values()),
              'SEG_algorithm_type_counts': dict(Counter(kind for types in seg_types_by_ct.values() for kind in types)),
              'ct_series_with_manual_SEG': sum(any('MANUAL' in types for types in seg_types_by_ct.get(uid, [])) for uid in ct_series),
              'ct_series_without_manual_SEG': sum(not any('MANUAL' in types for types in seg_types_by_ct.get(uid, [])) for uid in ct_series),
              'SEG_objects_without_unique_CT_reference': unmatched_seg,
              'converted_CT_series': len(converted), 'excluded_CT_series': sum(exclusions.values()),
              'exclusion_reasons': dict(exclusions), 'header_errors': dict(errors),
              'physical_alignment_checked': True, 'manual_SEG_selected_as_reference': True, 'automatic_and_semiautomatic_SEG_ignored_for_primary_evaluation': True, 'exact_duplicate_manual_masks_deduplicated': True,
              'case_audit': case_audit}
    (out / 'preparation_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'case_audit'}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.out)


if __name__ == '__main__':
    main()

