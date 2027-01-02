import argparse, hashlib, json, os, zipfile
from pathlib import Path
import torch
import nibabel as nib
import numpy as np
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from src.config import Config
from src.data import discover_prepared_cohort, load_volume, PatientPatch3DDataset, _resample_z_proxy, resize_xy
from src.model import get_model
from src.utils import load_checkpoint
from src.generate_rois import predict_patient
from src.volume_eval import evaluate_volume_loader, lesion_size_metrics
from src.paper_metrics import volume_metrics, summarize_patients

STAGE1_ROI_PROBABILITY_THRESHOLD = 0.30
STAGE1_ROI_MARGIN_MM = 50.0

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(path)

def load_reference_mask(patient, annotation_path, target_z_spacing=1.5, image_size=256):
    image_nii = nib.load(str(patient.image))
    label_nii = nib.load(str(annotation_path))
    shape = tuple(int(x) for x in image_nii.shape)
    if tuple(int(x) for x in label_nii.shape) != shape:
        raise ValueError(f'Annotation shape does not match CT for {patient.patient_id}')
    spacing_z = float(image_nii.header.get_zooms()[2])
    if abs(spacing_z - target_z_spacing) > 1e-3:
        label = _resample_z_proxy(label_nii.dataobj, shape, spacing_z / target_z_spacing, 0, np.int16)
    else:
        label = np.asarray(label_nii.dataobj, dtype=np.int16)
    return resize_xy(label, image_size, 0).astype(np.int16)


def average_defined(values):
    values = [float(x) for x in values if x is not None]
    return sum(values) / len(values) if values else None


def average_reference_metrics(metric_rows):
    result = {}
    for class_name in metric_rows[0]:
        result[class_name] = {}
        for key in metric_rows[0][class_name]:
            values = [row[class_name][key] for row in metric_rows]
            if all(value is None or isinstance(value, (int, float)) for value in values):
                result[class_name][key] = average_defined(values)
            else:
                result[class_name][key] = values[0]
    return result


def average_reference_lesions(lesion_rows):
    result = {}
    for group in ('small_lt_15mm', 'medium_15_to_40mm', 'large_gt_40mm'):
        entries = [row[group] for row in lesion_rows]
        count = sum(int(entry.get('lesions', 0)) for entry in entries)
        result[group] = {'lesions': count}
        for metric in ('detection_recall', 'local_dice'):
            total = sum(float(entry.get(metric) or 0.0) * int(entry.get('lesions', 0)) for entry in entries)
            result[group][metric] = total / count if count else None
    return result

def model_from(cfg, path, device):
    m=get_model(1,cfg.base_channels,cfg.architecture,cfg.cerc_mode,cfg.dropout,cfg.cerc_dropout,cfg.ablation).to(device)
    m.set_correction_scale(1.0)
    load_checkpoint(path,m,device=device)
    return m.eval()

def archive_seed(out, variant, seed):
    suffix = "_full" if variant == "full" else ""
    archive = out.parent / f"seed_{seed}{suffix}.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(out.parent))
    temporary.replace(archive)
    print("Saved", archive, flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--work',type=Path,default=Path('/kaggle/working/colorectal'))
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--variants',default='full,anatomy_off,verification_off,unet',
                   help='Comma-separated models, or a JSON array of model names')
    p.add_argument('--seeds',default='44,45,46,47,48')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--tta',action='store_true')
    a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device',device,flush=True)
    patients=discover_prepared_cohort(a.data,'Colorectal')
    valid=[]
    for p in patients:
        rp = p.image.parent/'ready.json'
        if not rp.exists(): continue
        ready = json.loads(rp.read_text(encoding='utf-8'))
        if not ready.get('annotation_files'): continue
        if ready.get('orientation') != 'LAS' or ready.get('orientation_codes') != ['L', 'A', 'S']:
            raise ValueError(f"Non-LAS or unverified prepared case rejected: {p.patient_id} (re-run prepare_colorectal.py)")
        valid.append(p)
    patients=valid
    if not patients: raise RuntimeError('No prepared cases')
    if len({p.patient_id for p in patients})!=len(patients): raise RuntimeError('Duplicate case IDs')
    cache=a.work/'cache_v1_z1p5_xy256_window100_250'
    cache.mkdir(parents=True,exist_ok=True)
    for patient in tqdm(patients,desc='Build reusable evaluation cache'):
        load_volume(patient,1.5,cache,256)
    reference_cache=a.work/'reference_masks_z1p5_xy256'
    reference_cache.mkdir(parents=True,exist_ok=True)
    for patient in tqdm(patients,desc='Cache alternative SEG references'):
        ready=json.loads((patient.image.parent/'ready.json').read_text(encoding='utf-8'))
        annotation_files=ready.get('annotation_files',[patient.label.name])
        if not annotation_files or annotation_files[0] != patient.label.name:
            raise ValueError(f'Primary SEG reference is not first for {patient.patient_id}')
        for index,relative in enumerate(annotation_files[1:],start=1):
            cached=reference_cache/(patient.patient_id+f'_ann{index}.npy')
            if not cached.exists():
                label=load_reference_mask(patient,patient.image.parent/relative,1.5,256)
                np.save(cached,np.ascontiguousarray(label,dtype=np.int16))
    s1dir=a.models/'stage1'
    cfg1=Config.load(s1dir/'config.json')
    localizer=model_from(cfg1,s1dir/'best.pt',device)
    boxes={}
    boxfile=a.work/'predicted_roi.json'
    if boxfile.exists(): boxes=json.loads(boxfile.read_text())
    for patient in tqdm(patients,desc='Stage 1 predicted ROIs'):
        if patient.patient_id not in boxes:
            box,_=predict_patient(localizer,patient,(cfg1.patch_depth,cfg1.patch_height,cfg1.patch_width),cache,cfg1,device,
                                  STAGE1_ROI_PROBABILITY_THRESHOLD,STAGE1_ROI_MARGIN_MM)
            boxes[patient.patient_id]=box
            save(boxfile,boxes)
    del localizer
    if device.type=='cuda': torch.cuda.empty_cache()
    raw = json.loads(a.variants) if a.variants.strip().startswith('[') else a.variants.split(',')
    aliases = {'ablation_anatomy_off': 'anatomy_off'}
    variants = [aliases.get(v.strip(), v.strip()) for v in raw]
    if any(v not in {'full','anatomy_off','verification_off','unet'} for v in variants):
        raise ValueError(f"Unknown model in {variants}")
    for variant in dict.fromkeys(variants):
      for seed in dict.fromkeys(s.strip() for s in a.seeds.split(',')):
        folder=a.models/variant/('seed_'+seed)
        cfg=Config.load(folder/'config.json')
        checkpoint=folder/'best.pt'
        checkpoint_hash=sha256(checkpoint)
        config_hash=sha256(folder/'config.json')
        out=a.work/('tta' if a.tta else 'no_tta')/variant/(f'seed_{seed}_{checkpoint_hash[:12]}')
        summary_file=out/'summary.json'
        if summary_file.exists():
            prior=json.loads(summary_file.read_text())
            if (prior.get('summary',{}).get('patients') == len(patients)
                and prior.get('checkpoint_sha256') == checkpoint_hash
                and prior.get('config_sha256') == config_hash
                and prior.get('tta') == a.tta
                and prior.get('stage1_roi_probability_threshold') == STAGE1_ROI_PROBABILITY_THRESHOLD
                and prior.get('stage1_roi_margin_mm') == STAGE1_ROI_MARGIN_MM):
                archive_seed(out,variant,seed)
                print("Skipping completed",variant,seed,flush=True)
                continue
        if cfg.target_z_spacing!=1.5: raise ValueError('Cache spacing mismatch')
        m=model_from(cfg,checkpoint,device)
        rows=[]
        for patient in tqdm(patients,desc=variant+' seed '+seed):
            dest=out/'patients'/(patient.patient_id+'.json')
            if dest.exists():
                rows.append(json.loads(dest.read_text())); continue
            patch=(cfg.patch_depth,cfg.patch_height,cfg.patch_width)
            ds=PatientPatch3DDataset([patient],patch,False,cfg.max_train_patches_per_patient,cfg.seed,1.5,cache,roi_boxes={patient.patient_id:boxes[patient.patient_id]})
            dl=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=0)
            captured={}
            def callback(patient_id,prediction,target,image,spacing_xyz):
                ready=json.loads((patient.image.parent/'ready.json').read_text(encoding='utf-8'))
                annotation_files=ready.get('annotation_files',[patient.label.name])
                reference_targets=[target]
                for annotation_index in range(1,len(annotation_files)):
                    cached=reference_cache/(patient_id+f'_ann{annotation_index}.npy')
                    label_xyz=np.load(cached,mmap_mode='r')
                    reference_targets.append(np.asarray(label_xyz).transpose(2,0,1).astype(np.int64))
                metric_rows=[volume_metrics(prediction,reference,spacing_xyz) for reference in reference_targets]
                lesion_rows=[lesion_size_metrics(prediction,reference,spacing_xyz,patient_id) for reference in reference_targets]
                captured.update(metrics=average_reference_metrics(metric_rows),
                    lesions=average_reference_lesions(lesion_rows),annotation_count=len(reference_targets))
            evaluate_volume_loader(m,dl,[patient],patch,1.5,cache,device,tta=a.tta,volume_callback=callback,volume_image_patient_ids=set())
            if not captured: raise RuntimeError('No volume reconstructed')
            row={'patient_id':patient.patient_id,**captured}
            save(dest,row); rows.append(row)
        summary=summarize_patients(rows)
        summary['annotation_policy']='Only manual DICOM SEG objects are references; distinct manual references are averaged within patient, with exact masks deduplicated.'
        summary['reference_annotations']=sum(int(r.get('annotation_count',1)) for r in rows)
        summary['lesion_size']={}
        for group in ('small_lt_15mm','medium_15_to_40mm','large_gt_40mm'):
            entries=[r['lesions'][group] for r in rows]
            n=sum(e['lesions'] for e in entries)
            summary['lesion_size'][group]={'lesions':n,**{k:sum((e[k] or 0)*e['lesions'] for e in entries)/n if n else None for k in ('detection_recall','local_dice')}}
        save(out/'summary.json',{'variant':variant,'seed':int(seed),'tta':a.tta,'threshold':'argmax',
            'stage1_roi_probability_threshold':STAGE1_ROI_PROBABILITY_THRESHOLD,
            'stage1_roi_margin_mm':STAGE1_ROI_MARGIN_MM,
            'patient_count':len(patients),'checkpoint_sha256':checkpoint_hash,
            'config_sha256':config_hash,'stage1_checkpoint_sha256':sha256(s1dir/'best.pt'),'stage1_config_sha256':sha256(s1dir/'config.json'),
            'roi_manifest_sha256':sha256(boxfile),'roi_inference':True,'annotation_policy':'manual DICOM SEG references only; distinct manual references averaged within patient and exact masks deduplicated','summary':summary})
        archive_seed(out,variant,seed)
        del m
        if device.type=='cuda': torch.cuda.empty_cache()
    print('Finished',a.work,flush=True)
if __name__=='__main__': main()



