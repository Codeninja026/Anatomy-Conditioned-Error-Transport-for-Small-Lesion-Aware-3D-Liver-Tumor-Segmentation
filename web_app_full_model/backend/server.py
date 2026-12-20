"""FastAPI server: upload -> live two-stage cascade -> report/downloads.

Run (from web_app_full_model/):
    python -m uvicorn backend.server:app --host 0.0.0.0 --port 8080
or simply:  python backend/server.py
Serves the built frontend from ../frontend on the same origin/port, so the
same build works on LAN, localhost, or a public host without code changes.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import imaging
from pipeline import CascadePredictor
from preprocess import load_ct, load_gt_mask
from report import build_report

BACKEND_DIR = Path(__file__).resolve().parent
APP_ROOT = BACKEND_DIR.parent
FRONTEND_DIR = APP_ROOT / "frontend"
JOBS_DIR = APP_ROOT / "jobs"
SAMPLE_DIR = APP_ROOT / "sample"
SAMPLE_FILE = SAMPLE_DIR / "demo_ct.nii.gz"
SAMPLE_MANIFEST = SAMPLE_DIR / "manifest.json"

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))
JOB_TTL_HOURS = float(os.environ.get("JOB_TTL_HOURS", "48"))

if os.environ.get("TORCH_THREADS"):
    import torch

    torch.set_num_threads(int(os.environ["TORCH_THREADS"]))

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _startup()
    yield


app = FastAPI(title="Liver/Tumor Segmentation — ACET-Net two-stage demo", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    allow_credentials=False,
)

predictor = CascadePredictor()
_work_q: "queue.Queue[str]" = queue.Queue()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


class Job:
    def __init__(self, job_id: str, params: dict):
        self.id = job_id
        self.dir = JOBS_DIR / job_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.params = params
        self.status = "queued"
        self.events: list[dict] = []
        self.error: str | None = None
        self.created = time.time()

    def add_event(self, ev: dict) -> None:
        ev = dict(ev)
        ev["seq"] = len(self.events)
        ev["job_id"] = self.id
        self.events.append(ev)

    def public(self) -> dict:
        return {
            "job_id": self.id, "status": self.status, "error": self.error,
            "params": self.params, "events_count": len(self.events),
            "created": self.created,
        }


def _save_event_report(job: Job, report: dict) -> None:
    (job.dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _load_report(job: Job) -> dict | None:
    p = job.dir / "report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _load_meta(job: Job) -> dict:
    path = job.dir / "meta.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="job metadata not ready (still running or failed)")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_meta_optional(job: Job) -> dict | None:
    path = job.dir / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _npy(job: Job, name: str, mmap: bool = False):
    path = job.dir / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{name} not ready for this job")
    return np.load(path, mmap_mode="r" if mmap else None)


def _worker() -> None:
    while True:
        job_id = _work_q.get()
        with _jobs_lock:
            job = _jobs.get(job_id)
        if job is None:
            continue
        _run_job(job)


def _run_job(job: Job) -> None:
    job.status = "running"
    job.add_event({"type": "status", "message": "Loading CT and preprocessing..."})
    try:
        ct_path = job.dir / job.params["ct_filename"]
        loaded = load_ct(ct_path)
        image_hwd = loaded["image"]
        spacing_xyz = loaded["spacing_xyz"]
        np.save(job.dir / "ct_hwd.npy", image_hwd.astype(np.float16))

        gt_zyx = None
        if job.params.get("gt_filename"):
            gt_hwd = load_gt_mask(job.dir / job.params["gt_filename"], image_hwd.shape)
            gt_zyx = np.ascontiguousarray(gt_hwd.transpose(2, 0, 1))
            np.save(job.dir / "gt_zyx.npy", gt_zyx)

        job.add_event({
            "type": "preprocessed",
            "original_shape": list(loaded["original_shape"]),
            "original_spacing": [round(float(v), 4) for v in loaded["original_spacing"]],
            "spacing_xyz": [round(float(v), 4) for v in spacing_xyz],
            "volume_shape_hwd": list(image_hwd.shape),
        })

        result = predictor.predict(
            image_hwd, spacing_xyz,
            roi_threshold=float(job.params.get("roi_threshold", 0.05)),
            pad_mm=float(job.params.get("pad_mm", 50.0)),
            tta=bool(job.params.get("tta", False)),
            callback=job.add_event,
        )
        prob = result["prob_zyx"]
        pred = result["pred_zyx"]
        s1_prob = result["stage1_prob_zyx"]
        spacing_zyx = result["spacing_zyx"]
        np.save(job.dir / "prob_zyx.npy", prob.astype(np.float16))
        np.save(job.dir / "pred_zyx.npy", pred)
        np.save(job.dir / "stage1_prob_zyx.npy", s1_prob.astype(np.float16))

        meta = {
            "spacing_xyz": [float(v) for v in spacing_xyz],
            "spacing_zyx": [float(v) for v in spacing_zyx],
            "shape_zyx": list(pred.shape),
            "roi_box_zyx": result["roi_box_zyx"],
            "timings": result["timings"],
            "params": job.params,
            "max_slice_z": int(pred.shape[0] - 1),
        }
        (job.dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        report = build_report(
            pred_zyx=pred, prob_zyx=prob, spacing_zyx=spacing_zyx,
            stage1_prob_zyx=s1_prob, roi_box_zyx=result["roi_box_zyx"],
            gt_zyx=gt_zyx, timings=result["timings"],
            models=predictor.models_info(),
        )
        _save_event_report(job, report)
        job.status = "done"
        job.add_event({"type": "done", "report": report, "meta": meta})
    except Exception as exc:  # surface to UI, keep server alive
        import traceback

        traceback.print_exc()
        job.status = "error"
        job.error = f"{type(exc).__name__}: {exc}"
        job.add_event({"type": "error", "message": job.error})


def _get_job(job_id: str) -> Job:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        # allow fetching persisted jobs after a restart (read-only views)
        d = JOBS_DIR / job_id
        if (d / "meta.json").exists():
            job = Job(job_id, {})
            job.status = "done"
            with _jobs_lock:
                _jobs[job_id] = job
            return job
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    return job


def _read_upload(f: UploadFile, dest: Path) -> None:
    name = Path(f.filename or "").name
    if not name.lower().endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail="Only .nii / .nii.gz files are supported")
    data = f.file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit")
    dest.write_bytes(data)


def _startup() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    # purge stale job folders
    cutoff = time.time() - JOB_TTL_HOURS * 3600
    for d in JOBS_DIR.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
    threading.Thread(target=_worker, daemon=True).start()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "models": predictor.models_info(),
            "max_upload_mb": MAX_UPLOAD_MB, "jobs_known": len(_jobs)}


@app.get("/api/sample/info")
def sample_info() -> dict:
    return {"available": SAMPLE_FILE.exists(),
            "size_mb": round(SAMPLE_FILE.stat().st_size / 1e6, 2) if SAMPLE_FILE.exists() else None}


@app.get("/api/sample/download")
def sample_download() -> FileResponse:
    if not SAMPLE_FILE.exists():
        raise HTTPException(status_code=404, detail="sample not found")
    return FileResponse(SAMPLE_FILE, filename="demo_ct.nii.gz",
                        media_type="application/gzip")


def _load_manifest() -> dict:
    if not SAMPLE_MANIFEST.exists():
        return {"samples": []}
    return json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))


@app.get("/api/samples")
def list_samples() -> dict:
    manifest = _load_manifest()
    samples = []
    for s in manifest.get("samples", []):
        ct_ok = (SAMPLE_DIR / s["ct"]).exists()
        gt_ok = bool(s.get("gt")) and (SAMPLE_DIR / s["gt"]).exists()
        item = dict(s)
        item["ct_available"] = ct_ok
        item["gt_available"] = gt_ok
        item["ct_url"] = f"/api/samples/{s['id']}/ct"
        item["gt_url"] = f"/api/samples/{s['id']}/gt" if gt_ok else None
        samples.append(item)
    return {"samples": samples, "count": len(samples)}


def _sample_file(sample_id: str, kind: str) -> Path:
    manifest = _load_manifest()
    match = next((s for s in manifest.get("samples", []) if s["id"] == sample_id), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"unknown sample {sample_id}")
    if kind == "ct":
        path = SAMPLE_DIR / match["ct"]
    elif kind == "gt":
        if not match.get("gt"):
            raise HTTPException(status_code=404, detail="sample has no GT mask")
        path = SAMPLE_DIR / match["gt"]
    else:
        raise HTTPException(status_code=400, detail="kind must be ct|gt")
    if not path.resolve().is_relative_to(SAMPLE_DIR.resolve()) or not path.exists():
        raise HTTPException(status_code=404, detail="sample file missing")
    return path


@app.get("/api/samples/{sample_id}/ct")
def sample_ct(sample_id: str) -> FileResponse:
    path = _sample_file(sample_id, "ct")
    return FileResponse(path, filename=path.name, media_type="application/gzip")


@app.get("/api/samples/{sample_id}/gt")
def sample_gt(sample_id: str) -> FileResponse:
    path = _sample_file(sample_id, "gt")
    return FileResponse(path, filename=path.name, media_type="application/gzip")


@app.post("/api/jobs")
async def create_job(
    ct: UploadFile = File(...),
    gt: UploadFile | None = File(default=None),
    roi_threshold: float = Form(0.05),
    pad_mm: float = Form(50.0),
    tta: bool = Form(False),
) -> dict:
    job_id = uuid.uuid4().hex[:12]
    params = {
        "roi_threshold": roi_threshold, "pad_mm": pad_mm, "tta": tta,
        "ct_filename": "input.nii.gz", "gt_filename": None,
    }
    job = Job(job_id, params)
    with _jobs_lock:
        _jobs[job_id] = job
    _read_upload(ct, job.dir / "input.nii.gz")
    if gt is not None and gt.filename:
        _read_upload(gt, job.dir / "gt_input.nii.gz")
        params["gt_filename"] = "gt_input.nii.gz"
    _work_q.put(job_id)
    return job.public()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = _get_job(job_id)
    out = job.public()
    report = _load_report(job)
    if report is not None:
        out["report"] = report
    meta = _load_meta_optional(job)
    if meta is not None:
        out["meta"] = meta
    return out


@app.get("/api/jobs/{job_id}/events")
def get_events(job_id: str, since: int = 0) -> dict:
    job = _get_job(job_id)
    return {"events": job.events[since:], "status": job.status}


@app.websocket("/ws/{job_id}")
async def ws_job(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    try:
        job = _get_job(job_id)
    except HTTPException:
        await websocket.close(code=1008)
        return
    sent = 0
    try:
        while True:
            while sent < len(job.events):
                await websocket.send_json(job.events[sent])
                sent += 1
            if job.status in ("done", "error") and sent >= len(job.events):
                break
            await _sleep(0.25)
    except WebSocketDisconnect:
        return


async def _sleep(sec: float) -> None:
    import asyncio

    await asyncio.sleep(sec)


def _png_response(rgb: np.ndarray, width: int = 512) -> Response:
    return Response(content=imaging.to_png_bytes(rgb, width=width), media_type="image/png")


@app.get("/api/jobs/{job_id}/slice.png")
def slice_png(job_id: str, z: int = 0, kind: str = "ct", width: int = 512) -> Response:
    job = _get_job(job_id)
    meta = _load_meta(job)
    z = int(np.clip(z, 0, meta["max_slice_z"]))
    ct = _npy(job, "ct_hwd.npy", mmap=True)[:, :, z].astype(np.float32)
    if kind == "ct":
        return _png_response(imaging.gray(ct), width)
    if kind == "stage1":
        s1 = _npy(job, "stage1_prob_zyx.npy", mmap=True)[z].astype(np.float32)
        return _png_response(imaging.heat_on_ct(ct, s1, "viridis", 0.8), width)
    if kind == "pred":
        pred = _npy(job, "pred_zyx.npy", mmap=True)[z]
        return _png_response(imaging.overlay(ct, pred), width)
    if kind == "prob":
        prob = _npy(job, "prob_zyx.npy", mmap=True)[:, z].astype(np.float32)
        return _png_response(imaging.heat_on_ct(ct, prob[2], "jet", 0.85), width)
    if kind == "liverprob":
        prob = _npy(job, "prob_zyx.npy", mmap=True)[:, z].astype(np.float32)
        return _png_response(imaging.heat_on_ct(ct, prob[1], "plasma", 0.8), width)
    if kind == "gt":
        gt = _npy(job, "gt_zyx.npy", mmap=True)[z]
        return _png_response(imaging.overlay_gt(ct, gt), width)
    if kind == "diff":
        pred = _npy(job, "pred_zyx.npy", mmap=True)[z]
        gt = _npy(job, "gt_zyx.npy", mmap=True)[z]
        return _png_response(imaging.diff_tumor(ct, pred, gt), width)
    if kind == "uncertainty":
        prob = _npy(job, "prob_zyx.npy", mmap=True)[:, z].astype(np.float32)
        ent = imaging.apply_lut(np.clip(-(np.clip(prob, 1e-6, 1) * np.log(np.clip(prob, 1e-6, 1))).sum(0) / np.log(3.0), 0, 1), "magma")
        base = imaging.gray(ct).astype(np.float32)
        wgt = 0.75
        return _png_response(np.clip((1 - wgt) * base + wgt * ent.astype(np.float32), 0, 255).astype(np.uint8), width)
    raise HTTPException(status_code=400, detail=f"unknown slice kind {kind}")


@app.get("/api/jobs/{job_id}/profile")
def slice_profile(job_id: str) -> dict:
    """Per-slice area profile (prediction vs GT) for charts."""
    job = _get_job(job_id)
    cache = job.dir / "profile.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    meta = _load_meta(job)
    sp = meta["spacing_zyx"]
    pred = _npy(job, "pred_zyx.npy", mmap=True)
    prob = _npy(job, "prob_zyx.npy", mmap=True)
    has_gt = (job.dir / "gt_zyx.npy").exists()
    gt = np.load(job.dir / "gt_zyx.npy", mmap_mode="r") if has_gt else None
    n = int(pred.shape[0])
    pred_tumor, pred_liver, gt_tumor, gt_liver, mean_prob = [], [], [], [], []
    for z in range(n):
        p = np.asarray(pred[z])
        pred_tumor.append(int((p == 2).sum()))
        pred_liver.append(int((p == 1).sum()))
        mean_prob.append(float(np.asarray(prob[2, z]).mean()))
        if gt is not None:
            g = np.asarray(gt[z])
            gt_tumor.append(int((g == 2).sum()))
            gt_liver.append(int((g == 1).sum()))
    out = {
        "slices": n,
        "spacing_zyx": [float(v) for v in sp],
        "voxel_area_mm2": float(sp[1] * sp[2]),
        "voxel_volume_mm3": float(sp[0] * sp[1] * sp[2]),
        "pred_tumor_voxels": pred_tumor,
        "pred_liver_voxels": pred_liver,
        "mean_tumor_prob": mean_prob,
        "has_gt": gt is not None,
        "gt_tumor_voxels": gt_tumor,
        "gt_liver_voxels": gt_liver,
    }
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


@app.post("/api/jobs/{job_id}/gradcam")
def gradcam_compute(job_id: str) -> dict:
    job = _get_job(job_id)
    meta = _load_meta(job)
    cam_path = job.dir / "gradcam.npy"
    if cam_path.exists():
        return {"cached": True, "meta": json.loads((job.dir / "gradcam.json").read_text())}
    ct_hwd = _npy(job, "ct_hwd.npy").astype(np.float32)
    prob = _npy(job, "prob_zyx.npy").astype(np.float32)
    result = predictor.gradcam_best_patch(ct_hwd, prob)
    np.save(cam_path, result["cam_zyx"].astype(np.float16))
    info = {k: v for k, v in result.items() if k != "cam_zyx"}
    (job.dir / "gradcam.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"cached": False, "meta": info}


@app.get("/api/jobs/{job_id}/gradcam.png")
def gradcam_png(job_id: str, z: int = 0, width: int = 512) -> Response:
    job = _get_job(job_id)
    if not (job.dir / "gradcam.npy").exists():
        raise HTTPException(status_code=404, detail="Grad-CAM not computed yet (POST first)")
    info = json.loads((job.dir / "gradcam.json").read_text())
    z0, y0, x0 = info["patch_start_zyx"]
    vd, vh, vw = info["valid_shape_zyx"]
    lz = int(np.clip(z - z0, 0, vd - 1))
    cam_patch = _npy(job, "gradcam.npy", mmap=True)[lz, :vh, :vw].astype(np.float32)
    ct = _npy(job, "ct_hwd.npy", mmap=True)[:, :, z0 + lz].astype(np.float32)
    # place the patch-sized CAM into a full-slice canvas before compositing
    cam_full = np.zeros_like(ct)
    cam_full[y0:y0 + vh, x0:x0 + vw] = cam_patch
    return _png_response(imaging.heat_on_ct(ct, cam_full, "jet", 0.65), width)


@app.get("/api/jobs/{job_id}/metrics")
def metrics_at_threshold(job_id: str, threshold: float = 0.5) -> dict:
    """Recompute report at a tumor-probability threshold (uses stored prob volume)."""
    job = _get_job(job_id)
    meta = _load_meta(job)
    prob = _npy(job, "prob_zyx.npy").astype(np.float32)
    if threshold is None or threshold < 0:
        pred = prob.argmax(axis=0).astype(np.uint8)
        mode, thr = "argmax", None
    else:
        non_tumor = prob[:2].argmax(axis=0).astype(np.uint8)
        pred = np.where(prob[2] >= threshold, 2, non_tumor).astype(np.uint8)
        mode, thr = "threshold", float(threshold)
    gt = np.load(job.dir / "gt_zyx.npy") if (job.dir / "gt_zyx.npy").exists() else None
    s1 = np.load(job.dir / "stage1_prob_zyx.npy").astype(np.float32) \
        if (job.dir / "stage1_prob_zyx.npy").exists() else None
    report = build_report(
        pred_zyx=pred, prob_zyx=prob, spacing_zyx=tuple(meta["spacing_zyx"]),
        stage1_prob_zyx=s1, roi_box_zyx=meta["roi_box_zyx"],
        threshold_mode=mode, tumor_threshold=thr, gt_zyx=gt,
        timings=meta.get("timings", {}), models=predictor.models_info(),
    )
    return report


def _nii_download(job: Job, kind: str) -> Path:
    meta = _load_meta(job)
    spacing_xyz = meta["spacing_xyz"]
    out = job.dir / f"{kind}.nii.gz"
    if out.exists():
        return out
    if kind == "pred":
        arr = _npy(job, "pred_zyx.npy").astype(np.uint8).transpose(2, 1, 0)  # HWD
    elif kind == "tumor_prob":
        arr = _npy(job, "prob_zyx.npy", mmap=True)[2].astype(np.float32).transpose(2, 1, 0)
    else:
        raise HTTPException(status_code=400, detail="kind must be pred|tumor_prob")
    aff = np.diag([spacing_xyz[0], spacing_xyz[1], spacing_xyz[2], 1.0])
    nii = nib.Nifti1Image(arr, aff)
    nii.header.set_zooms(tuple(spacing_xyz))
    nib.save(nii, str(out))
    return out


@app.get("/api/jobs/{job_id}/download/{kind}")
def download(job_id: str, kind: str) -> FileResponse:
    job = _get_job(job_id)
    if kind == "report":
        p = job.dir / "report.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="report not ready")
        return FileResponse(p, filename=f"{job_id}_report.json", media_type="application/json")
    if kind == "gt":
        p = job.dir / "gt_input.nii.gz"
        if not p.exists():
            raise HTTPException(status_code=404, detail="no ground-truth mask for this job")
        return FileResponse(p, filename=f"{job_id}_gt.nii.gz", media_type="application/gzip")
    path = _nii_download(job, kind)
    return FileResponse(path, filename=f"{job_id}_{kind}.nii.gz", media_type="application/gzip")


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    job = _get_job(job_id)
    shutil.rmtree(job.dir, ignore_errors=True)
    with _jobs_lock:
        _jobs.pop(job_id, None)
    return {"deleted": job_id}


# ---------------------------------------------------------------- static UI
if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="assets")


@app.get("/")
def index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"error": "frontend not found", "detail": str(index_file)}, status_code=500)
    return FileResponse(index_file, media_type="text/html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", "8080")))
