"""Backend FastAPI: API phân tích ảnh + giải thích Grad-CAM + lịch sử, và phục vụ giao diện web.
Nguyên mẫu nghiên cứu, KHÔNG phải thiết bị y tế."""
import hashlib
import time
import uuid
from datetime import datetime, timezone
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, desc, func, select

from . import config, ham_common
from .classes import CLASS_INFO, describe
from .db import ScanRecord, SessionLocal, init_db
from .inference import Engine, ModelNotReady

THUMBS = config.ROOT / "backend" / "data" / "thumbs"  # ảnh thu nhỏ cho lịch sử

DISCLAIMER_DEFAULT = ("Nguyên mẫu nghiên cứu. Kết quả chỉ mang tính tham khảo, KHÔNG phải thiết bị y tế "
                      "và không thay thế chẩn đoán của bác sĩ.")

app = FastAPI(title="Phân loại tổn thương da có giải thích (nguyên mẫu nghiên cứu)", version="1.0.0")
init_db()

ENGINE: Optional[Engine] = None
ENGINE_ERROR: Optional[str] = None
try:
    ENGINE = Engine(config.MODEL_DIR)
except ModelNotReady as exc:
    ENGINE_ERROR = str(exc)


@app.middleware("http")
async def timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


def _need_engine() -> Engine:
    if ENGINE is None:
        raise HTTPException(503, ENGINE_ERROR or "Mô hình chưa sẵn sàng.")
    return ENGINE


def _record_dict(r: ScanRecord) -> dict:
    return {
        "id": r.id, "request_id": r.request_id, "created_at": r.created_at.isoformat() if r.created_at else None,
        "status": r.status, "filename": r.filename, "age": r.age, "sex": r.sex,
        "prediction": describe(r.pred_class) if r.pred_class else None, "confidence": r.confidence,
        "probabilities": r.probabilities,
        "quality": {"ok": r.quality_ok, "reasons": r.quality_reasons, "blur_var": r.blur_var, "brightness": r.brightness},
        "explain_level": r.explain_level, "explain_score": r.explain_score,
        "total_ms": r.total_ms, "model_version": r.model_version,
    }


@app.get("/api/health")
def health():
    return {"status": "ok" if ENGINE else "no_model", "detail": ENGINE_ERROR,
            "model_version": ENGINE.card["model_version"] if ENGINE else None,
            "device": str(ENGINE.device) if ENGINE else None,
            "database": "postgresql" if config.DATABASE_URL.startswith("postgresql") else "sqlite"}


@app.get("/api/model")
def model_info():
    e = _need_engine()
    c = e.card
    return {
        "model_version": c["model_version"], "backbone": c["backbone"], "experiment": c["experiment"],
        "run_mode": c.get("run_mode"), "dataset_version": c.get("dataset_version"),
        "classes": [describe(n) for n in e.class_names], "image_size": e.size,
        "quality_thresholds": e.quality_th, "cv_performance": c.get("cv_performance"),
        "selection_reason": c.get("selection_reason"), "global_xai": e.global_xai,
        "device": str(e.device), "checkpoint": e.ckpt_name,
        "explain_levels": {"high": config.EXPLAIN_LEVEL_HIGH, "mid": config.EXPLAIN_LEVEL_MID,
                           "steps": config.DELETION_STEPS, "random_orders": config.DELETION_RANDOM_ORDERS},
        "disclaimer": c.get("disclaimer", DISCLAIMER_DEFAULT),
    }


@app.post("/api/analyze")
def analyze(
    file: UploadFile = File(...),
    age: Optional[float] = Form(None),
    sex: Optional[str] = Form(None),
    force: bool = Form(False),
    explain: bool = Form(True),
    explain_class: Optional[str] = Form(None),
):
    e = _need_engine()
    t_start = time.perf_counter()
    request_id = str(uuid.uuid4())
    timing: dict = {}

    raw = file.file.read(int(config.MAX_UPLOAD_MB * 1024 * 1024) + 1)
    if len(raw) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Ảnh lớn hơn {config.MAX_UPLOAD_MB:g} MB. Hãy nén hoặc thu nhỏ ảnh.")
    if not raw:
        raise HTTPException(400, "File rỗng.")
    if age is not None and not (0 <= age <= 120):
        raise HTTPException(422, "Tuổi phải nằm trong khoảng 0-120.")
    if explain_class is not None and explain_class not in CLASS_INFO:
        raise HTTPException(422, "Nhóm cần giải thích không hợp lệ.")

    t0 = time.perf_counter()
    try:
        bgr = ham_common.decode_image_bytes(raw)
    except ValueError as exc:
        raise HTTPException(400, "Không đọc được ảnh. Hãy dùng file JPG hoặc PNG.") from exc
    bgr = ham_common.resize_bgr(bgr, e.size)
    rgb = ham_common.bgr_to_rgb(bgr)
    timing["decode_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    qm = ham_common.quality_metrics(rgb)
    reasons = ham_common.check_quality(qm, e.quality_th)
    timing["quality_ms"] = (time.perf_counter() - t0) * 1000
    quality = {"ok": not reasons, "reasons": reasons, "blur_var": qm["blur_var"], "brightness": qm["brightness"],
               "thresholds": {k: e.quality_th[k] for k in ("blur_min", "brightness_min", "brightness_max")}}

    sha = hashlib.sha256(raw).hexdigest()
    base = dict(request_id=request_id, image_sha256=sha, filename=(file.filename or "")[:255], age=age, sex=sex,
                blur_var=qm["blur_var"], brightness=qm["brightness"], quality_ok=not reasons,
                quality_reasons=reasons, model_version=e.card["model_version"])

    if reasons and not force:
        total = (time.perf_counter() - t_start) * 1000
        with SessionLocal() as s:
            s.add(ScanRecord(status="rejected_quality", total_ms=total, **base))
            s.commit()
        return JSONResponse(status_code=422, content={
            "error": "quality", "message": "Ảnh chưa đạt yêu cầu chất lượng.", "quality": quality,
            "request_id": request_id})

    out = e.analyze(bgr, rgb, age, sex, explain_on=explain, explain_class=explain_class, seed_hex=sha)
    timing.update({k: round(v, 2) for k, v in out["timing"].items()})
    probs = out["probs"]
    k = out["pred"]
    exp = out["explanation"]
    rel = exp["reliability"] if exp else None

    t0 = time.perf_counter()
    total_core = (time.perf_counter() - t_start) * 1000
    with SessionLocal() as s:
        rec = ScanRecord(
            status="ok", pred_class=e.class_names[k], confidence=float(probs[k]),
            probabilities={c: float(p) for c, p in zip(e.class_names, probs)},
            explain_level=rel["level"] if rel else None, explain_score=rel["score"] if rel else None,
            auc_cam=rel["auc_cam"] if rel else None, auc_random=rel["auc_random"] if rel else None,
            inference_ms=out["timing"]["inference_ms"], total_ms=total_core, **base)
        s.add(rec)
        s.commit()
        record_id = rec.id
    THUMBS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(THUMBS / f"{record_id}.jpg"), bgr)
    timing["db_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    timing["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

    ranked = sorted(({**describe(c), "p": float(p)} for c, p in zip(e.class_names, probs)),
                    key=lambda d: -d["p"])
    return {
        "id": record_id, "request_id": request_id,
        "prediction": {**describe(e.class_names[k]), "confidence": float(probs[k])},
        "probabilities": ranked, "quality": quality, "explanation": exp,
        "input": {"age": age, "sex": out["sex_norm"]},
        "timing_ms": timing, "model_version": e.card["model_version"], "run_mode": e.card.get("run_mode"),
        "disclaimer": e.card.get("disclaimer", DISCLAIMER_DEFAULT),
    }


@app.get("/api/history")
def history(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
    with SessionLocal() as s:
        total = s.scalar(select(func.count(ScanRecord.id)))
        rows = s.scalars(select(ScanRecord).order_by(desc(ScanRecord.id)).limit(limit).offset(offset)).all()
    return {"total": total, "items": [_record_dict(r) for r in rows]}


@app.get("/api/history/{record_id}/image")
def record_image(record_id: int):
    path = THUMBS / f"{record_id}.jpg"
    if not path.is_file():
        raise HTTPException(404, "Không có ảnh.")
    return FileResponse(path)


@app.delete("/api/history/{record_id}")
def delete_record(record_id: int):
    with SessionLocal() as s:
        res = s.execute(delete(ScanRecord).where(ScanRecord.id == record_id))
        s.commit()
    if res.rowcount == 0:
        raise HTTPException(404, "Không tìm thấy bản ghi.")
    (THUMBS / f"{record_id}.jpg").unlink(missing_ok=True)
    return {"deleted": record_id}


@app.get("/api/stats")
def stats():
    with SessionLocal() as s:
        total = s.scalar(select(func.count(ScanRecord.id)))
        rejected = s.scalar(select(func.count(ScanRecord.id)).where(ScanRecord.status == "rejected_quality"))
        lat = [r for r in s.scalars(select(ScanRecord.total_ms).where(ScanRecord.status == "ok")
                                    .order_by(desc(ScanRecord.id)).limit(500)).all()]
        inf = [r for r in s.scalars(select(ScanRecord.inference_ms).where(ScanRecord.status == "ok")
                                    .order_by(desc(ScanRecord.id)).limit(500)).all() if r is not None]
        by_class = dict(s.execute(select(ScanRecord.pred_class, func.count(ScanRecord.id))
                                  .where(ScanRecord.status == "ok").group_by(ScanRecord.pred_class)).all())

    def pct(a):
        return {f"p{q}": round(float(np.percentile(a, q)), 1) for q in (50, 95, 99)} if a else None

    return {"total": total, "rejected_quality": rejected, "n_latency": len(lat),
            "latency_total_ms": pct(lat), "latency_inference_ms": pct(inf), "by_class": by_class}


# Giao diện web (thư mục frontend/): mount sau cùng để không che các đường /api
if config.FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="frontend")
