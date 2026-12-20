"""Kiểm tra nhanh toàn bộ backend mà KHÔNG cần mô hình đã huấn luyện.
Tạo mô hình trọng số ngẫu nhiên trong thư mục tạm rồi gọi thử các API.
Cách chạy:  python scripts/selftest.py        (chỉ kiểm tra cài đặt/luồng xử lý, không phản ánh chất lượng mô hình)
Thêm --serve để mở giao diện web với mô hình thử này (http://127.0.0.1:8000)."""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2
import numpy as np
import torch


def make_demo_model(dirpath: Path, backbone="MobileNetV3Large"):
    from app import ham_common
    from app.model_def import HAM10000MultimodalModel
    torch.manual_seed(0)
    model = HAM10000MultimodalModel(backbone, True, True, pretrained=False)
    # chạy vài batch ở chế độ train để BatchNorm có thống kê khác mặc định
    model.train()
    for _ in range(3):
        model(torch.randn(8, 3, 224, 224), torch.randn(8, 5), torch.randn(8, 90))
    torch.save({"model_state_dict": model.state_dict()}, dirpath / f"final_{backbone}_image_metadata_color.pth")
    cols = list(ham_common.color_features_from_bgr(np.zeros((224, 224, 3), np.uint8)).keys())
    card = {
        "model_version": "DEMO-random-weights", "backbone": backbone, "experiment": "image_metadata_color",
        "run_mode": "demo", "dataset_version": "demo", "image_size": 224,
        "class_names": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        "imagenet_mean": [0.485, 0.456, 0.406], "imagenet_std": [0.229, 0.224, 0.225],
        "tabular_params": {"age_median": 50.0, "age_mean": 50.0, "age_scale": 16.0, "color_columns": cols,
                           "color_mean": [0.0] * 90, "color_scale": [1.0] * 90},
        "quality_thresholds": {"blur_min": 5.0, "brightness_min": 40.0, "brightness_max": 230.0},
        "cv_performance": {"bacc": 0.0, "bacc_ci95": [0.0, 0.0], "macro_f1": 0.0, "n_boot": 0,
                           "scheme": "mô hình thử, không có số liệu"},
        "disclaimer": "Nguyên mẫu nghiên cứu. KHÔNG phải thiết bị y tế, không thay thế chẩn đoán của bác sĩ.",
    }
    (dirpath / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")


def synthetic_lesion(size=600, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((size * 3 // 4, size, 3), (150, 170, 215), np.uint8)               # nền da (BGR)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    d = np.hypot(yy - img.shape[0] * 0.5, (xx - size * 0.5) * 1.1)
    blob = np.clip(1 - d / (size * 0.2), 0, 1)[..., None]
    img = (img * (1 - 0.7 * blob) + np.array([35, 55, 90]) * 0.7 * blob).astype(np.uint8)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)
    return img


def main():
    serve = "--serve" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="ham_selftest_"))
    (tmp / "model").mkdir()
    os.environ["MODEL_DIR"] = str(tmp / "model")
    os.environ["DATABASE_URL"] = f"sqlite:///{(tmp / 'test.sqlite').as_posix()}"
    make_demo_model(tmp / "model")
    ok, buf = cv2.imencode(".jpg", synthetic_lesion())
    sample = tmp / "sample.jpg"
    sample.write_bytes(buf.tobytes())

    if serve:
        import uvicorn
        print("Mô hình THỬ (trọng số ngẫu nhiên). Ảnh mẫu:", sample)
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
        return

    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    results = []

    def check(name, cond, extra=""):
        results.append(cond)
        print(("[ĐẠT]  " if cond else "[LỖI]  ") + name + (f" - {extra}" if extra else ""))

    h = c.get("/api/health").json()
    check("health", h["status"] == "ok", f"{h['device']} / {h['database']}")
    r = c.post("/api/analyze", files={"file": ("a.jpg", sample.read_bytes(), "image/jpeg")}, data={"age": "55", "sex": "male"})
    j = r.json()
    check("analyze trả 200", r.status_code == 200, f"tổng {j.get('timing_ms', {}).get('total_ms')} ms")
    check("7 xác suất cộng bằng 1", abs(sum(p["p"] for p in j["probabilities"]) - 1) < 1e-4)
    rel = j["explanation"]["reliability"]
    check("có Grad-CAM + độ tin cậy giải thích", j["explanation"]["overlay"].startswith("data:image/jpeg")
          and len(rel["p_cam"]) == len(rel["fractions"]) == len(rel["p_random"]),
          f"AUC cam {rel['auc_cam']:.3f} vs ngẫu nhiên {rel['auc_random']:.3f}, mức {rel['level']}")
    r2 = c.post("/api/analyze", files={"file": ("a.jpg", sample.read_bytes(), "image/jpeg")}, data={"explain": "false"})
    check("explain=false bỏ qua Grad-CAM", r2.status_code == 200 and r2.json()["explanation"] is None)
    other = [p["code"] for p in j["probabilities"]][1]
    r3 = c.post("/api/analyze", files={"file": ("a.jpg", sample.read_bytes(), "image/jpeg")}, data={"explain_class": other})
    check("giải thích nhóm khác", r3.status_code == 200 and r3.json()["explanation"]["target"]["code"] == other)
    blur = cv2.GaussianBlur(synthetic_lesion(), (0, 0), 25)
    rb = c.post("/api/analyze", files={"file": ("b.jpg", cv2.imencode(".jpg", blur)[1].tobytes(), "image/jpeg")})
    check("ảnh mờ bị từ chối (422)", rb.status_code == 422 and "anh_qua_mo" in rb.json()["quality"]["reasons"])
    rf = c.post("/api/analyze", files={"file": ("b.jpg", cv2.imencode(".jpg", blur)[1].tobytes(), "image/jpeg")}, data={"force": "true"})
    check("force=true vẫn phân tích ảnh mờ", rf.status_code == 200)
    check("file không phải ảnh -> 400", c.post("/api/analyze", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400)
    check("tuổi ngoài 0-120 -> 422", c.post("/api/analyze", files={"file": ("a.jpg", sample.read_bytes(), "image/jpeg")}, data={"age": "200"}).status_code == 422)
    hist = c.get("/api/history").json()
    check("lịch sử ghi đủ", hist["total"] == 5, f"{hist['total']} bản ghi")
    check("xóa bản ghi", c.delete(f"/api/history/{hist['items'][0]['id']}").status_code == 200)
    st = c.get("/api/stats").json()
    check("stats", st["latency_total_ms"] is not None, str(st["latency_total_ms"]))
    check("model info", c.get("/api/model").json()["backbone"] == "MobileNetV3Large")
    print(f"\n{sum(results)}/{len(results)} đạt")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
