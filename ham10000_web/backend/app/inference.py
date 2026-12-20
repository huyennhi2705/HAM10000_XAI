"""Nạp mô hình PyTorch đã huấn luyện và chạy suy luận + giải thích."""
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import config, explain, ham_common
from .classes import describe
from .model_def import BACKBONES, EXPERIMENTS, HAM10000MultimodalModel


class ModelNotReady(RuntimeError):
    pass


class Engine:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        card_path = model_dir / "model_card.json"
        ckpts = sorted(model_dir.glob("final_*.pth"))
        if not card_path.is_file() or not ckpts:
            raise ModelNotReady(
                f"Chưa có mô hình trong {model_dir}. Cần model_card.json và final_*.pth "
                "(chạy: python scripts/export_model.py).")
        self.card = json.loads(card_path.read_text(encoding="utf-8"))
        self.class_names = self.card["class_names"]
        self.size = int(self.card["image_size"])
        tp = self.card["tabular_params"]
        self.tp = tp
        self.color_cols = tp["color_columns"]
        self.color_mean = np.array(tp["color_mean"], dtype=np.float64)
        self.color_scale = np.array(tp["color_scale"], dtype=np.float64)
        self.quality_th = self.card["quality_thresholds"]
        self.mean = torch.tensor(self.card["imagenet_mean"], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(self.card["imagenet_std"], dtype=torch.float32).view(1, 3, 1, 1)

        torch.set_num_threads(config.TORCH_THREADS)
        want = config.DEVICE
        self.device = torch.device("cuda" if (want == "auto" and torch.cuda.is_available()) or want == "cuda" else "cpu")

        backbone, experiment = self.card["backbone"], self.card["experiment"]
        if backbone not in BACKBONES or experiment not in EXPERIMENTS:
            raise ModelNotReady(f"Không nhận ra backbone/experiment: {backbone}/{experiment}")
        use_meta, use_color = EXPERIMENTS[experiment]
        ckpt_path = ckpts[-1]
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = HAM10000MultimodalModel(backbone, use_meta, use_color, pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval().to(self.device)
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.ckpt_name = ckpt_path.name
        self.lock = threading.Lock()          # Grad-CAM dùng autograd trên một mô hình dùng chung
        self.global_xai = self._read_optional("xai_deletion_summary.json")
        self._warmup()

    def _read_optional(self, name):
        p = self.model_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def _warmup(self):
        x = torch.zeros(1, 3, self.size, self.size, device=self.device)
        m = torch.zeros(1, 5, device=self.device)
        c = torch.zeros(1, len(self.color_cols), device=self.device)
        with self.lock:
            cam, _ = explain.grad_cam(self.model, x, m, c, 0)
            explain.deletion_reliability(self.model, x, m, c, cam, 0, 3, 1, 0)

    # ---------- tiền xử lý (dùng chung ham_common với lúc huấn luyện) ----------
    def tabular(self, bgr_square, age, sex):
        tp = self.tp
        age_missing = 1.0 if age is None else 0.0
        age_v = tp["age_median"] if age is None else float(age)
        age_z = (age_v - tp["age_mean"]) / tp["age_scale"]
        sex = (sex or "unknown").lower()
        sex = {"m": "male", "f": "female", "nam": "male", "nu": "female", "nữ": "female"}.get(sex, sex)
        if sex not in ("male", "female"):
            sex = "unknown"
        meta = np.array([[age_z, age_missing, float(sex == "male"), float(sex == "female"), float(sex == "unknown")]], np.float32)
        feats = ham_common.color_features_from_bgr(bgr_square)
        color = ((np.array([feats[c] for c in self.color_cols]) - self.color_mean) / self.color_scale).astype(np.float32)[None]
        return meta, color, sex

    def analyze(self, bgr_square, rgb_square, age, sex, explain_on=True, explain_class=None, seed_hex="0"):
        timing = {}
        t0 = time.perf_counter()
        meta_np, color_np, sex_norm = self.tabular(bgr_square, age, sex)
        x = torch.from_numpy(rgb_square.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
        x = ((x - self.mean) / self.std).to(self.device)
        meta = torch.from_numpy(meta_np).to(self.device)
        color = torch.from_numpy(color_np).to(self.device)
        timing["preprocess_ms"] = (time.perf_counter() - t0) * 1000

        with self.lock:
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self.model(x, meta, color)
            probs = torch.softmax(logits.float(), 1)[0].cpu().numpy()
            timing["inference_ms"] = (time.perf_counter() - t0) * 1000
            pred = int(probs.argmax())
            target = pred
            if explain_class is not None and explain_class in self.class_names:
                target = self.class_names.index(explain_class)

            explanation = None
            if explain_on:
                t0 = time.perf_counter()
                cam, _ = explain.grad_cam(self.model, x, meta, color, target)
                timing["gradcam_ms"] = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
                rel = explain.deletion_reliability(
                    self.model, x, meta, color, cam, target,
                    config.DELETION_STEPS, config.DELETION_RANDOM_ORDERS, int(seed_hex[:8], 16))
                timing["reliability_ms"] = (time.perf_counter() - t0) * 1000
                rel = explain.reliability_summary(rel, config.EXPLAIN_LEVEL_HIGH, config.EXPLAIN_LEVEL_MID)
                t0 = time.perf_counter()
                original_uri, overlay_uri = explain.render_images(rgb_square, cam.cpu().numpy())
                timing["render_ms"] = (time.perf_counter() - t0) * 1000
                explanation = {
                    "method": "Grad-CAM tầng tích chập cuối",
                    "target": describe(self.class_names[target]),
                    "target_is_prediction": target == pred,
                    "image": original_uri, "overlay": overlay_uri,
                    "reliability": rel,
                }
        return {
            "probs": probs, "pred": pred, "sex_norm": sex_norm,
            "explanation": explanation, "timing": timing,
        }
