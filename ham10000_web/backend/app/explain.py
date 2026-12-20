"""Grad-CAM, độ tin cậy giải thích bằng phép xóa dần, và ảnh chồng bản đồ nhiệt."""
import base64

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x, meta, color, target):
    """Grad-CAM ở tầng tích chập cuối của backbone (giống CELL 24).
    Trả về (cam 0-1 kích thước SxS, logits)."""
    size = x.shape[-1]
    with torch.enable_grad():
        fmap = model.encode_image(x).detach().requires_grad_(True)
        logits = model.classify_features(fmap, meta, color)
        score = logits[0, target]
        (grad,) = torch.autograd.grad(score, fmap)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    lo, hi = cam.min(), cam.max()
    cam = (cam - lo) / (hi - lo + 1e-8)
    return cam, logits.detach()


def _rank_from_scores(scores, generator):
    flat = scores.flatten().cpu() + 1e-6 * torch.rand(scores.numel(), generator=generator)
    order = torch.argsort(flat, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel())
    return rank.to(scores.device)


@torch.no_grad()
def deletion_reliability(model, x, meta, color, cam, target, steps, n_random, seed):
    """Xóa dần điểm ảnh theo thứ tự Grad-CAM giảm dần và theo thứ tự ngẫu nhiên,
    ghi xác suất của lớp được giải thích. AUC thấp hơn = bản đồ chỉ đúng vùng quan trọng."""
    size = x.shape[-1]
    npx = size * size
    gen = torch.Generator().manual_seed(int(seed))
    fractions = torch.linspace(0.0, 1.0, steps, device=x.device)
    thresholds = fractions * npx

    def curve(rank):
        masks = (rank[None, :] < thresholds[:, None]).view(steps, 1, size, size)
        xb = torch.where(masks, torch.zeros_like(x), x.expand(steps, -1, -1, -1))   # 0 = màu trung bình ImageNet
        logits = model(xb, meta.expand(steps, -1), color.expand(steps, -1))
        return torch.softmax(logits.float(), 1)[:, target].cpu().numpy()

    p_cam = curve(_rank_from_scores(cam, gen))
    p_rand = np.stack([curve(torch.randperm(npx, generator=gen).to(x.device)) for _ in range(n_random)])
    fr = fractions.cpu().numpy()
    trapz = getattr(np, "trapezoid", None) or np.trapz
    auc_cam = float(trapz(p_cam, fr))
    aucs_rand = [float(trapz(p, fr)) for p in p_rand]
    auc_rand = float(np.mean(aucs_rand))
    return {
        "fractions": fr.tolist(),
        "p_cam": p_cam.tolist(),
        "p_random": p_rand.mean(0).tolist(),
        "auc_cam": auc_cam,
        "auc_random": auc_rand,
        "n_random_orders": int(n_random),
    }


def reliability_summary(rel, level_high, level_mid):
    """Chỉ số tương đối: bản đồ làm xác suất giảm nhanh hơn xóa ngẫu nhiên bao nhiêu phần."""
    score = (rel["auc_random"] - rel["auc_cam"]) / max(rel["auc_random"], 1e-6)
    score = float(np.clip(score, -1.0, 1.0))
    level = "cao" if score >= level_high else "trung_binh" if score >= level_mid else "thap"
    return {**rel, "score": score, "level": level}


def _jpeg_data_uri(rgb, quality=90):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_images(rgb_square, cam, out_size=448):
    """Trả về (ảnh gốc đã resize vuông, ảnh chồng Grad-CAM) dạng data URI, cùng kích thước để căn khớp."""
    base = cv2.resize(rgb_square, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    cam_big = cv2.resize(cam, (out_size, out_size), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat_bgr = cv2.applyColorMap((cam_big * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    alpha = (0.62 * np.power(cam_big, 0.8))[..., None]          # vùng ít quan trọng giữ nguyên ảnh gốc
    overlay = (base.astype(np.float32) * (1 - alpha) + heat * alpha).clip(0, 255).astype(np.uint8)
    return _jpeg_data_uri(base), _jpeg_data_uri(overlay)
