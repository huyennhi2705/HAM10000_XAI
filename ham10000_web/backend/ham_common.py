"""Hàm dùng chung giữa notebook huấn luyện và ứng dụng web."""
import cv2
import numpy as np

HIST_BINS = 8


def decode_image_bytes(data):
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không đọc được ảnh (định dạng không hợp lệ).")
    return bgr


def resize_bgr(bgr, size):
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def color_features_from_bgr(bgr_resized, bins=HIST_BINS):
    """90 đặc trưng màu: RGB/HSV/LAB x 3 kênh x (mean, std, 8 bin histogram).
    Giữ nguyên công thức của CELL 07."""
    bgr = bgr_resized.astype(np.float32) / 255.0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    rgb = np.clip(rgb, 0.0, 1.0)
    hsv[:, :, 0] /= 360.0
    lab[:, :, 0] /= 100.0
    lab[:, :, 1] = (lab[:, :, 1] + 128.0) / 255.0
    lab[:, :, 2] = (lab[:, :, 2] + 128.0) / 255.0
    hsv = np.clip(hsv, 0.0, 1.0)
    lab = np.clip(lab, 0.0, 1.0)

    features = {}
    for space_name, array in {"rgb": rgb, "hsv": hsv, "lab": lab}.items():
        for channel in range(3):
            values = array[:, :, channel].reshape(-1)
            features[f"{space_name}_mean_{channel}"] = float(np.mean(values))
            features[f"{space_name}_std_{channel}"] = float(np.std(values))
            hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8
            for bin_idx, value in enumerate(hist):
                features[f"{space_name}_hist_{channel}_{bin_idx}"] = float(value)
    return features


def quality_metrics(rgb_resized):
    """Độ mờ = phương sai Laplacian của ảnh xám; độ sáng = trung bình ảnh xám (0-255)."""
    gray = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return {"blur_var": blur_var, "brightness": brightness}


def check_quality(metrics, thresholds):
    reasons = []
    if metrics["blur_var"] < thresholds["blur_min"]:
        reasons.append("anh_qua_mo")
    if metrics["brightness"] < thresholds["brightness_min"]:
        reasons.append("anh_qua_toi")
    if metrics["brightness"] > thresholds["brightness_max"]:
        reasons.append("anh_qua_sang")
    return reasons


def skin_ita(rgb_resized, ring_frac=0.12):
    """Individual Typology Angle (độ) của vùng da quanh tổn thương.
    Lấy viền ngoài ảnh (ring_frac), bỏ điểm quá tối (viền đen dermoscopy,
    lông) và quá sáng, rồi ITA = arctan((L*-50)/b*) x 180/pi trên trung vị.
    Đây là CHỈ SỐ THAY THẾ cho sắc độ da, không phải thang Fitzpatrick."""
    h, w = rgb_resized.shape[:2]
    t = max(1, int(round(min(h, w) * ring_frac)))
    ring = np.zeros((h, w), dtype=bool)
    ring[:t, :] = True
    ring[-t:, :] = True
    ring[:, :t] = True
    ring[:, -t:] = True
    lab = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32) * 100.0 / 255.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    valid = ring & (L > 25) & (L < 95)
    if valid.sum() < 50:
        return float("nan")
    L_med = float(np.median(L[valid]))
    b_med = float(np.median(b[valid]))
    return float(np.degrees(np.arctan2(L_med - 50.0, b_med)))
