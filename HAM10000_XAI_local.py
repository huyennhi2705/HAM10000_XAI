# -*- coding: utf-8 -*-
# HAM10000 multimodal + XAI - bản chạy bằng lệnh trên Windows.
# Chạy:  python HAM10000_XAI_local.py
# Mỗi khối "# %%" tương ứng một cell của notebook; PyCharm vẫn cho chạy từng khối.
import sys, os
os.environ["PYTHONUTF8"] = "1"
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import matplotlib
matplotlib.use("Agg")            # chạy trong terminal: chỉ lưu hình ra file, không mở cửa sổ
from IPython.display import display   # cell 10 dùng display(); IPython đã có kèm ipykernel

# %% CELL-NB 1
# ============================================================
# CELL 01: KIỂM TRA THƯ VIỆN (bản local: KHÔNG pip install trong notebook)
# Cài thư viện trước bằng:  python -m pip install ...  (xem hướng dẫn)
# Có vá mã hóa UTF-8 để ghi/đọc tiếng Việt đúng trên Windows.
# ============================================================
import os, sys, builtins, pathlib
os.environ["PYTHONUTF8"] = "1"          # tiến trình con (uvicorn) cũng dùng UTF-8

_orig_open = builtins.open
def _open_utf8(file, mode="r", *a, **k):
    if "b" not in mode and "encoding" not in k and len(a) < 2:
        k["encoding"] = "utf-8"
    return _orig_open(file, mode, *a, **k)
builtins.open = _open_utf8

_orig_wt, _orig_rt = pathlib.Path.write_text, pathlib.Path.read_text
pathlib.Path.write_text = lambda self, data, encoding=None, errors=None, newline=None: _orig_wt(self, data, encoding=encoding or "utf-8", errors=errors, newline=newline)
pathlib.Path.read_text = lambda self, encoding=None, errors=None: _orig_rt(self, encoding=encoding or "utf-8", errors=errors)

print("Python version:", sys.version)
import importlib
need = ["torch","torchvision","timm","numpy","pandas","sklearn","matplotlib","seaborn","PIL","cv2",
        "skimage","scipy","tqdm","safetensors","onnx","onnxruntime","onnxscript","statsmodels",
        "fastapi","uvicorn","sqlalchemy","psycopg2","multipart","httpx","joblib","psutil"]
missing = []
for m in need:
    try: importlib.import_module(m)
    except Exception as e: missing.append((m, repr(e)[:80]))
assert not missing, f"Thiếu/lỗi thư viện: {missing}. Cài bằng 'python -m pip install ...'"

import torch, torchvision, timm, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, cv2, sklearn, PIL
print("\n========== LIBRARY VERSIONS ==========")
print("PyTorch       :", torch.__version__, "| CUDA:", torch.cuda.is_available())
print("Torchvision   :", torchvision.__version__)
print("timm          :", timm.__version__)
print("NumPy         :", np.__version__)
print("Pandas        :", pd.__version__)
print("Scikit-learn  :", sklearn.__version__)
print("Pillow        :", PIL.__version__)
print("\nCELL 01 hoàn thành.")

# %% CELL-NB 2
# ============================================================
# CELL 02: KHAI BÁO THƯ MỤC GỐC (bản local, không dùng Google Drive)
# Đổi HAM_ROOT nếu dữ liệu của bạn nằm ở chỗ khác.
# ============================================================

from pathlib import Path
import os

HAM_ROOT = Path(os.environ.get("HAM_ROOT", r"D:\HAM10000_work"))
HAM_ROOT.mkdir(parents=True, exist_ok=True)
MYDRIVE = HAM_ROOT                            # giữ tên biến cũ để các cell sau dùng được

assert (MYDRIVE / "XAI_HAM10000").is_dir(), (
    f"Không thấy thư mục dữ liệu: {MYDRIVE / 'XAI_HAM10000'}\n"
    "Hãy tạo thư mục này và chép vào: HAM10000_metadata.csv, HAM10000_images_part_1, HAM10000_images_part_2"
)

LOCAL_CACHE_ROOT = HAM_ROOT / "cache"
LOCAL_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

PROJECT_DIR = MYDRIVE / "HAM10000_XAI"
PROJECT_DIR.mkdir(parents=True, exist_ok=True)

print("HAM_ROOT   :", HAM_ROOT)
print("PROJECT_DIR:", PROJECT_DIR)
print("CELL 02 hoàn thành.")

# ------------------------------------------------------------
# HÀM TÌM DỮ LIỆU HAM10000 (dùng chung cho CELL 06, 07)
# Hỗ trợ: thư mục nằm trực tiếp trong "Drive của tôi", lối tắt (shortcut) tới
# thư mục được chia sẻ, hoặc chỉ định tay bằng DATA_ROOT_OVERRIDE.
# Lưu ý: thư mục chỉ nằm ở mục "Được chia sẻ với tôi" thì Colab KHÔNG thấy,
# phải thêm lối tắt vào Drive (xem thông báo lỗi bên dưới).
# ------------------------------------------------------------
DATA_ROOT_OVERRIDE = None   # ví dụ: r"D:\duong_dan\thu_muc_chua_du_lieu"

_IMAGE_DIR_NAMES = {"ham10000_images_part_1", "ham10000_images_part_2"}
_SKIP_DIRS = {".trash", ".cache", "__pycache__", ".ipynb_checkpoints", "node_modules", ".git",
              "runs", "ckpt", "checkpoints", "cache", "results", "preds", "onnx", "masks", "logs",
              "figures", "export", "exports", "splits", "train_full", "_backup_loi", "reproducibility"}

def _scan_for_ham10000(root, max_depth=4):
    root = Path(root)
    metas, imgs = [], []
    base = len(root.parts)
    for cur, dirs, files in os.walk(root, followlinks=True):
        depth = len(Path(cur).parts) - base
        for f in files:
            if f.lower() == "ham10000_metadata.csv":
                metas.append(Path(cur) / f)
        for d in dirs:
            if d.lower() in _IMAGE_DIR_NAMES:
                imgs.append(Path(cur) / d)
        # không đi sâu vào thư mục ảnh (hàng nghìn file) hay thư mục kết quả
        dirs[:] = [d for d in dirs if d.lower() not in _SKIP_DIRS
                   and d.lower() not in _IMAGE_DIR_NAMES] if depth < max_depth else []
    return metas, imgs

def locate_ham10000(mydrive, override=None, verbose=True):
    roots = []
    if override:
        roots.append(Path(override))
    else:
        for name in ["XAI_HAM10000", "HAM10000", "ham10000"]:
            roots.append(Path(mydrive) / name)
        roots.append(Path(mydrive))
        shared = Path(mydrive).parent / "Shareddrives"
        if shared.exists():
            roots.append(shared)
    for r in roots:
        if not r.exists():
            continue
        if verbose: print("Đang tìm trong:", r)
        metas, imgs = _scan_for_ham10000(r, max_depth=5 if r == Path(mydrive) else 3)
        if metas and imgs:
            metas.sort(key=lambda p: len(p.parts))
            meta = metas[0]
            chosen = []
            for name in ["ham10000_images_part_1", "ham10000_images_part_2"]:
                cand = [d for d in imgs if d.name.lower() == name]
                cand.sort(key=lambda d: (d.parent != meta.parent, len(d.parts)))
                if cand: chosen.append(cand[0])
            return meta, chosen
    raise FileNotFoundError(
        "Không tìm thấy HAM10000_metadata.csv cùng HAM10000_images_part_1/2 trong Drive của bạn.\n"
        "Nếu thư mục XAI_HAM10000 chỉ nằm ở mục 'Được chia sẻ với tôi' thì Colab không nhìn thấy nó. Cách xử lý:\n"
        "  1) Mở drive.google.com > 'Được chia sẻ với tôi' > chuột phải thư mục XAI_HAM10000\n"
        "  2) Chọn 'Sắp xếp' (Organize) > 'Thêm lối tắt' (Add shortcut) > 'Drive của tôi' > Thêm\n"
        "  3) Chạy lại cell này. (Hoặc gán DATA_ROOT_OVERRIDE ở cell CELL 02 cho đúng đường dẫn.)\n"
        "  Không nên 'Tạo bản sao' thư mục ảnh vì tốn ~5 GB dung lượng Drive."
    )

# %% CELL-NB 3
# ============================================================
# CELL 03: KIỂM TRA PHẦN CỨNG VÀ MÔI TRƯỜNG
# ============================================================

import torch
import platform
import psutil
import shutil
import subprocess
import json

assert "PROJECT_DIR" in globals(), "Thiếu PROJECT_DIR. Hãy chạy CELL 02 trước."

print("=" * 60)
print("SYSTEM INFORMATION")
print("=" * 60)

print("Operating System:", platform.platform())
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)

# Kiểm tra CUDA
cuda_available = torch.cuda.is_available()

print("\nCUDA Available:", cuda_available)

gpu_info = {
    "cuda_available": cuda_available,
    "gpu_name": None,
    "gpu_count": 0,
    "vram_gb": None,
    "cuda_version": torch.version.cuda
}

if cuda_available:
    gpu_info["gpu_count"] = torch.cuda.device_count()

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)

        print(f"\nGPU {i}: {props.name}")
        print("Total VRAM:",
              round(props.total_memory / (1024**3), 2), "GB")

        print("Compute Capability:",
              f"{props.major}.{props.minor}")

        if i == 0:
            gpu_info["gpu_name"] = props.name
            gpu_info["vram_gb"] = round(
                props.total_memory / (1024**3), 2
            )

    print("\nCUDA Version:", torch.version.cuda)

else:
    print("Không có GPU CUDA.")
    print("Notebook sẽ sử dụng CPU nếu tiếp tục.")
    print("Khuyến nghị chọn Runtime > Change runtime type > GPU.")

# RAM
ram = psutil.virtual_memory()

print("\n========== RAM ==========")
print("Total RAM:", round(ram.total / 1024**3, 2), "GB")
print("Available RAM:", round(ram.available / 1024**3, 2), "GB")

# Disk
disk = shutil.disk_usage(str(MYDRIVE))

print("\n========== DISK ==========")
print("Total:", round(disk.total / 1024**3, 2), "GB")
print("Free:", round(disk.free / 1024**3, 2), "GB")

# Thông tin GPU chi tiết
if cuda_available:
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            check=True
        )
        print("\n========== NVIDIA-SMI ==========")
        print(result.stdout)
    except Exception as e:
        print("Không lấy được nvidia-smi:", e)

# Lưu báo cáo

# Tạo thư mục reports trước khi lưu
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Lưu thông tin phần cứng
gpu_report_path = REPORT_DIR / "hardware_info.json"

with open(gpu_report_path, "w", encoding="utf-8") as f:
    json.dump(
        gpu_info,
        f,
        indent=4,
        ensure_ascii=False
    )

print("Đã lưu thông tin phần cứng:", gpu_report_path)
print("\nCELL 03 hoàn thành.")

# %% CELL-NB 4
# ============================================================
# CELL 04: PROJECT CONFIGURATION
# ============================================================

from pathlib import Path
import os
import json
import random
import numpy as np
import torch

# ------------------------------------------------------------
# 1. ĐƯỜNG DẪN DỮ LIỆU
# ------------------------------------------------------------

# Đường dẫn mặc định. CELL 06 sẽ TỰ TÌM lại dữ liệu (kể cả lối tắt tới thư mục
# được chia sẻ) và ghi đè DATA_ROOT, METADATA_PATH, IMAGE_DIRS cho đúng.

assert "MYDRIVE" in globals(), "Thiếu MYDRIVE. Hãy chạy CELL 02 trước."

DATA_ROOT = MYDRIVE / "XAI_HAM10000"

METADATA_PATH = DATA_ROOT / "HAM10000_metadata.csv"

IMAGE_DIRS = [
    DATA_ROOT / "HAM10000_images_part_1",
    DATA_ROOT / "HAM10000_images_part_2"
]

# ------------------------------------------------------------
# 2. THƯ MỤC KẾT QUẢ
# ------------------------------------------------------------

PROJECT_DIR = MYDRIVE / "HAM10000_XAI"

REPORT_DIR = PROJECT_DIR / "reports"
FIGURE_DIR = PROJECT_DIR / "figures"
SPLIT_DIR = PROJECT_DIR / "splits"
CONFIG_DIR = PROJECT_DIR / "configs"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"
FEATURE_DIR = PROJECT_DIR / "features"
GRADCAM_DIR = PROJECT_DIR / "gradcam"
RESULT_DIR = PROJECT_DIR / "results"
MODEL_DIR = PROJECT_DIR / "models"
EXPORT_DIR = PROJECT_DIR / "exports"

for folder in [
    PROJECT_DIR, REPORT_DIR, FIGURE_DIR, SPLIT_DIR, CONFIG_DIR,
    CHECKPOINT_DIR, LOG_DIR, FEATURE_DIR, GRADCAM_DIR,
    RESULT_DIR, MODEL_DIR, EXPORT_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 3. THÔNG SỐ DỮ LIỆU
# ------------------------------------------------------------

IMAGE_SIZE = 224
IMAGE_CHANNELS = 3

NUM_CLASSES = 7

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

CLASS_TO_IDX = {
    name: idx
    for idx, name in enumerate(CLASS_NAMES)
}

# ------------------------------------------------------------
# 4. THÔNG SỐ THỰC NGHIỆM
# ------------------------------------------------------------

SEED = 42

# True: dùng trọng số ImageNet (khuyến nghị). Chỉ đặt False khi kiểm thử không có Internet.
PRETRAINED = True

N_SPLITS = 5

# Nguồn duy nhất cho tên backbone và thí nghiệm
# (CELL 11, 12, 14 dùng lại đúng các biến này)
BACKBONE_CONFIG = {
    "ResNet50": "resnet50",
    "EfficientNetB0": "efficientnet_b0",
    "ConvNeXtTiny": "convnext_tiny",
    "MobileNetV3Large": "mobilenetv3_large_100",
}

EXPERIMENT_CONFIG = {
    "image_only": {
        "use_metadata": False,
        "use_color": False
    },
    "image_metadata": {
        "use_metadata": True,
        "use_color": False
    },
    "image_color": {
        "use_metadata": False,
        "use_color": True
    },
    "image_metadata_color": {
        "use_metadata": True,
        "use_color": True
    }
}

MODEL_NAMES = list(BACKBONE_CONFIG.keys())
EXPERIMENTS = list(EXPERIMENT_CONFIG.keys())

# ------------------------------------------------------------
# 5. IMAGE NORMALIZATION
# ------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ------------------------------------------------------------
# 6. RANDOM SEED
# ------------------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Hỗ trợ tái lập kết quả.
    # Một số phép toán CUDA có thể không deterministic.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

set_seed(SEED)

# ------------------------------------------------------------
# 7. DEVICE
# ------------------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ------------------------------------------------------------
# 8. KIỂM TRA ĐƯỜNG DẪN
# ------------------------------------------------------------

print("DATA_ROOT:", DATA_ROOT)
print("METADATA:", METADATA_PATH)

print("\nImage directories:")

for folder in IMAGE_DIRS:
    print(folder, "| Exists:", folder.exists())

print("\nDEVICE:", DEVICE)
print("IMAGE_SIZE:", IMAGE_SIZE)
print("NUM_CLASSES:", NUM_CLASSES)
print("CLASS_NAMES:", CLASS_NAMES)

# ------------------------------------------------------------
# 9. LƯU CẤU HÌNH
# ------------------------------------------------------------

config = {
    "data_root": str(DATA_ROOT),
    "metadata_path": str(METADATA_PATH),
    "image_dirs": [str(x) for x in IMAGE_DIRS],
    "image_size": IMAGE_SIZE,
    "num_classes": NUM_CLASSES,
    "class_names": CLASS_NAMES,
    "class_to_idx": CLASS_TO_IDX,
    "seed": SEED,
    "pretrained": PRETRAINED,
    "n_splits": N_SPLITS,
    "models": MODEL_NAMES,
    "backbone_config": BACKBONE_CONFIG,
    "experiments": EXPERIMENTS,
    "device": str(DEVICE),
    "imagenet_mean": IMAGENET_MEAN,
    "imagenet_std": IMAGENET_STD
}

config_path = CONFIG_DIR / "experiment_config.json"

with open(config_path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4, ensure_ascii=False)

print("\nĐã lưu cấu hình:", config_path)
print("CELL 04 hoàn thành.")

# %% CELL-NB 5
# ============================================================
# CELL 05: KIỂM TRA THƯ MỤC DỰ ÁN (đã được tạo ở CELL 04)
# ============================================================

for name in [
    "PROJECT_DIR", "REPORT_DIR", "FIGURE_DIR", "SPLIT_DIR", "CONFIG_DIR",
    "CHECKPOINT_DIR", "LOG_DIR", "FEATURE_DIR", "GRADCAM_DIR",
    "RESULT_DIR", "MODEL_DIR", "EXPORT_DIR"
]:
    assert name in globals(), f"Thiếu {name}. Hãy chạy CELL 04 trước."
    folder = globals()[name]
    folder.mkdir(parents=True, exist_ok=True)

print("MYDRIVE    :", MYDRIVE)
print("DATA_ROOT  :", DATA_ROOT)
print("PROJECT_DIR:", PROJECT_DIR)
print("Đã khởi tạo các thư mục thành công!")

# %% CELL-NB 6
# ============================================================
# CELL 06: TÌM DATASET HAM10000
# Tìm trong Drive của bạn (kể cả lối tắt tới thư mục được chia sẻ)
# ============================================================

assert "MYDRIVE" in globals(), "Thiếu MYDRIVE. Hãy chạy CELL 02 trước."

METADATA_PATH, IMAGE_DIRS = locate_ham10000(MYDRIVE, DATA_ROOT_OVERRIDE)
DATA_ROOT = METADATA_PATH.parent

print("\n" + "=" * 70)
print("ĐÃ TÌM THẤY DỮ LIỆU")
print("=" * 70)
print("METADATA_PATH:", METADATA_PATH)
print("DATA_ROOT    :", DATA_ROOT)
for d in IMAGE_DIRS:
    print("Thư mục ảnh  :", d)
assert len(IMAGE_DIRS) >= 1, "Thiếu thư mục HAM10000_images_part_1/2."
if len(IMAGE_DIRS) < 2:
    print("CẢNH BÁO: chỉ thấy", len(IMAGE_DIRS), "/ 2 thư mục ảnh.")
print("\nCó thể chạy tiếp CELL 07.")

# %% CELL-NB 7
# ============================================================
# CELL 07: STANDALONE HAM10000 COLOR FEATURE EXTRACTION
# Google Drive auto-discovery (dùng chung MYDRIVE với CELL 02)
# Auto-create df_valid
# RGB + HSV + LAB = 90 features
# Resume + cache + safe checkpoint
# ============================================================

import os
import cv2
import time
import shutil
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm


# ============================================================
# 1. GOOGLE DRIVE (dùng lại MYDRIVE của CELL 02)
# ============================================================

assert "MYDRIVE" in globals(), "Thiếu MYDRIVE. Hãy chạy CELL 02 trước."

if not MYDRIVE.exists():
    raise FileNotFoundError("Không truy cập được thư mục HAM_ROOT.")

print("Google Drive:", MYDRIVE)

# ============================================================
# 2. CONFIGURATION
# ============================================================

IMAGE_SIZE = 224
HIST_BINS = 8
SAVE_EVERY = 300

VALID_CLASSES = [
    "akiec", "bcc", "bkl", "df",
    "mel", "nv", "vasc"
]

PROJECT_DIR = MYDRIVE / "HAM10000_XAI"
FEATURE_DIR = PROJECT_DIR / "features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

COLOR_FEATURE_PATH = FEATURE_DIR / "color_features.csv"
ERROR_PATH = FEATURE_DIR / "color_extraction_errors.csv"
NPZ_PATH = FEATURE_DIR / "color_features.npz"

CACHE_DIR = LOCAL_CACHE_ROOT / "ham10000_image_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

print("Output directory:", FEATURE_DIR)


# ============================================================
# 3-5. TÌM DATASET (dùng kết quả của CELL 06; nếu chạy độc lập thì tự tìm,
#      hỗ trợ cả lối tắt tới thư mục được chia sẻ - xem hàm locate_ham10000)
# ============================================================

if "METADATA_PATH" in globals() and "IMAGE_DIRS" in globals() \
        and Path(METADATA_PATH).exists() and all(Path(d).exists() for d in IMAGE_DIRS) and len(IMAGE_DIRS) > 0:
    print("\nDùng đường dẫn đã tìm ở CELL 06.")
else:
    METADATA_PATH, IMAGE_DIRS = locate_ham10000(MYDRIVE, globals().get("DATA_ROOT_OVERRIDE"))

METADATA_PATH = Path(METADATA_PATH)
IMAGE_DIRS = [Path(d) for d in IMAGE_DIRS]
DATA_ROOT = METADATA_PATH.parent

print("\nMetadata found:", METADATA_PATH)
print("\nImage directories:")
for directory in IMAGE_DIRS:
    print(directory)


# ============================================================
# 6. LOAD METADATA AND BUILD IMAGE INDEX
# ============================================================

print("\nLoading metadata...")

metadata_df = pd.read_csv(METADATA_PATH)

required_columns = [
    "image_id",
    "lesion_id",
    "dx",
    "age",
    "sex",
    "localization"
]

missing_columns = [
    col for col in required_columns
    if col not in metadata_df.columns
]

if missing_columns:
    raise ValueError(
        f"Metadata thiếu các cột: {missing_columns}"
    )

metadata_df["image_id"] = (
    metadata_df["image_id"].astype(str)
)

metadata_df["dx"] = (
    metadata_df["dx"].astype(str).str.lower()
)

metadata_df = metadata_df[
    metadata_df["dx"].isin(VALID_CLASSES)
].copy()

print("Metadata rows:", len(metadata_df))


print("\nBuilding image index...")

image_index = {}

for image_dir in IMAGE_DIRS:

    for image_path in image_dir.glob("*.jpg"):

        image_index[image_path.stem] = image_path

    for image_path in image_dir.glob("*.JPG"):

        image_index[image_path.stem] = image_path

print("Indexed images:", len(image_index))


# ============================================================
# 7. CREATE df_valid AUTOMATICALLY
# ============================================================

metadata_df["image_path"] = (
    metadata_df["image_id"].map(image_index)
)

df_valid = metadata_df[
    metadata_df["image_path"].notna()
].copy()

df_valid["image_path"] = (
    df_valid["image_path"].astype(str)
)

df_valid = df_valid.drop_duplicates(
    subset=["image_id"],
    keep="first"
).reset_index(drop=True)

if df_valid.empty:
    raise ValueError(
        "Không tìm thấy ảnh phù hợp với metadata. "
        "Kiểm tra lại tên file và thư mục ảnh."
    )

print("\n========== DATASET VALIDATION ==========")
print("Metadata images:", len(metadata_df))
print("Images found:", len(df_valid))
print("Missing images:", len(metadata_df) - len(df_valid))

print("\nClass distribution:")
print(df_valid["dx"].value_counts().sort_index())

print("\ndf_valid created successfully!")


# ============================================================
# 8. COLOR FEATURE EXTRACTION
# ============================================================

def extract_color_features_fast(image_path, bins=8):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Cannot read image: {image_path}"
        )

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    bgr = image.astype(np.float32) / 255.0

    rgb = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2RGB
    )

    hsv = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2LAB
    )

    # RGB normalization
    rgb = np.clip(rgb, 0.0, 1.0)

    # HSV normalization
    hsv[:, :, 0] /= 360.0

    # LAB normalization
    lab[:, :, 0] /= 100.0
    lab[:, :, 1] = (
        lab[:, :, 1] + 128.0
    ) / 255.0

    lab[:, :, 2] = (
        lab[:, :, 2] + 128.0
    ) / 255.0

    hsv = np.clip(hsv, 0.0, 1.0)
    lab = np.clip(lab, 0.0, 1.0)

    features = {}

    spaces = {
        "rgb": rgb,
        "hsv": hsv,
        "lab": lab
    }

    for space_name, array in spaces.items():

        for channel in range(3):

            values = array[:, :, channel].reshape(-1)

            features[
                f"{space_name}_mean_{channel}"
            ] = float(np.mean(values))

            features[
                f"{space_name}_std_{channel}"
            ] = float(np.std(values))

            hist, _ = np.histogram(
                values,
                bins=bins,
                range=(0.0, 1.0)
            )

            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8

            for bin_idx, value in enumerate(hist):

                features[
                    f"{space_name}_hist_{channel}_{bin_idx}"
                ] = float(value)

    return features


# ============================================================
# 9. RESUME PREVIOUS EXTRACTION
# ============================================================

if COLOR_FEATURE_PATH.exists():

    existing_df = pd.read_csv(
        COLOR_FEATURE_PATH
    )

    if "image_id" not in existing_df.columns:
        raise ValueError(
            "color_features.csv không có image_id."
        )

    # Kiểm tra đủ 90 cột và đúng schema
    expected_feature_count = 90

    if len(existing_df.columns) != expected_feature_count + 1:

        backup = FEATURE_DIR / (
            "color_features_old_"
            + time.strftime("%Y%m%d_%H%M%S")
            + ".csv"
        )

        shutil.move(
            str(COLOR_FEATURE_PATH),
            str(backup)
        )

        existing_df = pd.DataFrame()
        print("Old feature schema detected. Starting fresh.")

    else:

        existing_df["image_id"] = (
            existing_df["image_id"].astype(str)
        )

        existing_df = existing_df.drop_duplicates(
            subset=["image_id"],
            keep="last"
        )

    records = existing_df.to_dict("records")

    completed_ids = set(
        existing_df["image_id"].astype(str)
    )

else:

    records = []
    completed_ids = set()

print("\nPreviously completed:", len(completed_ids))


# ============================================================
# 10. EXTRACT REMAINING IMAGES
# ============================================================

remaining_df = df_valid[
    ~df_valid["image_id"].astype(str).isin(completed_ids)
].copy()

failed_images = []

start_time = time.time()

print("Remaining images:", len(remaining_df))


def save_progress():

    if records:

        save_df = pd.DataFrame(records)

        save_df = save_df.drop_duplicates(
            subset=["image_id"],
            keep="last"
        )

        feature_columns = [
            col for col in save_df.columns
            if col != "image_id"
        ]

        save_df = save_df[
            ["image_id"] + feature_columns
        ]

        temp_path = FEATURE_DIR / "color_features_temp.csv"

        save_df.to_csv(
            temp_path,
            index=False
        )

        os.replace(
            temp_path,
            COLOR_FEATURE_PATH
        )

    error_df = pd.DataFrame(
        failed_images,
        columns=["image_id", "error"]
    )

    error_temp = FEATURE_DIR / "errors_temp.csv"

    error_df.to_csv(
        error_temp,
        index=False
    )

    os.replace(
        error_temp,
        ERROR_PATH
    )


for i, row in enumerate(
    tqdm(
        remaining_df.itertuples(index=False),
        total=len(remaining_df),
        desc="Extracting RGB/HSV/LAB"
    ),
    start=1
):

    image_id = str(row.image_id)

    try:

        source_path = Path(row.image_path)

        cache_path = CACHE_DIR / (
            image_id + source_path.suffix.lower()
        )

        if not cache_path.exists():
            shutil.copy2(
                source_path,
                cache_path
            )

        features = extract_color_features_fast(
            cache_path,
            bins=HIST_BINS
        )

        features["image_id"] = image_id

        records.append(features)
        completed_ids.add(image_id)

    except Exception as e:

        failed_images.append({
            "image_id": image_id,
            "error": str(e)
        })

    if i % SAVE_EVERY == 0:

        save_progress()

        elapsed = time.time() - start_time

        print(
            f"\nSaved: {len(completed_ids)} | "
            f"Elapsed: {elapsed / 60:.2f} minutes"
        )


# ============================================================
# 11. FINAL SAVE CSV + NPZ
# ============================================================

save_progress()

if not COLOR_FEATURE_PATH.exists():
    raise RuntimeError(
        "Không có đặc trưng nào được lưu. "
        "Kiểm tra ERROR_PATH."
    )

color_df = pd.read_csv(
    COLOR_FEATURE_PATH
)

color_df["image_id"] = (
    color_df["image_id"].astype(str)
)

color_df = color_df.drop_duplicates(
    subset=["image_id"],
    keep="last"
)

color_columns = [
    col for col in color_df.columns
    if col != "image_id"
]

if len(color_columns) != 90:
    raise ValueError(
        f"Số đặc trưng không đúng: {len(color_columns)}, "
        "mong đợi 90."
    )

color_df.to_csv(
    COLOR_FEATURE_PATH,
    index=False
)

np.savez_compressed(
    NPZ_PATH,
    image_ids=color_df["image_id"].to_numpy(dtype=str),
    features=color_df[color_columns].to_numpy(
        dtype=np.float32
    ),
    feature_names=np.array(color_columns)
)


# ============================================================
# 12. FINAL REPORT
# ============================================================

elapsed = time.time() - start_time

print("\n========== CELL 07 COMPLETED ==========")
print("Dataset root:", DATA_ROOT)
print("Total valid images:", len(df_valid))
print("Extracted images:", len(color_df))
print("Failed images:", len(failed_images))
print("Color features per image:", len(color_columns))
print("Feature matrix:", color_df[color_columns].shape)
print(f"Execution time: {elapsed / 60:.2f} minutes")

print("\nSaved files:")
print("CSV:", COLOR_FEATURE_PATH)
print("NPZ:", NPZ_PATH)
print("Errors:", ERROR_PATH)

print("\nCELL 07 HOÀN TẤT!")

# %% CELL-NB 8
# ============================================================
# FIX: CORRECT LAB NORMALIZATION
# ============================================================

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

assert "df_valid" in globals()
assert "color_df" in globals()

# CELL 07 đã chuẩn hóa LAB đúng (L/100, (a+128)/255, (b+128)/255).
# Chỉ đặt True nếu color_features.csv trên Drive được tạo bởi
# phiên bản CELL 07 cũ (chuẩn hóa LAB sai) và cần tính lại.
RECOMPUTE_LAB = False

if not RECOMPUTE_LAB:
    print("Bỏ qua: LAB đã đúng. Đặt RECOMPUTE_LAB = True nếu cần tính lại.")
else:
    def extract_lab_features(image_path, bins=8):
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read: {image_path}")

        image = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        bgr = image.astype(np.float32) / 255.0
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

        # Chuẩn hóa CIELAB về khoảng 0–1
        lab[:, :, 0] = lab[:, :, 0] / 100.0
        lab[:, :, 1] = (lab[:, :, 1] + 128.0) / 255.0
        lab[:, :, 2] = (lab[:, :, 2] + 128.0) / 255.0

        features = {}

        for channel in range(3):
            values = lab[:, :, channel]

            features[f"lab_mean_{channel}"] = float(values.mean())
            features[f"lab_std_{channel}"] = float(values.std())

            hist, _ = np.histogram(
                values,
                bins=bins,
                range=(0, 1)
            )

            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-8

            for i, value in enumerate(hist):
                features[f"lab_hist_{channel}_{i}"] = float(value)

        return features


    lab_records = []

    for row in tqdm(
        df_valid.itertuples(index=False),
        total=len(df_valid),
        desc="Correcting LAB features"
    ):
        try:
            features = extract_lab_features(row.image_path)
            features["image_id"] = str(row.image_id)
            lab_records.append(features)

        except Exception as e:
            print(f"LAB error: {row.image_id}: {e}")

    lab_df = pd.DataFrame(lab_records)

    # Loại bỏ các cột LAB cũ rồi thay bằng LAB mới
    old_lab_columns = [
        c for c in color_df.columns if c.startswith("lab_")
    ]

    color_df = color_df.drop(
        columns=old_lab_columns,
        errors="ignore"
    )

    color_df["image_id"] = color_df["image_id"].astype(str)
    lab_df["image_id"] = lab_df["image_id"].astype(str)

    color_df = color_df.merge(
        lab_df,
        on="image_id",
        how="inner",
        validate="one_to_one"
    )

    color_columns = [
        c for c in color_df.columns if c != "image_id"
    ]

    color_df.to_csv(COLOR_FEATURE_PATH, index=False)

    np.savez_compressed(
        FEATURE_DIR / "color_features.npz",
        image_ids=color_df["image_id"].to_numpy(),
        features=color_df[color_columns].to_numpy(dtype=np.float32),
        feature_names=np.array(color_columns)
    )

    print("LAB features corrected.")
    print("Images:", len(color_df))
    print("Total color features:", len(color_columns))

# %% CELL-NB 9
# ============================================================
# CELL 08: MULTIMODAL FEATURE TABLE
# ============================================================

import pandas as pd
import numpy as np
import json

assert "df_valid" in globals(), "Thiếu df_valid. Chạy lại CELL 07."
assert "color_df" in globals(), "Thiếu color_df. Chạy lại CELL 07."

required_columns = [
    "image_id", "lesion_id", "dx",
    "age", "sex", "image_path"
]

missing_columns = [
    c for c in required_columns
    if c not in df_valid.columns
]

if missing_columns:
    raise KeyError(f"Thiếu cột: {missing_columns}")

# ------------------------------------------------------------
# 1. METADATA
# ------------------------------------------------------------

base_df = df_valid[required_columns].copy()

base_df["image_id"] = base_df["image_id"].astype(str)
base_df["lesion_id"] = base_df["lesion_id"].astype(str)
base_df["dx"] = base_df["dx"].astype(str).str.lower()

base_df["age"] = pd.to_numeric(
    base_df["age"], errors="coerce"
)

base_df.loc[
    ~base_df["age"].between(0, 120),
    "age"
] = np.nan

# Giới tính
base_df["sex"] = (
    base_df["sex"]
    .fillna("unknown")
    .astype(str)
    .str.strip()
    .str.lower()
)

base_df["sex"] = base_df["sex"].replace({
    "m": "male",
    "f": "female",
    "nan": "unknown",
    "none": "unknown",
    "": "unknown"
})

base_df.loc[
    ~base_df["sex"].isin(["male", "female"]),
    "sex"
] = "unknown"

base_df["age_missing"] = (
    base_df["age"].isna().astype(np.float32)
)

base_df["sex_male"] = (
    base_df["sex"] == "male"
).astype(np.float32)

base_df["sex_female"] = (
    base_df["sex"] == "female"
).astype(np.float32)

base_df["sex_unknown"] = (
    base_df["sex"] == "unknown"
).astype(np.float32)

# ------------------------------------------------------------
# 2. COLOR FEATURES
# ------------------------------------------------------------

color_df = color_df.copy()
color_df["image_id"] = color_df["image_id"].astype(str)

if color_df["image_id"].duplicated().any():
    raise ValueError("color_df có image_id trùng.")

color_columns = [
    c for c in color_df.columns
    if c != "image_id"
]

if len(color_columns) != 90:
    raise ValueError(
        f"Mong đợi 90 đặc trưng màu, hiện có {len(color_columns)}."
    )

# ------------------------------------------------------------
# 3. MERGE
# ------------------------------------------------------------

feature_df = base_df.merge(
    color_df,
    on="image_id",
    how="inner",
    validate="one_to_one"
)

if len(feature_df) != len(base_df):
    raise ValueError(
        f"Thiếu {len(base_df) - len(feature_df)} ảnh sau khi merge. "
        "Kiểm tra file color_extraction_errors.csv."
    )

if feature_df["image_path"].isna().any():
    raise ValueError("Có image_path bị thiếu.")

if feature_df["lesion_id"].isna().any():
    raise ValueError("Có lesion_id bị thiếu.")

# Kiểm tra nhãn
invalid_labels = set(feature_df["dx"]) - set(CLASS_NAMES)

if invalid_labels:
    raise ValueError(f"Nhãn không hợp lệ: {invalid_labels}")

# ------------------------------------------------------------
# 4. SAVE
# ------------------------------------------------------------

METADATA_COLUMNS = [
    "age",
    "age_missing",
    "sex_male",
    "sex_female",
    "sex_unknown"
]

COLOR_COLUMNS = color_columns

feature_df = feature_df.reset_index(drop=True)

FEATURE_TABLE_PATH = FEATURE_DIR / "multimodal_features.csv"

feature_df.to_csv(
    FEATURE_TABLE_PATH,
    index=False
)

feature_schema = {
    "metadata_features": METADATA_COLUMNS,
    "color_features": COLOR_COLUMNS,
    "label_column": "dx",
    "group_column": "lesion_id",
    "image_column": "image_path",
    "id_column": "image_id"
}

with open(
    FEATURE_DIR / "feature_schema.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(feature_schema, f, indent=4, ensure_ascii=False)

print("========== CELL 08 ==========")
print("Total images:", len(feature_df))
print("Metadata features:", len(METADATA_COLUMNS))
print("Color features:", len(COLOR_COLUMNS))
print("Total numerical features:",
      len(METADATA_COLUMNS) + len(COLOR_COLUMNS))
print("\nAge missing:", feature_df["age"].isna().sum())
print("\nSex distribution:")
print(feature_df["sex"].value_counts())
print("\nClass distribution:")
print(feature_df["dx"].value_counts())
print("\nSaved:", FEATURE_TABLE_PATH)

# %% CELL-NB 10

# ============================================================
# CELL 09: STRATIFIED GROUP 5-FOLD
# ============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

assert "feature_df" in globals()

split_df = feature_df.reset_index(drop=True).copy()

y = split_df["dx"].values
groups = split_df["lesion_id"].values
X_dummy = np.zeros(len(split_df))

# Kiểm tra số nhóm theo lớp
groups_per_class = (
    split_df.groupby("dx")["lesion_id"]
    .nunique()
    .reindex(CLASS_NAMES, fill_value=0)
)

print("Lesion groups per class:")
print(groups_per_class)

if groups_per_class.min() < N_SPLITS:
    raise ValueError(
        "Không đủ số nhóm lesion cho 5 folds. "
        "Hãy kiểm tra phân bố dữ liệu."
    )

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

fold_records = []
fold_summaries = []

for fold, (train_idx, val_idx) in enumerate(
    splitter.split(X_dummy, y, groups),
    start=1
):

    train_part = split_df.iloc[train_idx].copy()
    val_part = split_df.iloc[val_idx].copy()

    train_groups = set(train_part["lesion_id"])
    val_groups = set(val_part["lesion_id"])

    overlap = train_groups.intersection(val_groups)

    assert len(overlap) == 0, (
        f"Data leakage tại fold {fold}"
    )

    train_part["fold"] = fold
    train_part["split"] = "train"

    val_part["fold"] = fold
    val_part["split"] = "validation"

    fold_records.extend([train_part, val_part])

    fold_summaries.append({
        "fold": fold,
        "train_images": len(train_part),
        "validation_images": len(val_part),
        "train_lesions": len(train_groups),
        "validation_lesions": len(val_groups),
        "overlap_lesions": len(overlap)
    })

    print(f"\nFOLD {fold}")
    print("Train:", len(train_part))
    print("Validation:", len(val_part))
    print("Overlap lesions:", len(overlap))

    print("\nTrain classes:")
    print(
        train_part["dx"].value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )

    print("\nValidation classes:")
    print(
        val_part["dx"].value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )

# ------------------------------------------------------------
# SAVE SPLITS
# ------------------------------------------------------------

all_splits_df = pd.concat(
    fold_records,
    ignore_index=True
)

fold_summary_df = pd.DataFrame(fold_summaries)

all_splits_df.to_csv(
    SPLIT_DIR / "stratified_group_5fold.csv",
    index=False
)

fold_summary_df.to_csv(
    SPLIT_DIR / "fold_summary.csv",
    index=False
)

print("\n========== CELL 09 SUMMARY ==========")
display(fold_summary_df)

print("Saved 5-fold split successfully.")

# %% CELL-NB 11

# ============================================================
# CELL 10: PYTORCH DATASET AND DATALOADER
# ============================================================

import torch
import numpy as np
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

assert "all_splits_df" in globals()
assert "feature_df" in globals()

# ------------------------------------------------------------
# 1. TRANSFORMS
# ------------------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])

# ------------------------------------------------------------
# 2. FEATURE COLUMNS
# ------------------------------------------------------------

COLOR_COLUMNS = [
    c for c in feature_df.columns
    if c.startswith(("rgb_", "hsv_", "lab_"))
]

METADATA_COLUMNS = [
    "age",
    "age_missing",
    "sex_male",
    "sex_female",
    "sex_unknown"
]

# ------------------------------------------------------------
# 3. DATASET
# ------------------------------------------------------------

class HAM10000MultimodalDataset(Dataset):

    def __init__(
        self,
        dataframe,
        image_transform=None,
        metadata_columns=None,
        color_columns=None
    ):

        self.data = dataframe.reset_index(drop=True)
        self.image_transform = image_transform
        self.metadata_columns = metadata_columns
        self.color_columns = color_columns

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(str(row["image_path"])) as img:
            image = img.convert("RGB")

        if self.image_transform:
            image = self.image_transform(image)

        metadata = row[self.metadata_columns].to_numpy(
            dtype=np.float32
        )

        color = row[self.color_columns].to_numpy(
            dtype=np.float32
        )

        label = CLASS_TO_IDX[str(row["dx"])]

        return {
            "image": image,
            "metadata": torch.tensor(
                metadata, dtype=torch.float32
            ),
            "color": torch.tensor(
                color, dtype=torch.float32
            ),
            "label": torch.tensor(
                label, dtype=torch.long
            ),
            "image_id": str(row["image_id"]),
            "lesion_id": str(row["lesion_id"])
        }


# ------------------------------------------------------------
# 4. SELECT FOLD
# ------------------------------------------------------------

SELECTED_FOLD = 1

fold_data = all_splits_df[
    all_splits_df["fold"] == SELECTED_FOLD
].copy()

train_fold_df = fold_data[
    fold_data["split"] == "train"
].copy()

val_fold_df = fold_data[
    fold_data["split"] == "validation"
].copy()

train_dataset = HAM10000MultimodalDataset(
    train_fold_df,
    train_transform,
    METADATA_COLUMNS,
    COLOR_COLUMNS
)

val_dataset = HAM10000MultimodalDataset(
    val_fold_df,
    val_transform,
    METADATA_COLUMNS,
    COLOR_COLUMNS
)

# ------------------------------------------------------------
# 5. DATALOADER
# ------------------------------------------------------------

BATCH_SIZE = 32 if torch.cuda.is_available() else 16
NUM_WORKERS = 0   # Windows + notebook: dùng 0 để tránh lỗi multiprocessing

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=NUM_WORKERS > 0
)

# ------------------------------------------------------------
# 6. TEST BATCH
# ------------------------------------------------------------

batch = next(iter(train_loader))

print("========== CELL 10 SUMMARY ==========")
print("Fold:", SELECTED_FOLD)
print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

print("\nImage:", batch["image"].shape)
print("Metadata:", batch["metadata"].shape)
print("Color:", batch["color"].shape)
print("Labels:", batch["label"].shape)

print("\nNaN in metadata:", torch.isnan(batch["metadata"]).sum().item())
print("NaN in color:", torch.isnan(batch["color"]).sum().item())

print("\nCELL 10 completed.")

# %% CELL-NB 12
# ============================================================
# CELL 11: KIỂM TRA BACKBONE
# ============================================================

import torch
import timm
import gc

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Thiết bị:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
else:
    print("CẢNH BÁO: Không có GPU. Nên bật GPU trong Runtime > Change runtime type.")

assert "BACKBONE_CONFIG" in globals(), "Thiếu BACKBONE_CONFIG. Hãy chạy CELL 04."

# Kiểm tra khả năng tải và khởi tạo từng backbone
BACKBONE_FEATURES = {}

for name, timm_name in BACKBONE_CONFIG.items():
    print(f"\nĐang kiểm tra {name}...")
    model_test = timm.create_model(
        timm_name,
        pretrained=PRETRAINED,
        num_classes=0,
        global_pool="avg"
    )
    BACKBONE_FEATURES[name] = model_test.num_features
    print("Số chiều đặc trưng:", model_test.num_features)

    del model_test
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\nHoàn tất kiểm tra backbone:")
print(BACKBONE_FEATURES)

# %% CELL-NB 13
# ============================================================
# CELL 12: MÔ HÌNH MULTIMODAL
# ============================================================

import gc
import torch
import torch.nn as nn
import timm

assert "BACKBONE_CONFIG" in globals(), "Thiếu BACKBONE_CONFIG. Hãy chạy CELL 04."
assert "EXPERIMENT_CONFIG" in globals(), "Thiếu EXPERIMENT_CONFIG. Hãy chạy CELL 04."

NUM_CLASSES = len(CLASS_NAMES)
NUM_METADATA_FEATURES = 5
NUM_COLOR_FEATURES = len(COLOR_COLUMNS)

class HAM10000MultimodalModel(nn.Module):
    def __init__(
        self,
        backbone_name,
        use_metadata=False,
        use_color=False,
        dropout=0.35,
        pretrained=None
    ):
        super().__init__()

        self.use_metadata = use_metadata
        self.use_color = use_color

        timm_name = BACKBONE_CONFIG[backbone_name]

        self.backbone = timm.create_model(
            timm_name,
            pretrained=(PRETRAINED if pretrained is None else pretrained),
            num_classes=0,
            global_pool="avg"
        )

        # Đo số chiều THỰC của vector đặc trưng sau pooling bằng một lượt forward thử.
        # (backbone.num_features không đúng với MobileNetV3: 960 thay vì 1280)
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            image_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[1]
            self.backbone.train(was_training)
        fusion_dim = image_dim

        if self.use_metadata:
            self.metadata_branch = nn.Sequential(
                nn.Linear(NUM_METADATA_FEATURES, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.ReLU()
            )
            fusion_dim += 32

        if self.use_color:
            self.color_branch = nn.Sequential(
                nn.Linear(NUM_COLOR_FEATURES, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(128, 64),
                nn.ReLU()
            )
            fusion_dim += 64

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES)
        )

    # Tách forward làm 2 bước để Grad-CAM lấy được feature map của
    # tầng tích chập cuối (forward_features) mà không đổi state_dict.
    def encode_image(self, image):
        return self.backbone.forward_features(image)

    def forward(self, image, metadata=None, color=None):
        return self.classify_features(
            self.encode_image(image), metadata, color
        )

    def classify_features(self, feature_map, metadata=None, color=None):
        image_features = self.backbone.forward_head(
            feature_map, pre_logits=True
        )
        features = [image_features]

        if self.use_metadata:
            if metadata is None:
                raise ValueError("Thiếu metadata đầu vào.")
            features.append(self.metadata_branch(metadata))

        if self.use_color:
            if color is None:
                raise ValueError("Thiếu color features đầu vào.")
            features.append(self.color_branch(color))

        fused = torch.cat(features, dim=1)
        return self.classifier(fused)


# Kiểm tra cả 4 backbone x cả 4 cấu hình đầu vào (forward + Grad-CAM split)
for bb in BACKBONE_CONFIG:
    for exp_name, exp_cfg in EXPERIMENT_CONFIG.items():
        test_model = HAM10000MultimodalModel(
            backbone_name=bb,
            use_metadata=exp_cfg["use_metadata"],
            use_color=exp_cfg["use_color"]
        ).to(DEVICE)
        test_model.eval()

        test_image = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE).to(DEVICE)
        test_metadata = torch.randn(2, NUM_METADATA_FEATURES).to(DEVICE)
        test_color = torch.randn(2, NUM_COLOR_FEATURES).to(DEVICE)

        with torch.no_grad():
            test_output = test_model(test_image, test_metadata, test_color)
            fmap = test_model.encode_image(test_image)
            test_output2 = test_model.classify_features(fmap, test_metadata, test_color)

        assert test_output.shape == (2, NUM_CLASSES), (bb, exp_name)
        assert torch.allclose(test_output, test_output2, atol=1e-5), (bb, exp_name)

        del test_model, test_image, test_metadata, test_color
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"  {bb}: OK (feature map {tuple(fmap.shape[1:])}, 4 cấu hình đầu vào)")

print("CELL 12 hoàn tất.")

# %% CELL-NB 14
# ============================================================
# CELL 13: CHUẨN HÓA DỮ LIỆU THEO FOLD VÀ TẠO DATALOADER
# ============================================================

import numpy as np
import pandas as pd
import torch

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

# =========================================================
# 1. KHAI BÁO CÁC NHÓM ĐẶC TRƯNG
# =========================================================

METADATA_COLUMNS = [
    "age",
    "age_missing",
    "sex_male",
    "sex_female",
    "sex_unknown"
]

COLOR_COLUMNS = [
    c for c in feature_df.columns
    if c.startswith(("rgb_", "hsv_", "lab_"))
]

assert len(METADATA_COLUMNS) == 5, "Sai số lượng metadata features."
assert len(COLOR_COLUMNS) > 0, "Không tìm thấy color features."

print("Metadata features:", len(METADATA_COLUMNS))
print("Color features:", len(COLOR_COLUMNS))


# =========================================================
# 2. ĐỌC FILE CHIA FOLD
# =========================================================

split_df = pd.read_csv(
    SPLIT_DIR / "stratified_group_5fold.csv"
)

required_split_cols = {"image_id", "fold", "split"}

assert required_split_cols.issubset(split_df.columns), (
    f"File chia fold thiếu cột: "
    f"{required_split_cols - set(split_df.columns)}"
)

split_df["split"] = split_df["split"].astype(str).str.lower().str.strip()


# =========================================================
# 3. HÀM CHUẨN BỊ DỮ LIỆU CHO TỪNG FOLD
# =========================================================

def prepare_fold_data(fold_number=1):

    fold_info = split_df[
        split_df["fold"] == fold_number
    ].copy()

    train_ids = fold_info.loc[
        fold_info["split"] == "train",
        "image_id"
    ]

    val_ids = fold_info.loc[
        fold_info["split"].isin(
            ["val", "valid", "validation"]
        ),
        "image_id"
    ]

    train_data = feature_df[
        feature_df["image_id"].isin(train_ids)
    ].copy()

    val_data = feature_df[
        feature_df["image_id"].isin(val_ids)
    ].copy()

    assert len(train_data) > 0, "Không có dữ liệu train."
    assert len(val_data) > 0, "Không có dữ liệu validation."

    # -----------------------------------------------------
    # 3.1. Tiền xử lý AGE
    # -----------------------------------------------------

    age_imputer = SimpleImputer(strategy="median")
    age_scaler = StandardScaler()

    train_age = age_imputer.fit_transform(
        train_data[["age"]]
    )

    val_age = age_imputer.transform(
        val_data[["age"]]
    )

    train_data["age"] = age_scaler.fit_transform(
        train_age
    ).ravel()

    val_data["age"] = age_scaler.transform(
        val_age
    ).ravel()

    # -----------------------------------------------------
    # 3.2. Tiền xử lý COLOR FEATURES
    # -----------------------------------------------------

    color_imputer = SimpleImputer(strategy="median")
    color_scaler = StandardScaler()

    train_color = color_imputer.fit_transform(
        train_data[COLOR_COLUMNS].astype(float)
    )

    val_color = color_imputer.transform(
        val_data[COLOR_COLUMNS].astype(float)
    )

    train_data.loc[:, COLOR_COLUMNS] = (
        color_scaler.fit_transform(train_color)
    )

    val_data.loc[:, COLOR_COLUMNS] = (
        color_scaler.transform(val_color)
    )

    # -----------------------------------------------------
    # 3.3. Xử lý NaN và Inf còn lại
    # -----------------------------------------------------

    for data in [train_data, val_data]:

        data.loc[:, METADATA_COLUMNS] = (
            data[METADATA_COLUMNS]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

        data.loc[:, COLOR_COLUMNS] = (
            data[COLOR_COLUMNS]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

    # -----------------------------------------------------
    # 3.4. Kiểm tra dữ liệu
    # -----------------------------------------------------

    assert train_data["image_path"].notna().all()
    assert val_data["image_path"].notna().all()

    assert np.isfinite(
        train_data[METADATA_COLUMNS].to_numpy(dtype=float)
    ).all()

    assert np.isfinite(
        val_data[METADATA_COLUMNS].to_numpy(dtype=float)
    ).all()

    assert np.isfinite(
        train_data[COLOR_COLUMNS].to_numpy(dtype=float)
    ).all()

    assert np.isfinite(
        val_data[COLOR_COLUMNS].to_numpy(dtype=float)
    ).all()

    return train_data, val_data


# =========================================================
# 4. CHUẨN BỊ FOLD 1
# =========================================================

train_fold_df, val_fold_df = prepare_fold_data(
    fold_number=1
)


# =========================================================
# 5. KHỞI TẠO DATASET
# =========================================================

train_dataset = HAM10000MultimodalDataset(
    dataframe=train_fold_df,
    image_transform=train_transform,
    metadata_columns=METADATA_COLUMNS,
    color_columns=COLOR_COLUMNS
)

val_dataset = HAM10000MultimodalDataset(
    dataframe=val_fold_df,
    image_transform=val_transform,
    metadata_columns=METADATA_COLUMNS,
    color_columns=COLOR_COLUMNS
)


# =========================================================
# 6. TẠO DATALOADER
# =========================================================

NUM_WORKERS = 0   # Windows + notebook: dùng 0 để tránh lỗi multiprocessing
BATCH_SIZE = 32 if DEVICE.type == "cuda" else 8

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# =========================================================
# 7. KIỂM TRA BATCH ĐẦU TIÊN
# =========================================================

print("\n========== FOLD 1 ==========")

print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

print("Metadata features:", len(METADATA_COLUMNS))
print("Color features:", len(COLOR_COLUMNS))

batch = next(iter(train_loader))

print("\n========== BATCH SHAPES ==========")

print("Image:", batch["image"].shape)
print("Metadata:", batch["metadata"].shape)
print("Color:", batch["color"].shape)
print("Label:", batch["label"].shape)

assert torch.isfinite(batch["image"]).all()
assert torch.isfinite(batch["metadata"]).all()
assert torch.isfinite(batch["color"]).all()

assert batch["image"].shape[1:] == (
    3, IMAGE_SIZE, IMAGE_SIZE
)

assert batch["metadata"].shape[1] == 5
assert batch["color"].shape[1] == len(COLOR_COLUMNS)

print("\nCELL 13 HOÀN TẤT!")

# %% CELL-NB 16
# ============================================================
# CELL 14: CẤU HÌNH CHẠY (RUN MODE) VÀ THAM SỐ THỰC NGHIỆM
# ------------------------------------------------------------
#  smoke : chạy thử toàn bộ pipeline trên tập con nhỏ, 2 epoch (vài phút)
#          -> LUÔN chạy smoke trước để chắc chắn mọi cell không lỗi.
#  main  : thực nghiệm chính (4 backbone x ảnh+metadata+màu x 5 fold,
#          sau đó ablation 4 cấu hình đầu vào cho mô hình được chọn).
#  full  : như main nhưng chạy đủ 4 backbone x 4 cấu hình đầu vào x 5 fold.
# Mỗi chế độ ghi vào thư mục con riêng (results/<TAG>, figures/<TAG>...),
# nên không ghi đè lên nhau. Các run đã hoàn tất sẽ được bỏ qua khi chạy lại
# (resume sau khi Colab ngắt kết nối).
# ============================================================

import json
import numpy as np

RUN_MODE = "smoke"          # <-- đổi thành "main" hoặc "full" khi chạy thật

TRAIN_CFG = dict(
    epochs=15,
    patience=4,             # early stopping theo BACC
    lr=1e-4,
    weight_decay=1e-4,
    batch_size=32,
    eval_batch_size=64,
    ckpt_every=2,           # lưu checkpoint định kỳ (last.pth) mỗi 2 epoch
    rotation_deg=15.0,
    dropout=0.35,
)

ALL_FOLDS = list(range(1, N_SPLITS + 1))

RUN_MODES = {
    "smoke": dict(
        tag="smoke", subset_per_class=120, epochs=2, patience=2,
        n_boot=300, n_xai_per_class=4, n_random_check=21,
        experiments_stage1=["image_metadata_color"],
    ),
    "main": dict(
        tag="main", subset_per_class=None, epochs=TRAIN_CFG["epochs"],
        patience=TRAIN_CFG["patience"],
        n_boot=2000, n_xai_per_class=29, n_random_check=70,      # 29 x 7 = 203 ảnh
        experiments_stage1=["image_metadata_color"],
    ),
    "full": dict(
        tag="full", subset_per_class=None, epochs=TRAIN_CFG["epochs"],
        patience=TRAIN_CFG["patience"],
        n_boot=2000, n_xai_per_class=29, n_random_check=70,
        experiments_stage1=list(EXPERIMENTS),
    ),
}
assert RUN_MODE in RUN_MODES, f"RUN_MODE phải thuộc {list(RUN_MODES)}"

MODE = RUN_MODES[RUN_MODE]
TAG = MODE["tag"]
TRAIN_CFG["epochs"] = MODE["epochs"]
TRAIN_CFG["patience"] = MODE["patience"]

# Quy tắc chọn mô hình (theo thuyết minh)
SELECTION_EXPERIMENT = "image_metadata_color"   # cấu hình đầu vào dùng để so sánh các backbone
PRIMARY_METRIC = "bacc"                          # Balanced Accuracy
ALPHA = 0.05                                     # mức ý nghĩa (hiệu chỉnh Holm)
SPEED_KEY = "latency_cpu_ms"                     # tiêu chí "nhanh": độ trễ CPU, batch=1
N_BOOT = MODE["n_boot"]
BOOT_SEED = 2024
MIN_SUBGROUP_N = 100                              # nhóm nhỏ hơn mức này bị gắn cờ "ít dữ liệu"

# Thư mục kết quả theo chế độ chạy
R_DIR = RESULT_DIR / TAG
F_DIR = FIGURE_DIR / TAG
X_DIR = GRADCAM_DIR / TAG
E_DIR = EXPORT_DIR / TAG
CK_DIR = CHECKPOINT_DIR / TAG
REPRO_DIR = PROJECT_DIR / "reproducibility"
WEBAPP_DIR = PROJECT_DIR / f"webapp_{TAG}"
for d in [R_DIR, F_DIR, X_DIR, E_DIR, CK_DIR, REPRO_DIR, R_DIR / "runs"]:
    d.mkdir(parents=True, exist_ok=True)

n_main = len(BACKBONE_CONFIG) * len(MODE["experiments_stage1"]) * len(ALL_FOLDS)
n_abl = (len(EXPERIMENTS) - 1) * len(ALL_FOLDS) if RUN_MODE != "full" else 0
print("=" * 60)
print("RUN_MODE        :", RUN_MODE, f"(tag={TAG})")
print("Epoch tối đa    :", TRAIN_CFG["epochs"], "| patience:", TRAIN_CFG["patience"])
print("Lưới giai đoạn 1:", len(BACKBONE_CONFIG), "backbone x",
      len(MODE["experiments_stage1"]), "cấu hình x", len(ALL_FOLDS), "fold =", n_main, "lượt huấn luyện")
print("Ablation (GĐ 2) :", n_abl, "lượt huấn luyện")
print("Bootstrap       :", N_BOOT, "lần | alpha =", ALPHA)
print("Kết quả         :", R_DIR)
print("=" * 60)
if RUN_MODE == "smoke":
    print("ĐANG Ở CHẾ ĐỘ SMOKE: kết quả chỉ để kiểm tra pipeline, KHÔNG dùng cho báo cáo.")

with open(CONFIG_DIR / f"train_config_{TAG}.json", "w", encoding="utf-8") as f:
    json.dump(dict(run_mode=RUN_MODE, mode=MODE, train_cfg=TRAIN_CFG,
                   selection_experiment=SELECTION_EXPERIMENT, alpha=ALPHA,
                   n_boot=N_BOOT, boot_seed=BOOT_SEED, speed_key=SPEED_KEY),
              f, indent=2, ensure_ascii=False, default=str)
print("CELL 14 hoàn thành.")

# %% CELL-NB 17
# ============================================================
# CELL 15: GHI PHIÊN BẢN DỮ LIỆU VÀ MÔI TRƯỜNG (TÁI LẬP KẾT QUẢ)
# - mã băm SHA-256 của metadata, danh sách ảnh (tên + kích thước),
#   file chia fold, bảng đặc trưng
# - phiên bản thư viện, GPU, seed, cấu hình huấn luyện
# - cảnh báo nếu dữ liệu khác với lần chạy trước
# ============================================================

import os, sys, json, time, hashlib, platform, subprocess
from pathlib import Path
import torch, timm, sklearn, numpy as np, pandas as pd

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

if "feature_df" not in globals():
    feature_df = pd.read_csv(FEATURE_DIR / "multimodal_features.csv")

meta_sha = sha256_file(METADATA_PATH)
split_sha = sha256_file(SPLIT_DIR / "stratified_group_5fold.csv")
feat_sha = sha256_file(FEATURE_DIR / "multimodal_features.csv")

# Dấu vân tay của tập ảnh (tên file + kích thước byte), lưu cache để không tính lại
fp_cache = REPRO_DIR / "image_fingerprint_cache.json"
img_paths = sorted(feature_df["image_path"].astype(str).tolist())
cached = json.load(open(fp_cache)) if fp_cache.exists() else {}
if cached.get("n") == len(img_paths) and cached.get("meta_sha") == meta_sha:
    images_sha = cached["sha"]
else:
    lines = [f"{Path(p).name}:{os.path.getsize(p)}" for p in img_paths]
    images_sha = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    json.dump({"n": len(img_paths), "meta_sha": meta_sha, "sha": images_sha}, open(fp_cache, "w"))

dataset_version = f"HAM10000-meta{meta_sha[:8]}-img{images_sha[:8]}-n{len(img_paths)}"

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
manifest = {
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "run_mode": RUN_MODE,
    "dataset_version": dataset_version,
    "n_images_total": len(img_paths),
    "sha256": {
        "metadata_csv": meta_sha,
        "image_list": images_sha,
        "split_5fold_csv": split_sha,
        "multimodal_features_csv": feat_sha,
    },
    "class_counts": feature_df["dx"].value_counts().reindex(CLASS_NAMES).to_dict(),
    "seed": SEED,
    "deterministic_cudnn": bool(torch.backends.cudnn.deterministic),
    "train_cfg": TRAIN_CFG,
    "pretrained": bool(PRETRAINED),
    "backbones": BACKBONE_CONFIG,
    "experiments": EXPERIMENT_CONFIG,
    "environment": {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu_name,
    },
}

# So với lần chạy trước
ver_path = REPRO_DIR / "data_version.json"
if ver_path.exists():
    prev = json.load(open(ver_path))
    same = prev.get("sha256") == manifest["sha256"]
    print("Dữ liệu GIỐNG lần ghi trước." if same else
          "CẢNH BÁO: dữ liệu/chia fold KHÁC lần ghi trước -> kết quả cũ không còn tương thích!")
    if not same:
        for k in manifest["sha256"]:
            if prev.get("sha256", {}).get(k) != manifest["sha256"][k]:
                print("  khác ở:", k)
        backup = REPRO_DIR / f"data_version_{prev.get('created_at','old').replace(' ','_').replace(':','')}.json"
        json.dump(prev, open(backup, "w"), indent=2, ensure_ascii=False)
json.dump(manifest, open(ver_path, "w"), indent=2, ensure_ascii=False)
json.dump(manifest, open(REPRO_DIR / f"run_manifest_{TAG}.json", "w"), indent=2, ensure_ascii=False)

try:
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120).stdout
    (REPRO_DIR / "requirements_lock.txt").write_text(freeze)
except Exception as e:
    print("Không chạy được pip freeze:", e)

print("Phiên bản dữ liệu:", dataset_version)
print("Đã lưu:", ver_path)
print("CELL 15 hoàn thành.")

# %% CELL-NB 18
# ============================================================
# CELL 16: MODULE DÙNG CHUNG + BỘ NHỚ ĐỆM ẢNH + ĐẶC TRƯNG PHÂN TÍCH NHÓM
# - ham_common.py: một nguồn duy nhất cho tiền xử lý ảnh, đặc trưng màu,
#   độ mờ/độ sáng, ITA (màu da). Notebook và ứng dụng web dùng CHUNG file này
#   để đảm bảo tiền xử lý khi huấn luyện = khi triển khai.
# - Cache ảnh uint8 (N,S,S,3) để huấn luyện nhanh (toàn bộ nằm trên GPU).
# ============================================================

import os, sys, time, hashlib, importlib
import numpy as np, pandas as pd, cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

(WEBAPP_DIR / "app").mkdir(parents=True, exist_ok=True)

HAM_COMMON_SRC = r'''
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
'''
(WEBAPP_DIR / "app" / "ham_common.py").write_text(HAM_COMMON_SRC.lstrip("\n"), encoding="utf-8")
if str(WEBAPP_DIR / "app") not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR / "app"))
import ham_common
importlib.reload(ham_common)

# ------------------------------------------------------------
# 1. BẢNG DỮ LIỆU CỦA LẦN CHẠY (run_df)
# ------------------------------------------------------------
if "feature_df" not in globals():
    feature_df = pd.read_csv(FEATURE_DIR / "multimodal_features.csv")

all_splits = pd.read_csv(SPLIT_DIR / "stratified_group_5fold.csv")
all_splits["split"] = all_splits["split"].astype(str).str.lower().str.strip()
val_rows = all_splits[all_splits["split"].isin(["validation", "val", "valid"])]
assert val_rows["image_id"].is_unique, "Mỗi ảnh phải là validation đúng 1 lần."
val_fold_map = val_rows.set_index("image_id")["fold"]

base = feature_df.copy()
base["image_id"] = base["image_id"].astype(str)
base["val_fold"] = base["image_id"].map(val_fold_map)
assert base["val_fold"].notna().all(), "Có ảnh không thuộc fold nào."
base["val_fold"] = base["val_fold"].astype(int)

loc_df = pd.read_csv(METADATA_PATH)[["image_id", "localization"]].drop_duplicates("image_id")
base = base.merge(loc_df, on="image_id", how="left")
base["localization"] = base["localization"].fillna("unknown")

cap = MODE["subset_per_class"]
if cap:
    base = pd.concat([
        g.sample(n=min(len(g), cap), random_state=SEED)
        for _, g in base.groupby("dx")
    ])
run_df = base.sort_values("image_id").reset_index(drop=True)

COLOR_COLUMNS = [c for c in run_df.columns if c.startswith(("rgb_", "hsv_", "lab_"))]
METADATA_COLUMNS = ["age", "age_missing", "sex_male", "sex_female", "sex_unknown"]
assert len(COLOR_COLUMNS) == 90

Y = run_df["dx"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64).copy()
N = len(run_df)
print("Số ảnh trong lần chạy:", N, "| số tổn thương (lesion):", run_df["lesion_id"].nunique())
print(run_df["dx"].value_counts().reindex(CLASS_NAMES).to_dict())

# ------------------------------------------------------------
# 2. CACHE ẢNH uint8 (N, S, S, 3), RGB
# ------------------------------------------------------------
LOCAL_CACHE = LOCAL_CACHE_ROOT / "ham10000_image_cache"
# Cache ~1.5 GB (ảnh 224px, 10015 ảnh). Mặc định để trên đĩa Colab để KHÔNG tốn dung lượng Drive
# (Drive 15 GB dễ đầy); mất khi hết phiên và được tạo lại (vài phút). Đặt True để lưu vào Drive.
SAVE_CACHE_TO_DRIVE = False
CACHE_BASE = FEATURE_DIR if SAVE_CACHE_TO_DRIVE else (LOCAL_CACHE_ROOT / "ham_cache")
CACHE_BASE.mkdir(parents=True, exist_ok=True)
key = hashlib.sha1("|".join(run_df["image_id"]).encode()).hexdigest()[:10]
IMG_CACHE_PATH = CACHE_BASE / f"image_cache_{IMAGE_SIZE}_{N}_{key}.npy"

def _load_one(args):
    image_id, path = args
    p_local = LOCAL_CACHE / f"{image_id}{Path(path).suffix.lower()}"
    src = p_local if p_local.exists() else Path(path)
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Không đọc được {src}")
    return ham_common.bgr_to_rgb(ham_common.resize_bgr(bgr, IMAGE_SIZE))

if IMG_CACHE_PATH.exists():
    IMAGES = np.load(IMG_CACHE_PATH)
    print("Đã nạp cache ảnh:", IMG_CACHE_PATH.name, IMAGES.shape)
else:
    t0 = time.time()
    items = list(zip(run_df["image_id"], run_df["image_path"]))
    with ThreadPoolExecutor(max_workers=8) as ex:
        arrs = list(tqdm(ex.map(_load_one, items), total=len(items), desc="Tạo cache ảnh"))
    IMAGES = np.stack(arrs).astype(np.uint8)
    np.save(IMG_CACHE_PATH, IMAGES)
    print(f"Đã tạo cache {IMAGES.shape} trong {(time.time()-t0)/60:.1f} phút -> {IMG_CACHE_PATH.name}")
assert IMAGES.shape == (N, IMAGE_SIZE, IMAGE_SIZE, 3) and IMAGES.dtype == np.uint8

# ------------------------------------------------------------
# 3. KIỂM TRA KHỚP: đặc trưng màu tính lại từ cache == đặc trưng đã lưu
#    (đảm bảo ứng dụng web tính đặc trưng giống hệt lúc huấn luyện)
# ------------------------------------------------------------
rng_chk = np.random.default_rng(SEED)
chk_idx = rng_chk.choice(N, size=min(25, N), replace=False)
max_diff = 0.0
for i in chk_idx:
    bgr = cv2.cvtColor(IMAGES[i], cv2.COLOR_RGB2BGR)
    f = ham_common.color_features_from_bgr(bgr)
    ref = run_df.loc[i, COLOR_COLUMNS].to_numpy(dtype=float)
    cur = np.array([f[c] for c in COLOR_COLUMNS])
    max_diff = max(max_diff, float(np.abs(ref - cur).max()))
print(f"Sai khác lớn nhất giữa đặc trưng màu tính lại và đã lưu: {max_diff:.2e}")
assert max_diff < 1e-4, "Đặc trưng màu trong ham_common KHÔNG khớp CELL 07."

# ------------------------------------------------------------
# 4. ĐẶC TRƯNG PHÂN TÍCH NHÓM: ITA (màu da), độ mờ, độ sáng, nhóm tuổi
# ------------------------------------------------------------
ita, blur_var, brightness = [], [], []
for img in IMAGES:
    ita.append(ham_common.skin_ita(img))
    q = ham_common.quality_metrics(img)
    blur_var.append(q["blur_var"]); brightness.append(q["brightness"])
run_df["ita"] = ita
run_df["blur_var"] = blur_var
run_df["brightness"] = brightness

def ita_group(v):
    # Ngưỡng ITA theo Del Bino et al. (2006); gộp 3 nhóm tối nhất do HAM10000 rất ít
    if not np.isfinite(v): return "không rõ"
    if v > 55: return "ITA>55 (rất sáng)"
    if v > 41: return "ITA 41-55 (sáng)"
    if v > 28: return "ITA 28-41 (trung bình)"
    return "ITA<=28 (ngăm/tối)"

SKIN_ORDER = ["ITA>55 (rất sáng)", "ITA 41-55 (sáng)", "ITA 28-41 (trung bình)", "ITA<=28 (ngăm/tối)", "không rõ"]
AGE_ORDER = ["<30", "30-44", "45-59", "60-74", ">=75", "không rõ"]
SEX_ORDER = ["female", "male", "unknown"]

run_df["skin_group"] = run_df["ita"].apply(ita_group)
age_bins = pd.cut(run_df["age"], bins=[-1, 29.999, 44.999, 59.999, 74.999, 200],
                  labels=["<30", "30-44", "45-59", "60-74", ">=75"])
run_df["age_group"] = age_bins.astype(object).where(run_df["age"].notna(), "không rõ")

print("\nNhóm màu da (ITA):"); print(run_df["skin_group"].value_counts().reindex(SKIN_ORDER).fillna(0).astype(int).to_dict())
print("Nhóm tuổi        :", run_df["age_group"].value_counts().reindex(AGE_ORDER).fillna(0).astype(int).to_dict())
print("Giới tính        :", run_df["sex"].value_counts().to_dict())
print("LƯU Ý: ITA là chỉ số thay thế đo từ viền ảnh dermoscopy, chịu ảnh hưởng của ánh sáng/độ phân cực; "
      "HAM10000 không có nhãn Fitzpatrick nên nhóm tối màu rất ít.")

run_df.drop(columns=["image_path"]).to_csv(R_DIR / "run_table.csv", index=False)
print("CELL 16 hoàn thành.")

# %% CELL-NB 20
# ============================================================
# CELL 17: ĐỘNG CƠ HUẤN LUYỆN (GPU, có resume + checkpoint định kỳ)
# - Ảnh uint8 nằm sẵn trên GPU, tăng cường dữ liệu bằng GPU
#   (lật ngang/dọc, xoay ±15°) -> nhanh hơn DataLoader đọc JPEG từ Drive.
# - Chuẩn hóa tuổi/màu chỉ fit trên tập train của từng fold (không rò rỉ).
# - Chọn epoch tốt nhất theo Balanced Accuracy (BACC).
# - last.pth: checkpoint định kỳ (mô hình + optimizer + scheduler + RNG
#   + lịch sử) -> chạy lại sẽ tiếp tục đúng chỗ bị ngắt.
# - best.pth: checkpoint tốt nhất theo BACC.
# ============================================================

import os, gc, copy, math, time, json, shutil
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

use_amp = DEVICE.type == "cuda"
MEAN_T = torch.tensor(IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
STD_T = torch.tensor(IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)

IMG_T = torch.from_numpy(IMAGES).to(DEVICE)               # (N,S,S,3) uint8
Y_T = torch.from_numpy(Y).to(DEVICE)

# ------------------------------------------------------------
# 1. TIỀN XỬ LÝ BẢNG THEO FOLD (fit trên train, áp dụng cho tất cả)
# ------------------------------------------------------------
def fit_tabular_params(train_mask):
    """Trả về tham số chuẩn hóa fit trên các dòng train_mask (để lưu cho web app)."""
    age = run_df[["age"]].to_numpy(dtype=float)
    imp = SimpleImputer(strategy="median").fit(age[train_mask])
    age_sc = StandardScaler().fit(imp.transform(age[train_mask]))
    col = run_df[COLOR_COLUMNS].to_numpy(dtype=float)
    col_sc = StandardScaler().fit(col[train_mask])
    return {
        "age_median": float(imp.statistics_[0]),
        "age_mean": float(age_sc.mean_[0]),
        "age_scale": float(age_sc.scale_[0]) if age_sc.scale_[0] > 0 else 1.0,
        "color_columns": list(COLOR_COLUMNS),
        "color_mean": col_sc.mean_.tolist(),
        "color_scale": np.where(col_sc.scale_ > 0, col_sc.scale_, 1.0).tolist(),
    }

def apply_tabular_params(params):
    age = run_df["age"].to_numpy(dtype=float)
    age = np.where(np.isnan(age), params["age_median"], age)
    age_z = (age - params["age_mean"]) / params["age_scale"]
    meta = np.column_stack([
        age_z,
        run_df[["age_missing", "sex_male", "sex_female", "sex_unknown"]].to_numpy(dtype=float),
    ]).astype(np.float32)
    col = run_df[COLOR_COLUMNS].to_numpy(dtype=float)
    col_z = ((col - np.array(params["color_mean"])) / np.array(params["color_scale"])).astype(np.float32)
    return meta, col_z

_TAB_CACHE = {}
def fold_tabular(fold):
    if fold not in _TAB_CACHE:
        params = fit_tabular_params((run_df["val_fold"] != fold).to_numpy())
        meta, col = apply_tabular_params(params)
        _TAB_CACHE[fold] = (
            torch.from_numpy(meta).to(DEVICE), torch.from_numpy(col).to(DEVICE), params
        )
    return _TAB_CACHE[fold]

# ------------------------------------------------------------
# 2. TĂNG CƯỜNG DỮ LIỆU TRÊN GPU
# ------------------------------------------------------------
def to_input(x_uint8_nhwc, augment=False, rot_deg=15.0):
    x = x_uint8_nhwc.permute(0, 3, 1, 2).float().div_(255.0)
    if augment:
        B = x.size(0)
        dev = x.device
        hflip = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
        vflip = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
        x = torch.where(hflip, x.flip(3), x)
        x = torch.where(vflip, x.flip(2), x)
        ang = (torch.rand(B, device=dev) * 2 - 1) * rot_deg * math.pi / 180.0
        cos, sin, zero = ang.cos(), ang.sin(), torch.zeros_like(ang)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1),
                             torch.stack([sin, cos, zero], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (x - MEAN_T) / STD_T

# ------------------------------------------------------------
# 3. ĐÁNH GIÁ
# ------------------------------------------------------------
@torch.no_grad()
def predict_logits(model, idx, meta_t, color_t, bs=64):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b = torch.from_numpy(idx[i:i + bs]).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            lg = model(to_input(IMG_T[b]), meta_t[b], color_t[b])
        out.append(lg.float().cpu())
    return torch.cat(out).numpy()

def eval_metrics(y_true, logits):
    pred = logits.argmax(1)
    ce = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y_true)).item()
    return dict(
        val_loss=ce,
        val_accuracy=accuracy_score(y_true, pred),
        val_bacc=balanced_accuracy_score(y_true, pred),
        val_macro_f1=f1_score(y_true, pred, average="macro", zero_division=0),
    )

def build_model(backbone, experiment, pretrained=None):
    cfg = EXPERIMENT_CONFIG[experiment]
    return HAM10000MultimodalModel(
        backbone_name=backbone, use_metadata=cfg["use_metadata"],
        use_color=cfg["use_color"], dropout=TRAIN_CFG["dropout"], pretrained=pretrained,
    ).to(DEVICE)

def run_name(backbone, experiment, fold):
    return f"{backbone}__{experiment}__fold{fold}"

def _atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

# ------------------------------------------------------------
# 4. HUẤN LUYỆN MỘT LƯỢT (backbone, cấu hình đầu vào, fold)
# ------------------------------------------------------------
def train_one_run(backbone, experiment, fold, verbose=True):
    name = run_name(backbone, experiment, fold)
    run_dir = R_DIR / "runs" / name
    ck_dir = CK_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    done_path = run_dir / "done.json"
    if done_path.exists():
        return json.load(open(done_path))

    cfg = TRAIN_CFG
    set_seed(SEED + 100 * fold)
    rng = np.random.default_rng(SEED + 100 * fold)

    tr_idx = np.where(run_df["val_fold"].to_numpy() != fold)[0]
    va_idx = np.where(run_df["val_fold"].to_numpy() == fold)[0]
    meta_t, color_t, _ = fold_tabular(fold)

    counts = np.bincount(Y[tr_idx], minlength=NUM_CLASSES)
    assert (counts > 0).all(), f"{name}: thiếu lớp trong tập train {counts}"
    class_w = torch.tensor(len(tr_idx) / (NUM_CLASSES * counts), dtype=torch.float32, device=DEVICE)

    model = build_model(backbone, experiment)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_bacc, best_epoch, bad, start_epoch = [], -1.0, 0, 0, 1
    last_path, best_path = ck_dir / "last.pth", ck_dir / "best.pth"

    if last_path.exists():                                   # ---- RESUME ----
        ck = torch.load(last_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        history, best_bacc, best_epoch = ck["history"], ck["best_bacc"], ck["best_epoch"]
        bad, start_epoch = ck["bad"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if DEVICE.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        rng = np.random.default_rng(SEED + 100 * fold + start_epoch)
        if verbose: print(f"  [resume] {name} từ epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        loss_sum, correct, seen = 0.0, 0, 0
        for i in range(0, len(perm), cfg["batch_size"]):
            b_np = perm[i:i + cfg["batch_size"]]
            if len(b_np) < 2:                                # BatchNorm1d cần batch >= 2
                continue
            b = torch.from_numpy(b_np).to(DEVICE)
            x = to_input(IMG_T[b], augment=True, rot_deg=cfg["rotation_deg"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x, meta_t[b], color_t[b])
                loss = criterion(logits, Y_T[b])
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            loss_sum += loss.item() * len(b_np)
            correct += (logits.argmax(1) == Y_T[b]).sum().item()
            seen += len(b_np)

        val_logits = predict_logits(model, va_idx, meta_t, color_t, cfg["eval_batch_size"])
        m = eval_metrics(Y[va_idx], val_logits)
        scheduler.step(m["val_bacc"])
        rec = dict(epoch=epoch, train_loss=loss_sum / max(seen, 1), train_accuracy=correct / max(seen, 1),
                   lr=optimizer.param_groups[0]["lr"], time_seconds=time.time() - t0, **m)
        history.append(rec)
        if verbose:
            print(f"  {name} ep {epoch:02d}/{cfg['epochs']} | loss {rec['train_loss']:.3f} "
                  f"| val BACC {m['val_bacc']:.4f} F1 {m['val_macro_f1']:.4f} Acc {m['val_accuracy']:.4f} "
                  f"| {rec['time_seconds']:.0f}s")

        if m["val_bacc"] > best_bacc:
            best_bacc, best_epoch, bad = m["val_bacc"], epoch, 0
            _atomic_save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_bacc": best_bacc,
                          "backbone": backbone, "experiment": experiment, "fold": fold,
                          "class_names": CLASS_NAMES}, best_path)
        else:
            bad += 1

        stop = bad >= cfg["patience"]
        if epoch % cfg["ckpt_every"] == 0 and not stop and epoch < cfg["epochs"]:
            _atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                          "history": history, "best_bacc": best_bacc, "best_epoch": best_epoch,
                          "bad": bad, "epoch": epoch, "rng_cpu": torch.get_rng_state(),
                          "rng_cuda": torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None},
                         last_path)
        if stop:
            if verbose: print("  early stopping.")
            break

    # ---- Dự đoán validation bằng checkpoint tốt nhất (dùng cho OOF) ----
    best = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    val_logits = predict_logits(model, va_idx, meta_t, color_t, cfg["eval_batch_size"])
    final_m = eval_metrics(Y[va_idx], val_logits)
    np.savez_compressed(run_dir / "val_pred.npz", idx=va_idx, y=Y[va_idx], logits=val_logits.astype(np.float32))
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    info = dict(name=name, backbone=backbone, experiment=experiment, fold=fold, best_epoch=best_epoch,
                best_val_bacc=final_m["val_bacc"], best_val_macro_f1=final_m["val_macro_f1"],
                best_val_accuracy=final_m["val_accuracy"], n_params=n_params,
                epochs_run=len(history), train_seconds=float(sum(h["time_seconds"] for h in history)),
                seed=SEED + 100 * fold)
    json.dump(info, open(done_path, "w"), indent=2)
    if last_path.exists():
        last_path.unlink()                                   # last.pth chỉ cần khi chưa xong
    del model, optimizer
    gc.collect()
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    return info

def execute_grid(pairs, folds=ALL_FOLDS):
    """pairs: danh sách (backbone, experiment). Bỏ qua run đã hoàn tất."""
    todo = [(b, e, f) for (b, e) in pairs for f in folds
            if not (R_DIR / "runs" / run_name(b, e, f) / "done.json").exists()]
    total = len(pairs) * len(folds)
    print(f"Tổng {total} lượt, đã xong {total - len(todo)}, còn {len(todo)}.")
    t_start = time.time()
    for k, (b, e, f) in enumerate(todo, 1):
        t0 = time.time()
        print(f"\n[{k}/{len(todo)}] {b} | {e} | fold {f}")
        info = train_one_run(b, e, f)
        el = time.time() - t_start
        print(f"  -> BACC {info['best_val_bacc']:.4f} (epoch {info['best_epoch']}) | "
              f"{time.time()-t0:.0f}s | còn ~{el/k*(len(todo)-k)/60:.0f} phút")

def load_oof(backbone, experiment):
    """Gộp dự đoán validation của 5 fold thành dự đoán out-of-fold cho từng ảnh."""
    logits = np.full((N, NUM_CLASSES), np.nan, dtype=np.float32)
    for f in ALL_FOLDS:
        p = R_DIR / "runs" / run_name(backbone, experiment, f) / "val_pred.npz"
        if not p.exists():
            raise FileNotFoundError(f"Chưa có {p.name}. Hãy chạy hết lưới huấn luyện.")
        z = np.load(p)
        logits[z["idx"]] = z["logits"]
    assert np.isfinite(logits).all(), "OOF chưa phủ hết ảnh."
    return logits

print("Động cơ huấn luyện sẵn sàng. Thiết bị:", DEVICE, "| AMP:", use_amp)
print("Ảnh trên thiết bị:", tuple(IMG_T.shape), IMG_T.dtype)
print("CELL 17 hoàn thành.")

# %% CELL-NB 21
# ============================================================
# CELL 18: GIAI ĐOẠN 1 - HUẤN LUYỆN 4 BACKBONE x 5 FOLD
# (chạy lại bao nhiêu lần cũng được: lượt đã xong sẽ được bỏ qua,
#  lượt dở dang sẽ tiếp tục từ last.pth)
# ============================================================

STAGE1_PAIRS = [(b, e) for e in MODE["experiments_stage1"] for b in BACKBONE_CONFIG]
execute_grid(STAGE1_PAIRS)

print("\nCELL 18 hoàn thành.")

# %% CELL-NB 23
# ============================================================
# CELL 19: CHỈ SỐ OUT-OF-FOLD, KHOẢNG TIN CẬY 95% BẰNG BOOTSTRAP
#          VÀ SO SÁNH CẶP GIỮA CÁC MÔ HÌNH
# - Dự đoán OOF: mỗi ảnh được dự đoán đúng 1 lần bởi mô hình chưa thấy nó.
# - Bootstrap THEO NHÓM TỔN THƯƠNG (lesion_id): HAM10000 có nhiều ảnh cho
#   cùng một tổn thương, resample theo ảnh sẽ làm khoảng tin cậy quá hẹp.
# - So sánh cặp: dùng CHUNG một bộ mẫu bootstrap cho mọi mô hình, tính phân
#   phối của hiệu BACC; p-value hai phía từ bootstrap, hiệu chỉnh Holm.
# ============================================================

import itertools, json, time
import numpy as np, pandas as pd
import torch, timm

C = NUM_CLASSES
MEL = CLASS_TO_IDX["mel"]

def group_codes(groups):
    codes, uniq = pd.factorize(pd.Series(groups))
    return codes, len(uniq)

def conf_by_group(y, pred, codes, G):
    """Ma trận nhầm lẫn (true x pred) làm phẳng, tách theo từng nhóm tổn thương: (G, C*C)."""
    conf = np.zeros((G, C * C), dtype=np.float64)
    np.add.at(conf, (codes, y * C + pred), 1.0)
    return conf

def metrics_from_conf(conf):
    """conf: (..., C*C) -> dict các chỉ số, mỗi chỉ số có shape (B,)."""
    cm = np.atleast_2d(conf).reshape(-1, C, C)
    tp = np.einsum("bii->bi", cm)
    support, predicted = cm.sum(2), cm.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        denom = support + predicted
        f1 = np.where(denom > 0, 2 * tp / denom, np.nan)
        out = dict(bacc=np.nanmean(recall, 1), macro_f1=np.nanmean(f1, 1),
                   accuracy=tp.sum(1) / cm.sum((1, 2)), mel_recall=recall[:, MEL])
    out["recall"] = recall
    return out

def make_boot_weights(G, B, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(np.float64)   # (B,G) số lần chọn mỗi nhóm

def pct_ci(x, level=0.95):
    a = (1 - level) / 2 * 100
    return float(np.percentile(x, a)), float(np.percentile(x, 100 - a))

def paired_test(boot_a, boot_b):
    d = np.asarray(boot_a) - np.asarray(boot_b)
    lo, hi = pct_ci(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    p = float(min(1.0, max(p, 1.0 / len(d))))
    return dict(diff=float(d.mean()), ci_low=lo, ci_high=hi, p_value=p)

def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

# ------------------------------------------------------------
# 1. ĐỘ PHỨC TẠP VÀ ĐỘ TRỄ (tham số, độ trễ CPU/GPU, thông lượng)
# ------------------------------------------------------------
def benchmark_model(backbone, experiment, n_warm=5, n_iter=30):
    model = build_model(backbone, experiment, pretrained=False).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    S = IMAGE_SIZE
    res = dict(params_m=n_params)

    def _time(m, dev, bs, iters):
        x = torch.randn(bs, 3, S, S, device=dev)
        md = torch.randn(bs, NUM_METADATA_FEATURES, device=dev)
        cl = torch.randn(bs, len(COLOR_COLUMNS), device=dev)
        ts = []
        with torch.no_grad():
            for i in range(n_warm + iters):
                if dev.type == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter()
                m(x, md, cl)
                if dev.type == "cuda": torch.cuda.synchronize()
                if i >= n_warm: ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))

    cpu = torch.device("cpu")
    m_cpu = copy.deepcopy(model).to(cpu).eval()
    res["latency_cpu_ms"] = _time(m_cpu, cpu, 1, n_iter)
    if DEVICE.type == "cuda":
        res["latency_gpu_ms"] = _time(model, DEVICE, 1, n_iter)
        res["throughput_gpu_img_s"] = 32 / (_time(model, DEVICE, 32, 10) / 1000)
    else:
        res["latency_gpu_ms"] = float("nan"); res["throughput_gpu_img_s"] = float("nan")
    del model, m_cpu
    return res

bench_path = R_DIR / "benchmark.csv"
if bench_path.exists():
    bench_df = pd.read_csv(bench_path, index_col=0)
else:
    rows = {b: benchmark_model(b, SELECTION_EXPERIMENT) for b in BACKBONE_CONFIG}
    bench_df = pd.DataFrame(rows).T
    bench_df.to_csv(bench_path)
print("Độ phức tạp / độ trễ (batch=1):")
print(bench_df.round(2).to_string())

# ------------------------------------------------------------
# 2. OOF + BOOTSTRAP CHO CÁC BACKBONE (cấu hình đầu vào SELECTION_EXPERIMENT)
# ------------------------------------------------------------
codes, G = group_codes(run_df["lesion_id"].to_numpy())
W = make_boot_weights(G, N_BOOT, BOOT_SEED)

def oof_conf(backbone, experiment):
    logits = load_oof(backbone, experiment)
    pred = logits.argmax(1)
    return logits, pred, conf_by_group(Y, pred, codes, G)

MODEL_LIST = list(BACKBONE_CONFIG)
oof = {m: oof_conf(m, SELECTION_EXPERIMENT) for m in MODEL_LIST}
point = {m: {k: float(v[0]) for k, v in metrics_from_conf(oof[m][2].sum(0)).items() if k != "recall"} for m in MODEL_LIST}
boot = {m: metrics_from_conf(W @ oof[m][2]) for m in MODEL_LIST}

rows = []
for m in MODEL_LIST:
    r = {"model": m}
    for k in ["bacc", "macro_f1", "accuracy", "mel_recall"]:
        lo, hi = pct_ci(boot[m][k])
        r[k] = point[m][k]; r[f"{k}_ci_low"] = lo; r[f"{k}_ci_high"] = hi
    r["bacc_mean_over_folds"] = float(np.mean([json.load(open(R_DIR/"runs"/run_name(m, SELECTION_EXPERIMENT, f)/"done.json"))["best_val_bacc"] for f in ALL_FOLDS]))
    r["bacc_sd_over_folds"] = float(np.std([json.load(open(R_DIR/"runs"/run_name(m, SELECTION_EXPERIMENT, f)/"done.json"))["best_val_bacc"] for f in ALL_FOLDS], ddof=1))
    r.update(bench_df.loc[m].to_dict())
    rows.append(r)
summary_df = pd.DataFrame(rows).set_index("model").sort_values("bacc", ascending=False)
summary_df.to_csv(R_DIR / "model_summary_bootstrap.csv")

show = summary_df[["bacc", "bacc_ci_low", "bacc_ci_high", "macro_f1", "accuracy", "mel_recall", "params_m", "latency_cpu_ms"]].round(4)
print("\nBẢNG TỔNG HỢP (OOF, 95% CI bootstrap theo nhóm tổn thương, B =", N_BOOT, ")")
print(show.to_string())

# ------------------------------------------------------------
# 3. SO SÁNH CẶP (mọi cặp) + so với mô hình tốt nhất
# ------------------------------------------------------------
pair_rows = []
for a, b in itertools.combinations(MODEL_LIST, 2):
    for metric in ["bacc", "macro_f1"]:
        t = paired_test(boot[a][metric], boot[b][metric])
        pair_rows.append(dict(model_a=a, model_b=b, metric=metric, **t))
pairs_df = pd.DataFrame(pair_rows)
for metric in ["bacc", "macro_f1"]:
    mask = pairs_df["metric"] == metric
    pairs_df.loc[mask, "p_holm"] = holm_adjust(pairs_df.loc[mask, "p_value"].to_numpy())
pairs_df["significant"] = pairs_df["p_holm"] < ALPHA
pairs_df.to_csv(R_DIR / "pairwise_comparisons.csv", index=False)
print("\nSO SÁNH CẶP (hiệu = A - B, Holm trên tất cả các cặp):")
print(pairs_df[pairs_df.metric == PRIMARY_METRIC].round(4).to_string(index=False))
print("\nCELL 19 hoàn thành.")

# %% CELL-NB 24
# ============================================================
# CELL 20: QUY TẮC CHỌN MÔ HÌNH
#   1) Mô hình có BACC cao nhất là ứng viên tốt nhất.
#   2) Với mỗi mô hình còn lại: so sánh cặp (cùng mẫu bootstrap, Holm).
#      Nếu BACC của mô hình tốt nhất KHÔNG hơn có ý nghĩa thống kê
#      (p_Holm >= ALPHA) thì mô hình đó được xem là "ngang bằng".
#   3) Trong nhóm {tốt nhất + các mô hình ngang bằng} chọn mô hình
#      gọn và nhanh nhất: xếp hạng theo số tham số và độ trễ CPU,
#      tổng hạng nhỏ nhất thắng (hòa: ưu tiên BACC cao hơn).
# ============================================================

def select_model(summary, boot, metric=PRIMARY_METRIC, alpha=ALPHA):
    order = summary.sort_values(metric, ascending=False)
    best = order.index[0]
    others = [m for m in order.index if m != best]
    rows = []
    for m in others:
        t = paired_test(boot[best][metric], boot[m][metric])
        rows.append(dict(model=m, **t))
    cmp = pd.DataFrame(rows)
    if len(cmp):
        cmp["p_holm"] = holm_adjust(cmp["p_value"].to_numpy())
        cmp["best_significantly_better"] = (cmp["p_holm"] < alpha) & (cmp["ci_low"] > 0)
    tied = [best] + (cmp.loc[~cmp["best_significantly_better"], "model"].tolist() if len(cmp) else [])
    cand = summary.loc[tied].copy()
    cand["rank_params"] = cand["params_m"].rank(method="min")
    cand["rank_speed"] = cand[SPEED_KEY].rank(method="min")
    cand["rank_sum"] = cand["rank_params"] + cand["rank_speed"]
    cand = cand.sort_values(["rank_sum", metric], ascending=[True, False])
    chosen = cand.index[0]
    return best, chosen, cmp, cand

best_model, SELECTED_BACKBONE, cmp_best, candidates = select_model(summary_df, boot)

print(f"Mô hình có {PRIMARY_METRIC.upper()} cao nhất : {best_model} "
      f"({summary_df.loc[best_model, PRIMARY_METRIC]:.4f})")
print("\nSo với mô hình tốt nhất (hiệu = tốt nhất - mô hình khác):")
print(cmp_best.round(4).to_string(index=False))
print("\nNhóm ứng viên 'ngang bằng thống kê' và xếp hạng gọn/nhanh:")
print(candidates[["bacc", "params_m", SPEED_KEY, "rank_params", "rank_speed", "rank_sum"]].round(4).to_string())

if SELECTED_BACKBONE == best_model:
    reason = ("Mô hình có BACC cao nhất, đồng thời không có mô hình ngang bằng nào gọn/nhanh hơn."
              if len(candidates) > 1 else
              "Mô hình có BACC cao nhất và vượt có ý nghĩa thống kê tất cả mô hình còn lại.")
else:
    reason = (f"{best_model} có BACC cao nhất nhưng chênh lệch với {SELECTED_BACKBONE} KHÔNG có ý nghĩa thống kê; "
              f"chọn {SELECTED_BACKBONE} vì gọn và nhanh hơn.")
print(f"\n>>> MÔ HÌNH ĐƯỢC CHỌN: {SELECTED_BACKBONE}\n    Lý do: {reason}")

selection = dict(
    rule=("BACC cao nhất; nếu chênh lệch không có ý nghĩa thống kê (Holm, alpha=%.2f) "
          "thì chọn mô hình gọn và nhanh hơn (tổng hạng #tham số + độ trễ CPU)" % ALPHA),
    primary_metric=PRIMARY_METRIC, alpha=ALPHA, n_boot=N_BOOT,
    best_by_metric=best_model, selected=SELECTED_BACKBONE, reason=reason,
    experiment=SELECTION_EXPERIMENT,
    comparisons_vs_best=cmp_best.to_dict("records"),
    candidates=candidates.reset_index().to_dict("records"),
    run_mode=RUN_MODE,
)
json.dump(selection, open(R_DIR / "model_selection.json", "w"), indent=2, ensure_ascii=False, default=float)
print("Đã lưu:", R_DIR / "model_selection.json")
print("CELL 20 hoàn thành.")

# %% CELL-NB 25
# ============================================================
# CELL 21: BIỂU ĐỒ SO SÁNH MÔ HÌNH
# ============================================================

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
PALETTE = dict(zip(MODEL_LIST, sns.color_palette("Set2", len(MODEL_LIST))))

def save_fig(fig, name):
    path = F_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("  đã lưu", path.name)
    plt.show()

order_models = summary_df.index.tolist()

# --- 1. BACC và Macro-F1 kèm khoảng tin cậy 95% ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, metric, title in zip(axes, ["bacc", "macro_f1", "mel_recall"],
                             ["Balanced Accuracy (BACC)", "Macro-F1", "Độ nhạy melanoma (recall lớp mel)"]):
    vals = summary_df.loc[order_models, metric].to_numpy()
    lo = vals - summary_df.loc[order_models, f"{metric}_ci_low"].to_numpy()
    hi = summary_df.loc[order_models, f"{metric}_ci_high"].to_numpy() - vals
    bars = ax.bar(order_models, vals, yerr=[lo, hi], capsize=5, color=[PALETTE[m] for m in order_models],
                  edgecolor="black", linewidth=0.6)
    for b, m, h in zip(bars, order_models, hi):
        if m == SELECTED_BACKBONE:
            b.set_hatch("//")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + h + 0.005, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_title(title); ax.set_ylim(0, min(1.0, max(vals + hi) * 1.15 + 0.02))
    ax.tick_params(axis="x", rotation=20)
fig.suptitle(f"So sánh backbone (OOF, 95% CI bootstrap theo lesion, B={N_BOOT}); "
             f"gạch chéo = mô hình được chọn", y=1.03)
fig.tight_layout(); save_fig(fig, "fig01_model_comparison.png")

# --- 2. Forest plot hiệu BACC theo cặp ---
pb = pairs_df[pairs_df.metric == "bacc"].copy()
pb["label"] = pb["model_a"] + " - " + pb["model_b"]
pb = pb.sort_values("diff")
fig, ax = plt.subplots(figsize=(8, 0.6 * len(pb) + 1.5))
y = np.arange(len(pb))
colors = ["#c0392b" if s else "#7f8c8d" for s in pb["significant"]]
ax.hlines(y, pb["ci_low"], pb["ci_high"], color=colors, lw=2.5)
ax.scatter(pb["diff"], y, color=colors, zorder=3, s=45)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(y); ax.set_yticklabels(pb["label"])
for yi, (_, r) in zip(y, pb.iterrows()):
    ax.text(ax.get_xlim()[1], yi, f"  p_Holm={r['p_holm']:.3f}", va="center", fontsize=8)
ax.set_xlabel("Hiệu BACC (A - B) và 95% CI bootstrap cặp"); ax.set_title("So sánh cặp: đỏ = khác biệt có ý nghĩa (Holm)")
fig.tight_layout(); save_fig(fig, "fig02_paired_differences.png")

# --- 3. Đánh đổi độ chính xác - tốc độ - kích thước ---
fig, ax = plt.subplots(figsize=(6.5, 4.6))
for m in order_models:
    r = summary_df.loc[m]
    ax.errorbar(r[SPEED_KEY], r["bacc"], yerr=[[r["bacc"] - r["bacc_ci_low"]], [r["bacc_ci_high"] - r["bacc"]]],
                fmt="none", ecolor="gray", capsize=3, zorder=1)
    ax.scatter(r[SPEED_KEY], r["bacc"], s=40 + 18 * r["params_m"], color=PALETTE[m], edgecolor="black",
               zorder=2, label=f"{m} ({r['params_m']:.1f}M)")
    ax.annotate(m, (r[SPEED_KEY], r["bacc"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
sel = summary_df.loc[SELECTED_BACKBONE]
ax.scatter(sel[SPEED_KEY], sel["bacc"], s=420, facecolor="none", edgecolor="red", lw=2, zorder=3)
ax.set_xlabel("Độ trễ CPU, batch=1 (ms) - thấp hơn là tốt"); ax.set_ylabel("BACC (OOF)")
ax.set_title("Chính xác vs tốc độ (kích thước bóng = số tham số; vòng đỏ = được chọn)")
ax.legend(fontsize=8, loc="best")
fig.tight_layout(); save_fig(fig, "fig03_accuracy_vs_speed.png")

# --- 4. Ma trận nhầm lẫn chuẩn hóa theo hàng ---
n_m = len(order_models)
fig, axes = plt.subplots(1, n_m, figsize=(4.2 * n_m, 4))
axes = np.atleast_1d(axes)
for ax, m in zip(axes, order_models):
    cm = oof[m][2].sum(0).reshape(C, C)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, annot_kws={"fontsize": 7})
    ax.set_title(m); ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    ax.grid(False)
fig.tight_layout(); save_fig(fig, "fig04_confusion_matrices.png")

# --- 5. Recall theo lớp ---
rec = pd.DataFrame({m: metrics_from_conf(oof[m][2].sum(0))["recall"][0] for m in order_models}, index=CLASS_NAMES).T
fig, ax = plt.subplots(figsize=(8, 0.7 * len(order_models) + 1.5))
sns.heatmap(rec, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Recall"})
ax.set_title("Recall theo từng lớp (OOF)"); ax.grid(False)
fig.tight_layout(); save_fig(fig, "fig05_per_class_recall.png")
rec.to_csv(R_DIR / "per_class_recall_models.csv")

# --- 6. Đường học (BACC validation theo epoch, trung bình các fold) ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for m in order_models:
    hs = [pd.read_csv(R_DIR / "runs" / run_name(m, SELECTION_EXPERIMENT, f) / "history.csv") for f in ALL_FOLDS]
    L = max(len(h) for h in hs)
    for ax, col, ttl in zip(axes, ["val_bacc", "train_loss"], ["BACC validation", "Loss huấn luyện"]):
        mat = np.full((len(hs), L), np.nan)
        for i, h in enumerate(hs): mat[i, :len(h)] = h[col].to_numpy()
        mu, sd = np.nanmean(mat, 0), np.nanstd(mat, 0)
        ax.plot(range(1, L + 1), mu, marker="o", ms=3, label=m, color=PALETTE[m])
        ax.fill_between(range(1, L + 1), mu - sd, mu + sd, alpha=0.15, color=PALETTE[m])
        ax.set_title(ttl + " (TB ± SD qua 5 fold)"); ax.set_xlabel("Epoch")
axes[0].legend(fontsize=8)
fig.tight_layout(); save_fig(fig, "fig06_learning_curves.png")

# --- 7. Dao động giữa các fold và thời gian huấn luyện ---
fold_rows = []
for m in order_models:
    for f in ALL_FOLDS:
        d = json.load(open(R_DIR / "runs" / run_name(m, SELECTION_EXPERIMENT, f) / "done.json"))
        fold_rows.append(dict(model=m, fold=f, bacc=d["best_val_bacc"], minutes=d["train_seconds"] / 60, best_epoch=d["best_epoch"]))
fold_df = pd.DataFrame(fold_rows); fold_df.to_csv(R_DIR / "fold_results.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
sns.stripplot(data=fold_df, x="model", y="bacc", order=order_models, hue="model", palette=PALETTE, size=8,
              edgecolor="black", linewidth=0.6, ax=axes[0], legend=False)
sns.pointplot(data=fold_df, x="model", y="bacc", order=order_models, color="black", linestyles="", markers="_",
              errorbar=None, ax=axes[0])
axes[0].set_title("BACC từng fold"); axes[0].tick_params(axis="x", rotation=20)
sns.barplot(data=fold_df, x="model", y="minutes", order=order_models, hue="model", palette=PALETTE,
            errorbar="sd", ax=axes[1], legend=False)
axes[1].set_title("Thời gian huấn luyện / fold (phút)"); axes[1].tick_params(axis="x", rotation=20)
fig.tight_layout(); save_fig(fig, "fig07_fold_variation_and_time.png")

# --- 8. Phân bố lớp ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
cnt = run_df["dx"].value_counts().reindex(CLASS_NAMES)
axes[0].bar(CLASS_NAMES, cnt.values, color=sns.color_palette("tab10", C))
for i, v in enumerate(cnt.values): axes[0].text(i, v, str(v), ha="center", va="bottom", fontsize=8)
axes[0].set_title("Phân bố lớp (mất cân bằng)")
fold_cls = pd.crosstab(run_df["val_fold"], run_df["dx"]).reindex(columns=CLASS_NAMES)
sns.heatmap(fold_cls, annot=True, fmt="d", cmap="Greens", ax=axes[1], cbar=False)
axes[1].set_title("Số ảnh validation theo fold x lớp"); axes[1].grid(False)
fig.tight_layout(); save_fig(fig, "fig08_class_distribution.png")
print("CELL 21 hoàn thành.")

# %% CELL-NB 27
# ============================================================
# CELL 22: GIAI ĐOẠN 2 - ABLATION ĐẦU VÀO (ảnh / +metadata / +màu / +cả hai)
#          cho mô hình ĐƯỢC CHỌN, kèm khoảng tin cậy và so sánh cặp
# ============================================================

ABL_EXPERIMENTS = list(EXPERIMENTS)
if RUN_MODE == "full":
    ABL_BACKBONE_LIST = list(BACKBONE_CONFIG)      # full: đã chạy đủ tất cả
else:
    ABL_BACKBONE_LIST = [SELECTED_BACKBONE]
    execute_grid([(SELECTED_BACKBONE, e) for e in ABL_EXPERIMENTS])

abl_oof = {e: oof_conf(SELECTED_BACKBONE, e) for e in ABL_EXPERIMENTS}
abl_boot = {e: metrics_from_conf(W @ abl_oof[e][2]) for e in ABL_EXPERIMENTS}
abl_point = {e: {k: float(v[0]) for k, v in metrics_from_conf(abl_oof[e][2].sum(0)).items() if k != "recall"} for e in ABL_EXPERIMENTS}

rows = []
for e in ABL_EXPERIMENTS:
    r = {"experiment": e}
    for k in ["bacc", "macro_f1", "accuracy", "mel_recall"]:
        lo, hi = pct_ci(abl_boot[e][k]); r[k] = abl_point[e][k]; r[f"{k}_ci_low"] = lo; r[f"{k}_ci_high"] = hi
    rows.append(r)
abl_df = pd.DataFrame(rows).set_index("experiment")

ref = "image_only"
cmp_rows = []
for e in ABL_EXPERIMENTS:
    if e == ref: continue
    t = paired_test(abl_boot[e]["bacc"], abl_boot[ref]["bacc"])
    cmp_rows.append(dict(experiment=e, vs=ref, **t))
abl_cmp = pd.DataFrame(cmp_rows)
abl_cmp["p_holm"] = holm_adjust(abl_cmp["p_value"].to_numpy())
abl_cmp["significant"] = abl_cmp["p_holm"] < ALPHA
abl_df.to_csv(R_DIR / "ablation_inputs.csv"); abl_cmp.to_csv(R_DIR / "ablation_inputs_vs_image_only.csv", index=False)

print(f"ABLATION ĐẦU VÀO - backbone {SELECTED_BACKBONE} (OOF, 95% CI bootstrap)")
print(abl_df[["bacc", "bacc_ci_low", "bacc_ci_high", "macro_f1", "mel_recall"]].round(4).to_string())
print("\nSo với image_only (hiệu = cấu hình - image_only):")
print(abl_cmp.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
names = ABL_EXPERIMENTS
v = abl_df.loc[names, "bacc"].to_numpy()
yerr = [v - abl_df.loc[names, "bacc_ci_low"].to_numpy(), abl_df.loc[names, "bacc_ci_high"].to_numpy() - v]
axes[0].bar(names, v, yerr=yerr, capsize=5, color=sns.color_palette("Set3", len(names)), edgecolor="black")
for i, x in enumerate(v): axes[0].text(i, x + 0.005, f"{x:.3f}", ha="center")
axes[0].set_title(f"BACC theo cấu hình đầu vào ({SELECTED_BACKBONE})"); axes[0].tick_params(axis="x", rotation=20)
ac = abl_cmp.sort_values("diff")
yy = np.arange(len(ac)); cols = ["#c0392b" if s else "#7f8c8d" for s in ac["significant"]]
axes[1].hlines(yy, ac["ci_low"], ac["ci_high"], color=cols, lw=2.5); axes[1].scatter(ac["diff"], yy, color=cols, zorder=3)
axes[1].axvline(0, color="black"); axes[1].set_yticks(yy); axes[1].set_yticklabels(ac["experiment"])
axes[1].set_title("Hiệu BACC so với chỉ dùng ảnh (đỏ = có ý nghĩa, Holm)")
fig.tight_layout(); save_fig(fig, "fig09_ablation_inputs.png")
print("CELL 22 hoàn thành.")

# %% CELL-NB 29
# ============================================================
# CELL 23: HUẤN LUYỆN MÔ HÌNH CUỐI + XUẤT ONNX CHO MÔ HÌNH ĐƯỢC CHỌN
# - Mô hình cuối: huấn luyện lại trên 100% dữ liệu với số epoch = trung vị
#   của best_epoch qua 5 fold (không còn tập validation để early stopping).
#   Số liệu hiệu năng báo cáo vẫn là số OOF của cross-validation.
# - Tham số chuẩn hóa (tuổi, màu) fit trên toàn bộ dữ liệu, lưu để web app dùng.
# - Xuất ONNX (batch động), kiểm tra khớp PyTorch, đo độ trễ ONNX Runtime.
# ============================================================

import hashlib, shutil
import onnx, onnxruntime as ort

FINAL_EXPERIMENT = SELECTION_EXPERIMENT
FINAL_DIR = E_DIR / "final"; FINAL_DIR.mkdir(parents=True, exist_ok=True)
final_ckpt = FINAL_DIR / f"final_{SELECTED_BACKBONE}_{FINAL_EXPERIMENT}.pth"
final_params_path = FINAL_DIR / "tabular_params.json"

best_epochs = [json.load(open(R_DIR / "runs" / run_name(SELECTED_BACKBONE, FINAL_EXPERIMENT, f) / "done.json"))["best_epoch"] for f in ALL_FOLDS]
FINAL_EPOCHS = int(max(1, np.median(best_epochs)))
print(f"best_epoch qua 5 fold: {best_epochs} -> huấn luyện mô hình cuối {FINAL_EPOCHS} epoch")

all_mask = np.ones(N, dtype=bool)
FINAL_PARAMS = fit_tabular_params(all_mask)
meta_all, color_all = apply_tabular_params(FINAL_PARAMS)
FINAL_META_T = torch.from_numpy(meta_all).to(DEVICE)
FINAL_COLOR_T = torch.from_numpy(color_all).to(DEVICE)

def train_final_model():
    set_seed(SEED + 999)
    rng = np.random.default_rng(SEED + 999)
    counts = np.bincount(Y, minlength=NUM_CLASSES)
    cw = torch.tensor(N / (NUM_CLASSES * counts), dtype=torch.float32, device=DEVICE)
    model = build_model(SELECTED_BACKBONE, FINAL_EXPERIMENT)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
    crit = nn.CrossEntropyLoss(weight=cw)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(1, FINAL_EPOCHS + 1):
        model.train(); perm = rng.permutation(N); t0 = time.time(); tot = 0.0; seen = 0
        for i in range(0, N, TRAIN_CFG["batch_size"]):
            b_np = perm[i:i + TRAIN_CFG["batch_size"]]
            if len(b_np) < 2: continue
            b = torch.from_numpy(b_np).to(DEVICE)
            x = to_input(IMG_T[b], augment=True, rot_deg=TRAIN_CFG["rotation_deg"])
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x, FINAL_META_T[b], FINAL_COLOR_T[b]), Y_T[b])
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(b_np); seen += len(b_np)
        print(f"  [final] epoch {epoch}/{FINAL_EPOCHS} loss {tot/seen:.4f} ({time.time()-t0:.0f}s)")
    return model

if final_ckpt.exists():
    FINAL_MODEL = build_model(SELECTED_BACKBONE, FINAL_EXPERIMENT, pretrained=False)
    FINAL_MODEL.load_state_dict(torch.load(final_ckpt, map_location=DEVICE, weights_only=False)["model_state_dict"])
    print("Đã nạp mô hình cuối:", final_ckpt.name)
else:
    FINAL_MODEL = train_final_model()
    _atomic_save({"model_state_dict": FINAL_MODEL.state_dict(), "backbone": SELECTED_BACKBONE,
                  "experiment": FINAL_EXPERIMENT, "epochs": FINAL_EPOCHS, "class_names": CLASS_NAMES}, final_ckpt)
    json.dump(FINAL_PARAMS, open(final_params_path, "w"))
    print("Đã lưu:", final_ckpt)
FINAL_MODEL.eval()

# ------------------------------------------------------------
# XUẤT ONNX
# ------------------------------------------------------------
onnx_path = FINAL_DIR / "model.onnx"
model_cpu = copy.deepcopy(FINAL_MODEL).cpu().eval()
dummy = (torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE), torch.randn(2, NUM_METADATA_FEATURES), torch.randn(2, len(COLOR_COLUMNS)))
export_kwargs = dict(
    input_names=["image", "metadata", "color"], output_names=["logits"],
    dynamic_axes={"image": {0: "batch"}, "metadata": {0: "batch"}, "color": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)
try:
    torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
except TypeError:                                   # bản torch cũ chưa có tham số dynamo
    torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

onnx_model = onnx.load(str(onnx_path))
onnx.checker.check_model(onnx_model)
print(f"ONNX hợp lệ. Kích thước: {onnx_path.stat().st_size/1e6:.1f} MB | opset {onnx_model.opset_import[0].version}")

# ------------------------------------------------------------
# KIỂM TRA KHỚP PYTORCH <-> ONNX RUNTIME
# ------------------------------------------------------------
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
rng_v = np.random.default_rng(SEED)
vidx = rng_v.choice(N, size=min(64, N), replace=False)
x_np = to_input(IMG_T[torch.from_numpy(vidx).to(DEVICE)]).cpu().numpy()
m_np, c_np = meta_all[vidx], color_all[vidx]
with torch.no_grad():
    ref = model_cpu(torch.from_numpy(x_np), torch.from_numpy(m_np), torch.from_numpy(c_np)).numpy()
out = sess.run(["logits"], {"image": x_np, "metadata": m_np, "color": c_np})[0]
max_abs = float(np.abs(ref - out).max()); agree = float((ref.argmax(1) == out.argmax(1)).mean())
out1 = sess.run(["logits"], {"image": x_np[:1], "metadata": m_np[:1], "color": c_np[:1]})[0]   # batch động
max_abs_b1 = float(np.abs(ref[:1] - out1).max())
print(f"Sai khác logits lớn nhất PyTorch vs ONNX: {max_abs:.2e} (batch 1: {max_abs_b1:.2e}) | trùng nhãn: {agree*100:.1f}%")
assert max_abs < 1e-2 and agree >= 0.98, "ONNX không khớp PyTorch."

lat = []
for _ in range(10): sess.run(["logits"], {"image": x_np[:1], "metadata": m_np[:1], "color": c_np[:1]})
for _ in range(60):
    t0 = time.perf_counter(); sess.run(["logits"], {"image": x_np[:1], "metadata": m_np[:1], "color": c_np[:1]})
    lat.append((time.perf_counter() - t0) * 1000)
onnx_report = dict(path=str(onnx_path), size_mb=onnx_path.stat().st_size / 1e6, max_abs_diff=max_abs,
                   argmax_agreement=agree, latency_ort_cpu_ms_p50=float(np.percentile(lat, 50)),
                   latency_ort_cpu_ms_p95=float(np.percentile(lat, 95)), n_compared=int(len(vidx)),
                   backbone=SELECTED_BACKBONE, experiment=FINAL_EXPERIMENT, final_epochs=FINAL_EPOCHS)
json.dump(onnx_report, open(E_DIR / "onnx_report.json", "w"), indent=2)
print(f"Độ trễ ONNX Runtime CPU (batch 1): p50 {onnx_report['latency_ort_cpu_ms_p50']:.1f} ms | p95 {onnx_report['latency_ort_cpu_ms_p95']:.1f} ms")

# ------------------------------------------------------------
# NGƯỠNG CHẤT LƯỢNG ẢNH (độ mờ, độ sáng) suy ra từ phân phối dữ liệu huấn luyện
# ------------------------------------------------------------
QUALITY_THRESHOLDS = dict(
    blur_min=float(np.percentile(run_df["blur_var"], 2)),
    brightness_min=float(max(np.percentile(run_df["brightness"], 1), 20.0)),
    brightness_max=float(min(np.percentile(run_df["brightness"], 99), 245.0)),
    rule="blur_min = phân vị 2% của phương sai Laplacian; sáng/tối = phân vị 1%/99% của độ sáng trung bình (có chặn 20..245)",
)
print("Ngưỡng chất lượng ảnh:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in QUALITY_THRESHOLDS.items() if k != "rule"})

# ------------------------------------------------------------
# GÓI MÔ HÌNH CHO WEB APP
# ------------------------------------------------------------
model_dir = WEBAPP_DIR / "app" / "model"; model_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(onnx_path, model_dir / "model.onnx")
onnx_sha = hashlib.sha256(open(onnx_path, "rb").read()).hexdigest()
sel_row = summary_df.loc[SELECTED_BACKBONE]
model_card = dict(
    model_version=f"{SELECTED_BACKBONE}-{FINAL_EXPERIMENT}-{onnx_sha[:8]}",
    backbone=SELECTED_BACKBONE, experiment=FINAL_EXPERIMENT, run_mode=RUN_MODE,
    dataset_version=json.load(open(REPRO_DIR / "data_version.json"))["dataset_version"],
    onnx_sha256=onnx_sha, class_names=CLASS_NAMES, image_size=IMAGE_SIZE,
    imagenet_mean=list(IMAGENET_MEAN), imagenet_std=list(IMAGENET_STD),
    metadata_columns=METADATA_COLUMNS, tabular_params=FINAL_PARAMS,
    quality_thresholds=QUALITY_THRESHOLDS,
    cv_performance=dict(bacc=float(sel_row["bacc"]), bacc_ci95=[float(sel_row["bacc_ci_low"]), float(sel_row["bacc_ci_high"])],
                        macro_f1=float(sel_row["macro_f1"]), n_boot=N_BOOT, scheme="5-fold StratifiedGroupKFold (OOF)"),
    selection_reason=reason,
    disclaimer="Nguyên mẫu nghiên cứu. KHÔNG phải thiết bị y tế, không thay thế chẩn đoán của bác sĩ.",
)
json.dump(model_card, open(model_dir / "model_card.json", "w"), indent=2, ensure_ascii=False)
json.dump(model_card, open(E_DIR / "model_card.json", "w"), indent=2, ensure_ascii=False)
print("Đã đóng gói:", model_dir)
print("CELL 23 hoàn thành.")

# %% CELL-NB 31
# ============================================================
# CELL 24: XAI - GRAD-CAM (TẦNG TÍCH CHẬP CUỐI) + ĐƯỜNG XÓA DẦN (DELETION)
#
# * Mẫu: ~200 ảnh (29 ảnh/lớp x 7 lớp), lấy từ dự đoán OOF -> mỗi ảnh được
#   giải thích bằng mô hình fold CHƯA TỪNG thấy ảnh đó (không rò rỉ).
# * Grad-CAM: feature map của tầng cuối của backbone (forward_features),
#   trọng số kênh = trung bình gradient của logit lớp được dự đoán.
# * Đường xóa dần: xóa dần các điểm ảnh theo thứ tự Grad-CAM giảm dần
#   (thay bằng màu trung bình ImageNet) và theo dõi xác suất lớp dự đoán;
#   AUC (diện tích dưới đường) càng THẤP -> bản đồ càng chỉ đúng vùng quan trọng.
# * Đối chứng: che NGẪU NHIÊN (nhiều hoán vị, lấy trung bình) với cùng quy trình.
#   Chỉ thay đổi ẢNH; metadata/màu giữ nguyên.
# ============================================================

import scipy.stats as st
from skimage.metrics import structural_similarity as ssim_fn

XAI_BACKBONE = SELECTED_BACKBONE
XAI_EXPERIMENT = SELECTION_EXPERIMENT
N_STEPS = 21
FRACTIONS = np.linspace(0.0, 1.0, N_STEPS)
N_RAND_ORDERS = 3 if RUN_MODE == "smoke" else 10
S = IMAGE_SIZE

# ---------- 1. chọn mẫu phân tầng theo lớp ----------
sel_logits = oof[XAI_BACKBONE][0]
sel_probs = torch.softmax(torch.from_numpy(sel_logits), 1).numpy()
sel_pred = sel_logits.argmax(1)

rng_x = np.random.default_rng(SEED)
xai_idx = []
for c in range(C):
    cand = np.where(Y == c)[0]
    xai_idx += rng_x.choice(cand, size=min(MODE["n_xai_per_class"], len(cand)), replace=False).tolist()
xai_idx = np.array(sorted(xai_idx))
print(f"Mẫu XAI: {len(xai_idx)} ảnh | theo lớp:",
      dict(zip(CLASS_NAMES, np.bincount(Y[xai_idx], minlength=C).tolist())))
print(f"Dự đoán đúng trong mẫu: {(sel_pred[xai_idx] == Y[xai_idx]).mean()*100:.1f}%")

# ---------- 2. Grad-CAM ----------
def load_fold_model(backbone, experiment, fold):
    ck = torch.load(CK_DIR / run_name(backbone, experiment, fold) / "best.pth", map_location=DEVICE, weights_only=False)
    m = build_model(backbone, experiment, pretrained=False)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m

def gradcam_batch(model, idx, meta_t, color_t, targets):
    """Trả về (CAM chuẩn hóa 0-1 kích thước SxS, logits). idx: mảng chỉ số ảnh."""
    model.eval()
    b = torch.from_numpy(np.asarray(idx)).to(DEVICE)
    x = to_input(IMG_T[b])
    tgt = torch.as_tensor(targets, device=DEVICE).long()
    with torch.enable_grad():
        fmap = model.encode_image(x)
        fmap.retain_grad()
        logits = model.classify_features(fmap, meta_t[b], color_t[b])
        score = logits.gather(1, tgt[:, None]).sum()
        model.zero_grad(set_to_none=True)
        score.backward()
    w = fmap.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=(S, S), mode="bilinear", align_corners=False)[:, 0]
    mn = cam.flatten(1).min(1)[0].view(-1, 1, 1); mx = cam.flatten(1).max(1)[0].view(-1, 1, 1)
    cam = (cam - mn) / (mx - mn + 1e-8)
    return cam, logits.detach()

# ---------- 3. đường xóa dần ----------
@torch.no_grad()
def deletion_probs(model, x1, meta1, color1, rank, target):
    """x1: (1,3,S,S) đã chuẩn hóa; rank: (S*S,) thứ hạng xóa của từng điểm ảnh (0 = xóa đầu tiên)."""
    thr = torch.as_tensor(FRACTIONS * rank.numel(), device=x1.device)
    masks = (rank[None, :] < thr[:, None]).view(N_STEPS, 1, S, S)
    xb = torch.where(masks, torch.zeros_like(x1), x1.expand(N_STEPS, -1, -1, -1))   # 0 = màu trung bình ImageNet
    lg = model(xb, meta1.expand(N_STEPS, -1), color1.expand(N_STEPS, -1))
    return torch.softmax(lg.float(), 1)[:, target].cpu().numpy()

def ranks_from_cam(cam, gen):
    flat = cam.flatten() + 1e-6 * torch.rand(cam.numel(), generator=gen, device="cpu").to(cam.device)   # phá hòa
    order = torch.argsort(flat, descending=True)
    rank = torch.empty_like(order); rank[order] = torch.arange(order.numel(), device=order.device)
    return rank

CAMS = {}                      # idx ảnh -> CAM (S,S) float16
rows, curves_cam, curves_rand = [], [], []
t_start = time.time()
for fold in ALL_FOLDS:
    f_idx = xai_idx[run_df["val_fold"].to_numpy()[xai_idx] == fold]
    if len(f_idx) == 0: continue
    model = load_fold_model(XAI_BACKBONE, XAI_EXPERIMENT, fold)
    meta_t, color_t, _ = fold_tabular(fold)
    for i in range(0, len(f_idx), 16):
        chunk = f_idx[i:i + 16]
        tg = sel_pred[chunk]
        cams, _ = gradcam_batch(model, chunk, meta_t, color_t, tg)
        for j, ii in enumerate(chunk):
            CAMS[int(ii)] = cams[j].cpu().numpy().astype(np.float16)
            gen = torch.Generator().manual_seed(SEED + int(ii))
            x1 = to_input(IMG_T[ii:ii + 1])
            m1, c1 = meta_t[ii:ii + 1], color_t[ii:ii + 1]
            p_cam = deletion_probs(model, x1, m1, c1, ranks_from_cam(cams[j].float(), gen), int(tg[j]))
            p_rnd = np.stack([
                deletion_probs(model, x1, m1, c1, torch.randperm(S * S, generator=gen).to(DEVICE), int(tg[j]))
                for _ in range(N_RAND_ORDERS)])
            auc_cam = float(np.trapezoid(p_cam, FRACTIONS)) if hasattr(np, "trapezoid") else float(np.trapz(p_cam, FRACTIONS))
            aucs_r = [float(np.trapezoid(p, FRACTIONS)) if hasattr(np, "trapezoid") else float(np.trapz(p, FRACTIONS)) for p in p_rnd]
            curves_cam.append(p_cam); curves_rand.append(p_rnd.mean(0))
            rows.append(dict(idx=int(ii), image_id=run_df.loc[ii, "image_id"], dx=run_df.loc[ii, "dx"], fold=fold,
                             pred=CLASS_NAMES[tg[j]], correct=bool(tg[j] == Y[ii]), p0=float(p_cam[0]),
                             p_end_cam=float(p_cam[-1]), auc_cam=auc_cam, auc_random=float(np.mean(aucs_r)),
                             auc_random_sd=float(np.std(aucs_r))))
    del model; gc.collect()
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    print(f"  fold {fold}: xong {len(f_idx)} ảnh ({time.time()-t_start:.0f}s)")

xai_df = pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)
order_pos = np.argsort([r["idx"] for r in rows])
curves_cam = np.array(curves_cam)[order_pos]; curves_rand = np.array(curves_rand)[order_pos]
xai_df["auc_diff"] = xai_df["auc_cam"] - xai_df["auc_random"]
xai_df["auc_cam_norm"] = xai_df["auc_cam"] / xai_df["p0"].clip(lower=1e-6)
xai_df["auc_random_norm"] = xai_df["auc_random"] / xai_df["p0"].clip(lower=1e-6)

# ---------- 4. thống kê ----------
def boot_mean_ci(x, B=2000, seed=BOOT_SEED):
    r = np.random.default_rng(seed)
    means = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return pct_ci(means)

d = xai_df["auc_diff"].to_numpy()
ci_lo, ci_hi = boot_mean_ci(d)
w_stat, w_p = st.wilcoxon(xai_df["auc_cam"], xai_df["auc_random"], alternative="less")
xai_summary = dict(
    n_images=int(len(xai_df)), n_random_orders=N_RAND_ORDERS,
    auc_gradcam_mean=float(xai_df["auc_cam"].mean()), auc_random_mean=float(xai_df["auc_random"].mean()),
    auc_diff_mean=float(d.mean()), auc_diff_ci95=[ci_lo, ci_hi],
    frac_images_cam_better=float((d < 0).mean()), wilcoxon_p_one_sided=float(w_p),
)
by_class = xai_df.groupby("dx").agg(n=("idx", "count"), auc_cam=("auc_cam", "mean"), auc_random=("auc_random", "mean"),
                                    frac_cam_better=("auc_diff", lambda s: float((s < 0).mean()))).reindex(CLASS_NAMES)
by_correct = xai_df.groupby("correct").agg(n=("idx", "count"), auc_cam=("auc_cam", "mean"), auc_random=("auc_random", "mean"))

print("\n=== ĐƯỜNG XÓA DẦN (AUC thấp hơn = tốt hơn) ===")
print(f"AUC Grad-CAM : {xai_summary['auc_gradcam_mean']:.4f}")
print(f"AUC ngẫu nhiên: {xai_summary['auc_random_mean']:.4f}")
print(f"Hiệu (CAM - ngẫu nhiên): {d.mean():.4f}  95% CI [{ci_lo:.4f}, {ci_hi:.4f}] | "
      f"CAM tốt hơn ở {xai_summary['frac_images_cam_better']*100:.1f}% ảnh | Wilcoxon một phía p = {w_p:.2e}")
print("\nTheo lớp:"); print(by_class.round(4).to_string())
print("\nTheo đúng/sai:"); print(by_correct.round(4).to_string())

xai_df.to_csv(R_DIR / "xai_deletion_per_image.csv", index=False)
by_class.to_csv(R_DIR / "xai_deletion_by_class.csv")
json.dump(xai_summary, open(R_DIR / "xai_deletion_summary.json", "w"), indent=2)
np.savez_compressed(X_DIR / "deletion_curves.npz", fractions=FRACTIONS, idx=xai_df["idx"].to_numpy(),
                    curves_cam=curves_cam, curves_random=curves_rand)
np.savez_compressed(X_DIR / "gradcam_maps_fp16.npz", **{str(k): v for k, v in CAMS.items()})
print("\nCELL 24 hoàn thành.")

# %% CELL-NB 32
# ============================================================
# CELL 25: KIỂM TRA XÁO TRỘN TRỌNG SỐ (model randomization sanity check)
# Nếu Grad-CAM thật sự phản ánh những gì mô hình đã học, bản đồ phải THAY
# ĐỔI mạnh khi trọng số bị xáo trộn dần từ đầu phân loại xuống các tầng
# dưới (cascading randomization, Adebayo et al. 2018).
# Đo: tương quan hạng Spearman và SSIM giữa bản đồ gốc và bản đồ sau xáo trộn.
# ============================================================

N_RAND_PER_CLASS = max(1, MODE["n_random_check"] // C)
chk = (xai_df.groupby("dx", group_keys=False).head(N_RAND_PER_CLASS))
chk_idx = chk["idx"].to_numpy()
print(f"Kiểm tra xáo trộn trên {len(chk_idx)} ảnh ({N_RAND_PER_CLASS}/lớp); "
      f"ảnh có Grad-CAM gốc hằng số bị loại khỏi phép đo.")

LEVELS = [("gốc", 0.0, False), ("đầu phân loại", 0.0, True), ("+25% backbone", 0.25, True),
          ("+50% backbone", 0.5, True), ("+75% backbone", 0.75, True), ("toàn bộ", 1.0, True)]

def reset_module(mod):
    for m in mod.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()

def randomize_model(model, frac, head):
    if head:
        for name in ["classifier", "metadata_branch", "color_branch"]:
            mod = getattr(model, name, None)
            if mod is not None: reset_module(mod)
    if frac > 0:
        mods = [m for m in model.backbone.modules()
                if hasattr(m, "reset_parameters") and any(True for _ in m.parameters(recurse=False))]
        k = int(math.ceil(frac * len(mods)))
        for m in mods[-k:]:                       # từ tầng trên cùng xuống dưới
            m.reset_parameters()
    return model

def map_similarity(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    if a.std() < 1e-8:
        return float("nan"), float("nan")          # bản đồ gốc hằng số (ReLU = 0 toàn ảnh): loại khỏi phép đo
    if b.std() < 1e-8:
        rho = 0.0                                  # bản đồ sau xáo trộn hằng số = không còn thông tin
    else:
        rho = float(st.spearmanr(a, b)[0])
    s = float(ssim_fn(a.reshape(S, S), b.reshape(S, S), data_range=1.0))
    return rho, s

rand_rows = []
for fold in ALL_FOLDS:
    f_idx = chk_idx[run_df["val_fold"].to_numpy()[chk_idx] == fold]
    if len(f_idx) == 0: continue
    base_model = load_fold_model(XAI_BACKBONE, XAI_EXPERIMENT, fold)
    meta_t, color_t, _ = fold_tabular(fold)
    tg = sel_pred[f_idx]
    ref_maps = np.stack([CAMS[int(i)].astype(np.float32) for i in f_idx])
    for lvl_name, frac, head in LEVELS:
        torch.manual_seed(SEED + 7)
        m = copy.deepcopy(base_model)
        if lvl_name != "gốc": randomize_model(m, frac, head)
        m.eval()
        cams, _ = gradcam_batch(m, f_idx, meta_t, color_t, tg)
        cams = cams.cpu().numpy()
        for j, ii in enumerate(f_idx):
            rho, s = map_similarity(ref_maps[j], cams[j])
            rand_rows.append(dict(idx=int(ii), dx=run_df.loc[ii, "dx"], level=lvl_name, spearman=rho, ssim=s,
                                  constant_map=bool(cams[j].std() < 1e-8)))
        del m
    del base_model; gc.collect()
    if DEVICE.type == "cuda": torch.cuda.empty_cache()

rand_df = pd.DataFrame(rand_rows)
lvl_order = [l[0] for l in LEVELS]
agg = []
for lvl in lvl_order:
    sub = rand_df[rand_df.level == lvl]
    sub = sub.dropna(subset=["spearman"])
    row = dict(level=lvl, n=len(sub), constant_maps=int(sub.constant_map.sum()))
    for k in ["spearman", "ssim"]:
        lo, hi = boot_mean_ci(sub[k].to_numpy())
        row[k] = float(sub[k].mean()); row[f"{k}_ci_low"] = lo; row[f"{k}_ci_high"] = hi
    agg.append(row)
rand_agg = pd.DataFrame(agg).set_index("level")
rand_df.to_csv(R_DIR / "xai_randomization_per_image.csv", index=False)
rand_agg.to_csv(R_DIR / "xai_randomization_summary.csv")
print("\nĐộ tương đồng giữa Grad-CAM gốc và Grad-CAM sau khi xáo trộn trọng số (TB, 95% CI):")
print(rand_agg.round(3).to_string())

rho_first, rho_last = rand_agg.loc["gốc", "spearman"], rand_agg.loc["toàn bộ", "spearman"]
passed = (rho_last < 0.5) and (rand_agg.loc["toàn bộ", "spearman_ci_high"] < rand_agg.loc["đầu phân loại", "spearman_ci_low"] + 0.5)
print(f"\nSpearman: gốc {rho_first:.2f} -> xáo trộn toàn bộ {rho_last:.2f}.")
print("Tiêu chí tham khảo (rho sau xáo trộn toàn bộ < 0.5):", "ĐẠT" if rho_last < 0.5 else "KHÔNG ĐẠT",
      "- bản đồ " + ("phụ thuộc vào trọng số đã học." if rho_last < 0.5 else "vẫn giống bản gốc: cần thận trọng khi diễn giải."))
json.dump(dict(passed_reference_criterion=bool(rho_last < 0.5), spearman_full_randomization=float(rho_last),
               n_images=int(len(chk_idx))), open(R_DIR / "xai_randomization_verdict.json", "w"), indent=2)
print("CELL 25 hoàn thành.")

# %% CELL-NB 33
# ============================================================
# CELL 26: BIỂU ĐỒ XAI
# ============================================================
import cv2

def overlay(img_rgb, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (img_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)

# --- lưu overlay từng ảnh ---
for _, r in xai_df.iterrows():
    ii = int(r["idx"]); cam = CAMS[ii].astype(np.float32)
    big = cv2.resize(IMAGES[ii], (224, 224), interpolation=cv2.INTER_LINEAR)
    ov = overlay(big, cv2.resize(cam, (224, 224)))
    out = np.concatenate([big, ov], 1)
    cv2.imwrite(str(X_DIR / f"{r['dx']}_{r['image_id']}_pred-{r['pred']}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print("Đã lưu", len(xai_df), "ảnh overlay vào", X_DIR)

# --- 1. Gallery Grad-CAM: mỗi lớp 3 ví dụ (ưu tiên có cả đúng và sai) ---
PER = 3
fig, axes = plt.subplots(C, PER * 2, figsize=(2.0 * PER * 2, 2.1 * C))
for ci, cname in enumerate(CLASS_NAMES):
    sub = xai_df[xai_df.dx == cname]
    sub = pd.concat([sub[sub.correct].head(PER - 1), sub[~sub.correct].head(1)]).head(PER)
    if len(sub) < PER: sub = pd.concat([sub, xai_df[(xai_df.dx == cname) & ~xai_df.idx.isin(sub.idx)].head(PER - len(sub))])
    for k in range(PER):
        a1, a2 = axes[ci, 2 * k], axes[ci, 2 * k + 1]
        a1.axis("off"); a2.axis("off")
        if k < len(sub):
            r = sub.iloc[k]; ii = int(r["idx"])
            a1.imshow(IMAGES[ii]); a2.imshow(overlay(IMAGES[ii], CAMS[ii].astype(np.float32)))
            a2.set_title(f"→{r['pred']} {'✓' if r['correct'] else '✗'}", fontsize=8, color="green" if r["correct"] else "red")
        if k == 0: a1.set_title(f"{cname}", fontsize=9, loc="left", fontweight="bold")
fig.suptitle(f"Grad-CAM ({XAI_BACKBONE}, tầng tích chập cuối): ảnh gốc | overlay; nhãn = lớp dự đoán", y=1.0)
fig.tight_layout(); save_fig(fig, "fig10_gradcam_gallery.png")

# --- 2. Đường xóa dần: Grad-CAM vs ngẫu nhiên ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for lbl, curves, col in [("Grad-CAM (xóa vùng nóng trước)", curves_cam, "#c0392b"), ("Ngẫu nhiên", curves_rand, "#7f8c8d")]:
    mu = curves.mean(0); lo = np.percentile(curves, 2.5, 0); hi = np.percentile(curves, 97.5, 0)
    se = curves.std(0, ddof=1) / np.sqrt(len(curves))
    axes[0].plot(FRACTIONS * 100, mu, color=col, lw=2, label=lbl)
    axes[0].fill_between(FRACTIONS * 100, mu - 1.96 * se, mu + 1.96 * se, color=col, alpha=0.2)
axes[0].set_xlabel("% điểm ảnh bị xóa"); axes[0].set_ylabel("Xác suất lớp dự đoán")
axes[0].set_title(f"Đường xóa dần (TB ± 95% CI, n={len(xai_df)})\nAUC: CAM {xai_summary['auc_gradcam_mean']:.3f} vs ngẫu nhiên {xai_summary['auc_random_mean']:.3f}")
axes[0].legend()
long = pd.concat([xai_df[["dx", "auc_cam"]].rename(columns={"auc_cam": "auc"}).assign(cách="Grad-CAM"),
                  xai_df[["dx", "auc_random"]].rename(columns={"auc_random": "auc"}).assign(cách="Ngẫu nhiên")])
sns.boxplot(data=long, x="dx", y="auc", hue="cách", order=CLASS_NAMES, palette=["#c0392b", "#95a5a6"], ax=axes[1], fliersize=2)
axes[1].set_title("AUC đường xóa dần theo lớp (thấp hơn = tốt hơn)"); axes[1].set_xlabel("")
axes[2].scatter(xai_df["auc_random"], xai_df["auc_cam"], c=xai_df["correct"].map({True: "#27ae60", False: "#c0392b"}), s=18, alpha=0.8)
lim = [0, max(xai_df[["auc_random", "auc_cam"]].max()) * 1.05]
axes[2].plot(lim, lim, "k--", lw=1); axes[2].set_xlim(lim); axes[2].set_ylim(lim)
axes[2].set_xlabel("AUC ngẫu nhiên"); axes[2].set_ylabel("AUC Grad-CAM")
axes[2].set_title(f"Từng ảnh (dưới đường chéo = CAM tốt hơn)\nCAM tốt hơn: {xai_summary['frac_images_cam_better']*100:.0f}% ảnh | xanh=đúng, đỏ=sai")
fig.tight_layout(); save_fig(fig, "fig11_deletion_curves.png")

# --- 3. Kiểm tra xáo trộn trọng số ---
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(len(lvl_order))
for ax, k, ttl in zip(axes, ["spearman", "ssim"], ["Tương quan hạng Spearman với bản đồ gốc", "SSIM với bản đồ gốc"]):
    mu = rand_agg[k].to_numpy()
    ax.errorbar(x, mu, yerr=[mu - rand_agg[f"{k}_ci_low"].to_numpy(), rand_agg[f"{k}_ci_high"].to_numpy() - mu],
                marker="o", capsize=4, color="#2c3e50")
    ax.axhline(0, color="gray", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lvl_order, rotation=25)
    ax.set_title(ttl); ax.set_xlabel("Mức xáo trộn trọng số (từ trên xuống dưới)")
fig.tight_layout(); save_fig(fig, "fig12_weight_randomization.png")

# --- 4. Ví dụ trực quan chuỗi xáo trộn (1 ảnh/lớp, fold của ảnh) ---
demo = xai_df.groupby("dx").head(1).head(4)
fig, axes = plt.subplots(len(demo), len(LEVELS), figsize=(2.0 * len(LEVELS), 2.1 * len(demo)))
axes = np.atleast_2d(axes)
for r_i, (_, r) in enumerate(demo.iterrows()):
    ii = int(r["idx"]); fold = int(r["fold"])
    base_model = load_fold_model(XAI_BACKBONE, XAI_EXPERIMENT, fold)
    meta_t, color_t, _ = fold_tabular(fold)
    for c_i, (lvl_name, frac, head) in enumerate(LEVELS):
        torch.manual_seed(SEED + 7); m = copy.deepcopy(base_model)
        if lvl_name != "gốc": randomize_model(m, frac, head)
        cam, _ = gradcam_batch(m.eval(), [ii], meta_t, color_t, [CLASS_TO_IDX[r["pred"]]])
        axes[r_i, c_i].imshow(overlay(IMAGES[ii], cam[0].cpu().numpy())); axes[r_i, c_i].axis("off")
        if r_i == 0: axes[r_i, c_i].set_title(lvl_name, fontsize=8)
    axes[r_i, 0].text(-0.05, 0.5, r["dx"], transform=axes[r_i, 0].transAxes, rotation=90, va="center", ha="right")
    del base_model
fig.suptitle("Grad-CAM khi xáo trộn dần trọng số", y=1.0)
fig.tight_layout(); save_fig(fig, "fig13_randomization_examples.png")
print("CELL 26 hoàn thành.")

# %% CELL-NB 35
# ============================================================
# CELL 27: PHÂN TÍCH THEO NHÓM (MÀU DA, TUỔI, GIỚI TÍNH),
#          HIỆU CHỈNH XÁC SUẤT (CALIBRATION) VÀ PHÂN TÍCH HIỆU CHỈNH ĐA BIẾN
# Mô hình phân tích: mô hình được chọn, dự đoán OOF (không rò rỉ).
#  1) Bảng theo nhóm: n, BACC, độ nhạy melanoma, ECE + 95% CI bootstrap theo lesion.
#  2) Chênh lệch từng nhóm so với nhóm tham chiếu (nhóm lớn nhất) + Holm.
#  3) Hiệu chỉnh xác suất: nhiệt độ (temperature scaling), có/không hiệu chỉnh
#     lệch tiên nghiệm do dùng class weight; fit chéo theo fold để không rò rỉ.
#  4) Hồi quy logistic (cluster theo lesion): đúng/sai ~ lớp + tuổi + giới + màu da + vị trí,
#     để tách ảnh hưởng riêng của từng yếu tố khi các yếu tố đan xen nhau.
#  5) Lợi ích của metadata+màu so với chỉ ảnh theo từng nhóm (so sánh cặp).
# ============================================================

from scipy.optimize import minimize_scalar

AN_BACKBONE = SELECTED_BACKBONE
logits_main = oof[AN_BACKBONE][0].astype(np.float64)
pred_main = logits_main.argmax(1)
logits_img = load_oof(AN_BACKBONE, "image_only").astype(np.float64)
pred_img = logits_img.argmax(1)

an = run_df[["image_id", "lesion_id", "dx", "age", "sex", "localization", "ita", "skin_group", "age_group", "val_fold"]].copy()
an["y"], an["pred"] = Y, pred_main
an["correct"] = (an["y"] == an["pred"]).astype(int)

def softmax_np(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def ece_score(probs, y, n_bins=15):
    conf, pr = probs.max(1), probs.argmax(1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any(): e += m.mean() * abs((pr[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def nll_score(probs, y): return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())
def brier_score(probs, y): return float(((probs - np.eye(C)[y]) ** 2).sum(1).mean())

# ------------------------------------------------------------
# 1+2. BẢNG THEO NHÓM
# ------------------------------------------------------------
probs_raw = softmax_np(logits_main)

def group_stats(mask, seed):
    cdx, g = pd.factorize(run_df.loc[mask, "lesion_id"])
    conf = conf_by_group(Y[mask], pred_main[mask], cdx, len(g))
    Wg = make_boot_weights(len(g), N_BOOT, seed)
    bt = metrics_from_conf(Wg @ conf); pt = metrics_from_conf(conf.sum(0))
    return conf, bt, pt, len(g)

def subgroup_table(col, order):
    rows, boots = [], {}
    for k, gname in enumerate(order):
        mask = (run_df[col] == gname).to_numpy()
        if mask.sum() < 5: continue
        conf, bt, pt, ng = group_stats(mask, BOOT_SEED + 17 * k + 1)
        boots[gname] = bt
        r = dict(factor=col, group=gname, n=int(mask.sum()), n_lesions=ng,
                 n_classes=int((np.bincount(Y[mask], minlength=C) > 0).sum()),
                 n_mel=int((Y[mask] == MEL).sum()), ece=ece_score(probs_raw[mask], Y[mask]))
        for m_ in ["bacc", "accuracy", "mel_recall"]:
            lo, hi = pct_ci(bt[m_][~np.isnan(bt[m_])]) if (~np.isnan(bt[m_])).any() else (np.nan, np.nan)
            r[m_] = float(pt[m_][0]); r[f"{m_}_ci_low"] = lo; r[f"{m_}_ci_high"] = hi
        r["small_flag"] = bool(r["n"] < MIN_SUBGROUP_N or r["n_classes"] < C)
        rows.append(r)
    tab = pd.DataFrame(rows)
    # so với nhóm tham chiếu = nhóm lớn nhất
    if len(tab) > 1:
        ref = tab.loc[tab["n"].idxmax(), "group"]
        diffs = []
        for g in tab["group"]:
            if g == ref: diffs.append((np.nan,) * 4); continue
            t = paired_test(boots[g]["bacc"], boots[ref]["bacc"])
            diffs.append((t["diff"], t["ci_low"], t["ci_high"], t["p_value"]))
        tab[["diff_vs_ref", "diff_ci_low", "diff_ci_high", "p_value"]] = np.array(diffs)
        tab["ref_group"] = ref
        ok = tab["p_value"].notna() & ~tab["small_flag"]
        tab.loc[ok, "p_holm"] = holm_adjust(tab.loc[ok, "p_value"].to_numpy())
    return tab

SUB_SPECS = [("skin_group", SKIN_ORDER), ("age_group", AGE_ORDER), ("sex", SEX_ORDER)]
sub_tabs = {c: subgroup_table(c, o) for c, o in SUB_SPECS}
subgroup_df = pd.concat(sub_tabs.values(), ignore_index=True)
subgroup_df.to_csv(R_DIR / "subgroup_analysis.csv", index=False)
overall = metrics_from_conf(oof[AN_BACKBONE][2].sum(0))
print(f"TỔNG THỂ: BACC {overall['bacc'][0]:.3f} | độ nhạy mel {overall['mel_recall'][0]:.3f} | ECE {ece_score(probs_raw, Y):.3f}\n")
for c, t in sub_tabs.items():
    print(f"--- {c} (cờ small = n<{MIN_SUBGROUP_N} hoặc thiếu lớp: số liệu kém tin cậy) ---")
    cols = ["group", "n", "n_classes", "bacc", "bacc_ci_low", "bacc_ci_high", "mel_recall", "n_mel", "ece", "small_flag"]
    if "diff_vs_ref" in t: cols += ["diff_vs_ref", "p_holm"]
    print(t[cols].round(3).to_string(index=False)); print()

# ------------------------------------------------------------
# 3. HIỆU CHỈNH XÁC SUẤT (fit chéo theo fold)
# ------------------------------------------------------------
def fit_temperature(lg, y):
    f = lambda T: nll_score(softmax_np(lg / T), y)
    return float(minimize_scalar(f, bounds=(0.05, 10.0), method="bounded").x)

folds_arr = run_df["val_fold"].to_numpy()
cal = {"Chưa hiệu chỉnh": probs_raw.copy(), "Temperature": np.zeros_like(probs_raw), "Prior + Temperature": np.zeros_like(probs_raw)}
temps = {}
for f in ALL_FOLDS:
    tr, te = folds_arr != f, folds_arr == f
    T1 = fit_temperature(logits_main[tr], Y[tr])
    cal["Temperature"][te] = softmax_np(logits_main[te] / T1)
    # Huấn luyện bằng class weight ~ ép tiên nghiệm đều; đưa về tần suất tự nhiên rồi mới chỉnh nhiệt độ
    log_prior = np.log(np.bincount(Y[tr], minlength=C) / tr.sum())
    adj = logits_main + log_prior
    T2 = fit_temperature(adj[tr], Y[tr])
    cal["Prior + Temperature"][te] = softmax_np(adj[te] / T2)
    temps[f] = (T1, T2)

codes_g, G_all = group_codes(run_df["lesion_id"].to_numpy())
order_rows = np.argsort(codes_g); starts = np.searchsorted(codes_g[order_rows], np.arange(G_all + 1))
def boot_metric_ci(fn, probs, B=min(N_BOOT, 500)):
    vals = []
    for b in range(B):
        sel = np.repeat(np.arange(G_all), W[b].astype(int))
        rows = np.concatenate([order_rows[starts[g]:starts[g + 1]] for g in sel])
        vals.append(fn(probs[rows], Y[rows]))
    return pct_ci(vals)

cal_rows = []
for name, pr in cal.items():
    lo, hi = boot_metric_ci(ece_score, pr)
    cal_rows.append(dict(method=name, ece=ece_score(pr, Y), ece_ci_low=lo, ece_ci_high=hi,
                         nll=nll_score(pr, Y), brier=brier_score(pr, Y), accuracy=float((pr.argmax(1) == Y).mean())))
cal_df = pd.DataFrame(cal_rows).set_index("method")
cal_df.to_csv(R_DIR / "calibration_summary.csv")
print("HIỆU CHỈNH XÁC SUẤT (OOF; ECE 15 bin, 95% CI bootstrap theo lesion):")
print(cal_df.round(4).to_string())
print("Nhiệt độ T theo fold (Temperature, Prior+Temperature):", {f: tuple(round(x, 2) for x in t) for f, t in temps.items()})
print("LƯU Ý: hiệu chỉnh chỉ đổi XÁC SUẤT; nhãn dự đoán (argmax) dùng cho BACC giữ nguyên để tối ưu cân bằng giữa các lớp.")

best_cal = cal_df["ece"].idxmin()
ece_sub = []
for c, order in SUB_SPECS:
    for g in order:
        m = (run_df[c] == g).to_numpy()
        if m.sum() >= 20:
            ece_sub.append(dict(factor=c, group=g, n=int(m.sum()), ece_raw=ece_score(cal["Chưa hiệu chỉnh"][m], Y[m]),
                                ece_best=ece_score(cal[best_cal][m], Y[m])))
ece_sub = pd.DataFrame(ece_sub); ece_sub.to_csv(R_DIR / "calibration_by_subgroup.csv", index=False)

# ------------------------------------------------------------
# 4. HỒI QUY LOGISTIC ĐA BIẾN (cluster theo lesion)
# ------------------------------------------------------------
def safe_codes(series, prefix):
    cats = list(pd.unique(series)); m = {c: f"{prefix}{i}" for i, c in enumerate(cats)}
    return series.map(m), {v: k for k, v in m.items()}

reg = an.copy().reset_index(drop=True)
VAR_LABEL = {"dx": "Lớp", "age_group": "Tuổi", "sex": "Giới", "skin_group": "Màu da", "localization": "Vị trí"}
REF_LEVEL = {"dx": "nv"}
for v in ["age_group", "sex", "skin_group", "localization"]:
    REF_LEVEL[v] = reg[v].value_counts().index[0]          # tham chiếu = nhóm đông nhất
dummy_parts, term_info = [], {}
for v, ref in REF_LEVEL.items():
    d = pd.get_dummies(reg[v].astype(str), prefix=v, prefix_sep="=").astype(float)
    d = d.drop(columns=f"{v}={ref}")
    d = d.loc[:, d.sum() >= 20]                             # bỏ mức quá hiếm (<20 ảnh) để tránh tách hoàn toàn
    dummy_parts.append(d)
    for col in d.columns: term_info[col] = (v, col.split("=", 1)[1], ref)
Xd = pd.concat(dummy_parts, axis=1)
or_df = None
try:
    import statsmodels.api as sm
    fit = sm.Logit(reg["correct"].astype(float), sm.add_constant(Xd)).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": pd.factorize(reg["lesion_id"])[0]})
    ci = fit.conf_int()
    or_df = pd.DataFrame({"term": fit.params.index, "OR": np.exp(fit.params.values),
                          "ci_low": np.exp(ci[0].values), "ci_high": np.exp(ci[1].values), "p_value": fit.pvalues.values})
    or_df = or_df[or_df.term != "const"].copy()
    or_df["label"] = or_df["term"].map(lambda t: f"{VAR_LABEL[term_info[t][0]]}: {term_info[t][1]} (so với {term_info[t][2]})")
    or_df.to_csv(R_DIR / "adjusted_logistic_correct.csv", index=False)
    print(f"\nHỒI QUY LOGISTIC (đúng/sai), n={len(reg)}, cluster theo {reg['lesion_id'].nunique()} lesion. OR>1: nhiều khả năng đúng hơn.")
    print(or_df[~or_df.label.str.startswith(("Lớp", "Vị trí"))][["label", "OR", "ci_low", "ci_high", "p_value"]].round(3).to_string(index=False))
except Exception as e:
    print("Không khớp được hồi quy logistic (thường do nhóm quá nhỏ/tách hoàn toàn):", repr(e)[:200])

# ------------------------------------------------------------
# 5. LỢI ÍCH CỦA metadata+màu SO VỚI CHỈ ẢNH, THEO NHÓM (so sánh cặp)
# ------------------------------------------------------------
gain_rows = []
for c, order in SUB_SPECS:
    for k, g in enumerate(order):
        m = (run_df[c] == g).to_numpy()
        if m.sum() < MIN_SUBGROUP_N: continue
        cdx, gg = pd.factorize(run_df.loc[m, "lesion_id"])
        Wg = make_boot_weights(len(gg), N_BOOT, BOOT_SEED + 101 + k)
        a = metrics_from_conf(Wg @ conf_by_group(Y[m], pred_main[m], cdx, len(gg)))["bacc"]
        b = metrics_from_conf(Wg @ conf_by_group(Y[m], pred_img[m], cdx, len(gg)))["bacc"]
        gain_rows.append(dict(factor=c, group=g, n=int(m.sum()), **paired_test(a, b)))
gain_df = pd.DataFrame(gain_rows)
if len(gain_df): gain_df.to_csv(R_DIR / "multimodal_gain_by_subgroup.csv", index=False)
print("\nLỢI ÍCH BACC của ảnh+metadata+màu so với chỉ ảnh, theo nhóm (nhóm n >= %d):" % MIN_SUBGROUP_N)
print(gain_df.round(3).to_string(index=False) if len(gain_df) else "Không có nhóm đủ lớn.")

# ------------------------------------------------------------
# BIỂU ĐỒ
# ------------------------------------------------------------
# a) mô tả dữ liệu
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
axes[0].hist(run_df["ita"].dropna(), bins=40, color="#8e6e53", edgecolor="white")
for v in [55, 41, 28]: axes[0].axvline(v, color="k", ls="--", lw=0.8)
axes[0].set_title("Phân bố ITA (màu da)"); axes[0].set_xlabel("ITA (độ)")
ct = pd.crosstab(run_df["skin_group"], run_df["dx"], normalize="index").reindex(index=[s for s in SKIN_ORDER if s in set(run_df.skin_group)], columns=CLASS_NAMES)
ct.plot(kind="barh", stacked=True, ax=axes[1], legend=False, colormap="tab10"); axes[1].set_title("Tỉ lệ lớp theo nhóm màu da"); axes[1].set_ylabel("")
sns.boxplot(data=run_df.dropna(subset=["age"]), x="dx", y="age", order=CLASS_NAMES, ax=axes[2], color="#a9cce3", fliersize=2)
axes[2].set_title("Tuổi theo lớp"); axes[2].set_xlabel("")
sx = pd.crosstab(run_df["dx"], run_df["sex"]).reindex(CLASS_NAMES)
sx.plot(kind="bar", ax=axes[3], color=["#e59866", "#5dade2", "#b2babb"][: sx.shape[1]]); axes[3].set_title("Giới tính theo lớp"); axes[3].set_xlabel("")
axes[3].tick_params(axis="x", rotation=0)
fig.tight_layout(); save_fig(fig, "fig14_subgroup_data_description.png")

# b) BACC và độ nhạy melanoma theo nhóm
for metric, ttl, fname in [("bacc", "BACC", "fig15_bacc_by_subgroup.png"), ("mel_recall", "Độ nhạy melanoma", "fig16_mel_sensitivity_by_subgroup.png")]:
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    for ax, (c, order) in zip(axes, SUB_SPECS):
        t = sub_tabs[c]; t = t[t["n"] >= 5].reset_index(drop=True)
        v = t[metric].to_numpy(); lo = v - t[f"{metric}_ci_low"].to_numpy(); hi = t[f"{metric}_ci_high"].to_numpy() - v
        bars = ax.bar(range(len(t)), v, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], capsize=4,
                      color=["#d5d8dc" if s else "#2e86c1" for s in t["small_flag"]], edgecolor="black")
        for i, (b, r) in enumerate(zip(bars, t.itertuples())):
            ax.text(i, 0.01, f"n={r.n}", ha="center", va="bottom", fontsize=7, rotation=90 if len(t) > 4 else 0)
        ax.axhline(overall[metric][0], color="#c0392b", ls="--", lw=1, label="Toàn bộ")
        ax.set_xticks(range(len(t))); ax.set_xticklabels(t["group"], rotation=25, ha="right", fontsize=8)
        ax.set_title(f"{ttl} theo {c}"); ax.set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    fig.suptitle("Xám = nhóm ít dữ liệu (n nhỏ hoặc thiếu lớp), kém tin cậy; thanh sai số = 95% CI bootstrap theo lesion", y=1.02, fontsize=9)
    fig.tight_layout(); save_fig(fig, fname)

# c) recall theo lớp x nhóm
fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
for ax, (c, order) in zip(axes, SUB_SPECS):
    rows_ = {}
    for g in order:
        m = (run_df[c] == g).to_numpy()
        if m.sum() >= 5:
            conf_g = conf_by_group(Y[m], pred_main[m], np.zeros(m.sum(), dtype=int), 1)
            rows_[f"{g} (n={m.sum()})"] = metrics_from_conf(conf_g.sum(0))["recall"][0]
    sns.heatmap(pd.DataFrame(rows_, index=CLASS_NAMES).T, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax, cbar=False, annot_kws={"fontsize": 7})
    ax.set_title(f"Recall theo lớp x {c}"); ax.grid(False)
fig.tight_layout(); save_fig(fig, "fig17_recall_class_by_subgroup.png")

# d) hiệu chỉnh xác suất
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for name, col in zip(cal, ["#7f8c8d", "#2980b9", "#c0392b"]):
    pr = cal[name]; conf_, hit = pr.max(1), (pr.argmax(1) == Y).astype(float)
    edges = np.linspace(0, 1, 11); b = np.minimum((conf_ * 10).astype(int), 9)
    xs = [conf_[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
    ys = [hit[b == k].mean() for k in range(10) if (b == k).sum() >= 5]
    axes[0].plot(xs, ys, marker="o", color=col, label=f"{name} (ECE {cal_df.loc[name,'ece']:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1); axes[0].set_xlabel("Độ tin cậy dự đoán"); axes[0].set_ylabel("Tỉ lệ đúng thực tế")
axes[0].set_title("Biểu đồ độ tin cậy (OOF)"); axes[0].legend(fontsize=8)
e = cal_df
axes[1].bar(range(len(e)), e["ece"], yerr=[e["ece"] - e["ece_ci_low"], e["ece_ci_high"] - e["ece"]], capsize=4, color=["#7f8c8d", "#2980b9", "#c0392b"])
axes[1].set_xticks(range(len(e))); axes[1].set_xticklabels(e.index, rotation=15); axes[1].set_title("ECE (thấp hơn = tốt hơn), 95% CI")
es = ece_sub.copy(); es["label"] = es["group"] + " (" + es["n"].astype(str) + ")"
xx = np.arange(len(es)); axes[2].bar(xx - 0.2, es["ece_raw"], 0.4, label="Chưa hiệu chỉnh", color="#7f8c8d")
axes[2].bar(xx + 0.2, es["ece_best"], 0.4, label=best_cal, color="#c0392b")
axes[2].set_xticks(xx); axes[2].set_xticklabels(es["label"], rotation=70, ha="right", fontsize=7); axes[2].set_title("ECE theo nhóm"); axes[2].legend(fontsize=8)
fig.tight_layout(); save_fig(fig, "fig18_calibration.png")

# e) OR hiệu chỉnh + lợi ích đa phương thức
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
if or_df is not None:
    o = or_df[or_df.label.str.startswith(("Màu da", "Tuổi", "Giới"))].reset_index(drop=True)
    if len(o):
        yy = np.arange(len(o)); col = ["#c0392b" if p < 0.05 else "#7f8c8d" for p in o["p_value"]]
        axes[0].hlines(yy, o["ci_low"], o["ci_high"], color=col, lw=2.5); axes[0].scatter(o["OR"], yy, color=col, zorder=3)
        axes[0].axvline(1, color="k"); axes[0].set_xscale("log"); axes[0].set_yticks(yy); axes[0].set_yticklabels(o["label"], fontsize=8)
        axes[0].set_title("OR hiệu chỉnh đa biến của việc dự đoán ĐÚNG (đỏ: p<0.05)")
if len(gain_df):
    gd = gain_df.reset_index(drop=True); yy = np.arange(len(gd))
    col = ["#c0392b" if (r.ci_low > 0 or r.ci_high < 0) else "#7f8c8d" for r in gd.itertuples()]
    axes[1].hlines(yy, gd["ci_low"], gd["ci_high"], color=col, lw=2.5); axes[1].scatter(gd["diff"], yy, color=col, zorder=3)
    axes[1].axvline(0, color="k"); axes[1].set_yticks(yy); axes[1].set_yticklabels([f"{r.group} (n={r.n})" for r in gd.itertuples()], fontsize=8)
    axes[1].set_title("Hiệu BACC: (ảnh+metadata+màu) - (chỉ ảnh), theo nhóm")
fig.tight_layout(); save_fig(fig, "fig19_adjusted_and_multimodal_gain.png")
print("CELL 27 hoàn thành.")

# %% CELL-NB 37
# ============================================================
# CELL 28: ỨNG DỤNG WEB (FastAPI + PostgreSQL + ONNX Runtime)
# Ghi mã nguồn vào WEBAPP_DIR. Tính năng:
#  - POST /predict : ảnh (+ tuổi, giới tính tùy chọn) -> lớp dự đoán, xác suất
#  - Kiểm tra chất lượng ảnh: độ MỜ (phương sai Laplacian) và độ SÁNG; ảnh
#    kém chất lượng bị từ chối (HTTP 422) trừ khi force=true
#  - Đo thời gian phản hồi từng bước (giải mã, chất lượng, tiền xử lý,
#    suy luận, ghi DB, tổng) + header X-Process-Time-ms + GET /stats (p50/p95/p99)
#  - PostgreSQL (SQLAlchemy) lưu lịch sử: KHÔNG lưu ảnh, chỉ lưu SHA-256 của ảnh
#  - Tiền xử lý dùng CHUNG ham_common.py với notebook huấn luyện
# ============================================================

import textwrap

APP_MAIN = r'''
"""Ứng dụng web phân loại tổn thương da (nguyên mẫu nghiên cứu)."""
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, Integer, String,
                        create_engine, desc, select)
from sqlalchemy.orm import declarative_base, sessionmaker

import ham_common

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql+psycopg2://ham:ham@localhost:5432/hamdb")
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "15"))

CARD = json.load(open(MODEL_DIR / "model_card.json", encoding="utf-8"))
CLASS_NAMES = CARD["class_names"]
SIZE = CARD["image_size"]
MEAN = np.array(CARD["imagenet_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array(CARD["imagenet_std"], dtype=np.float32).reshape(1, 3, 1, 1)
TP = CARD["tabular_params"]
COLOR_COLS = TP["color_columns"]
COLOR_MEAN = np.array(TP["color_mean"], dtype=np.float64)
COLOR_SCALE = np.array(TP["color_scale"], dtype=np.float64)
QTH = CARD["quality_thresholds"]

_opts = ort.SessionOptions()
_opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
SESSION = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), sess_options=_opts,
                               providers=["CPUExecutionProvider"])

Base = declarative_base()


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(36), index=True)
    created_at = Column(DateTime(timezone=True), index=True)
    status = Column(String(32))                  # ok | rejected_quality
    image_sha256 = Column(String(64), index=True)
    filename = Column(String(255))
    age = Column(Float, nullable=True)
    sex = Column(String(16), nullable=True)
    pred_class = Column(String(16), nullable=True)
    confidence = Column(Float, nullable=True)
    probabilities = Column(JSON, nullable=True)
    blur_var = Column(Float)
    brightness = Column(Float)
    quality_ok = Column(Boolean)
    quality_reasons = Column(JSON)
    inference_ms = Column(Float, nullable=True)
    total_ms = Column(Float)
    model_version = Column(String(80))


engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=5) \
    if not DATABASE_URL.startswith("sqlite") else create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine, expire_on_commit=False)
Base.metadata.create_all(engine)

app = FastAPI(title="HAM10000 skin lesion classifier (research prototype)", version=CARD["model_version"])

# warm-up: lần suy luận đầu của ONNX Runtime chậm hơn các lần sau
_w = (np.zeros((1, 3, SIZE, SIZE), np.float32), np.zeros((1, 5), np.float32), np.zeros((1, len(COLOR_COLS)), np.float32))
SESSION.run(["logits"], {"image": _w[0], "metadata": _w[1], "color": _w[2]})


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def build_tabular(age, sex):
    age_missing = 1.0 if age is None else 0.0
    age_v = TP["age_median"] if age is None else float(age)
    age_z = (age_v - TP["age_mean"]) / TP["age_scale"]
    sex = (sex or "unknown").lower()
    sex = {"m": "male", "f": "female"}.get(sex, sex)
    if sex not in ("male", "female"):
        sex = "unknown"
    meta = np.array([[age_z, age_missing, float(sex == "male"), float(sex == "female"), float(sex == "unknown")]], np.float32)
    return meta, sex


@app.get("/health")
def health():
    return {"status": "ok", "model_version": CARD["model_version"], "dataset_version": CARD["dataset_version"]}


@app.get("/model")
def model_info():
    return {k: CARD[k] for k in ["model_version", "backbone", "experiment", "dataset_version", "class_names",
                                  "quality_thresholds", "cv_performance", "disclaimer"]}


@app.post("/predict")
def predict(request: Request,
            file: UploadFile = File(...),
            age: float = Form(None),
            sex: str = Form(None),
            force: bool = Form(False)):
    t_start = time.perf_counter()
    request_id = str(uuid.uuid4())
    timing = {}

    raw = file.file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Ảnh vượt quá {MAX_UPLOAD_MB} MB")
    if age is not None and not (0 <= age <= 120):
        raise HTTPException(422, "Tuổi phải nằm trong khoảng 0-120")

    t0 = time.perf_counter()
    try:
        bgr = ham_common.decode_image_bytes(raw)
    except ValueError as e:
        raise HTTPException(400, str(e))
    bgr = ham_common.resize_bgr(bgr, SIZE)
    rgb = ham_common.bgr_to_rgb(bgr)
    timing["decode_resize_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    q = ham_common.quality_metrics(rgb)
    reasons = ham_common.check_quality(q, QTH)
    timing["quality_ms"] = (time.perf_counter() - t0) * 1000
    quality = {"blur_var": q["blur_var"], "brightness": q["brightness"], "ok": not reasons,
               "reasons": reasons, "thresholds": {k: QTH[k] for k in ("blur_min", "brightness_min", "brightness_max")}}

    sha = hashlib.sha256(raw).hexdigest()
    base_row = dict(request_id=request_id, created_at=datetime.now(timezone.utc), image_sha256=sha,
                    filename=(file.filename or "")[:255], age=age, sex=sex, blur_var=q["blur_var"],
                    brightness=q["brightness"], quality_ok=not reasons, quality_reasons=reasons,
                    model_version=CARD["model_version"])

    if reasons and not force:
        timing["total_ms"] = (time.perf_counter() - t_start) * 1000
        with Session() as s:
            s.add(Prediction(status="rejected_quality", total_ms=timing["total_ms"], **base_row))
            s.commit()
        raise HTTPException(422, detail={"message": "Ảnh không đạt yêu cầu chất lượng. Hãy chụp lại (rõ nét, đủ sáng) "
                                                    "hoặc gửi force=true để vẫn dự đoán.",
                                         "quality": quality, "request_id": request_id})

    t0 = time.perf_counter()
    x = (rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0 - MEAN) / STD
    feats = ham_common.color_features_from_bgr(bgr)
    color = ((np.array([feats[c] for c in COLOR_COLS]) - COLOR_MEAN) / COLOR_SCALE).astype(np.float32)[None]
    meta, sex_norm = build_tabular(age, sex)
    timing["preprocess_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    logits = SESSION.run(["logits"], {"image": x.astype(np.float32), "metadata": meta, "color": color})[0]
    timing["inference_ms"] = (time.perf_counter() - t0) * 1000
    probs = softmax(logits)[0]
    k = int(probs.argmax())
    result = {
        "request_id": request_id,
        "prediction": CLASS_NAMES[k],
        "confidence": float(probs[k]),
        "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
        "quality": quality,
        "model_version": CARD["model_version"],
        "disclaimer": CARD["disclaimer"],
    }

    t0 = time.perf_counter()
    timing["total_ms"] = (time.perf_counter() - t_start) * 1000
    with Session() as s:
        s.add(Prediction(status="ok", pred_class=CLASS_NAMES[k], confidence=float(probs[k]),
                         probabilities=result["probabilities"], inference_ms=timing["inference_ms"],
                         total_ms=timing["total_ms"], **base_row))
        s.commit()
    timing["db_ms"] = (time.perf_counter() - t0) * 1000
    timing["total_with_db_ms"] = (time.perf_counter() - t_start) * 1000
    result["timing_ms"] = {k_: round(v, 2) for k_, v in timing.items()}
    return result


@app.get("/history")
def history(limit: int = 20):
    with Session() as s:
        rows = s.execute(select(Prediction).order_by(desc(Prediction.id)).limit(min(limit, 200))).scalars().all()
    return [{"id": r.id, "created_at": r.created_at.isoformat(), "status": r.status, "pred_class": r.pred_class,
             "confidence": r.confidence, "quality_ok": r.quality_ok, "quality_reasons": r.quality_reasons,
             "total_ms": r.total_ms, "image_sha256": r.image_sha256[:12]} for r in rows]


@app.get("/stats")
def stats(last: int = 1000):
    with Session() as s:
        rows = s.execute(select(Prediction.status, Prediction.total_ms, Prediction.inference_ms)
                         .order_by(desc(Prediction.id)).limit(last)).all()
    tot = np.array([r.total_ms for r in rows if r.total_ms is not None])
    inf = np.array([r.inference_ms for r in rows if r.inference_ms is not None])
    pct = lambda a: {f"p{p}": round(float(np.percentile(a, p)), 2) for p in (50, 95, 99)} if len(a) else {}
    return {"n_requests": len(rows), "n_ok": sum(r.status == "ok" for r in rows),
            "n_rejected_quality": sum(r.status == "rejected_quality" for r in rows),
            "total_ms": pct(tot), "inference_ms": pct(inf)}


INDEX_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phân loại tổn thương da (nguyên mẫu nghiên cứu)</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem}
.warn{background:#fff3cd;border:1px solid #e0c36a;padding:.6rem .8rem;border-radius:6px}
label{display:block;margin:.6rem 0 .2rem}button{margin-top:1rem;padding:.5rem 1.2rem}
pre{background:#f4f4f4;padding:.8rem;overflow:auto;border-radius:6px}.bar{height:14px;background:#2e86c1;border-radius:3px}
td{padding:2px 8px}</style></head><body>
<h2>Phân loại tổn thương da (HAM10000)</h2>
<p class="warn">Nguyên mẫu nghiên cứu, <b>không phải thiết bị y tế</b>. Không dùng để chẩn đoán; hãy hỏi bác sĩ da liễu.</p>
<label>Ảnh dermoscopy</label><input type="file" id="f" accept="image/*">
<label>Tuổi (tùy chọn)</label><input type="number" id="age" min="0" max="120">
<label>Giới tính (tùy chọn)</label><select id="sex"><option value="">không rõ</option><option>male</option><option>female</option></select>
<label><input type="checkbox" id="force"> Vẫn dự đoán dù ảnh kém chất lượng (force)</label>
<button onclick="go()">Dự đoán</button><div id="out"></div>
<script>
async function go(){
  const f=document.getElementById('f').files[0]; if(!f){alert('Chọn ảnh');return}
  const fd=new FormData(); fd.append('file',f);
  const a=document.getElementById('age').value; if(a) fd.append('age',a);
  const s=document.getElementById('sex').value; if(s) fd.append('sex',s);
  fd.append('force',document.getElementById('force').checked);
  const t0=performance.now(); const r=await fetch('/predict',{method:'POST',body:fd}); const j=await r.json();
  const dt=(performance.now()-t0).toFixed(0); const out=document.getElementById('out');
  if(!r.ok){out.innerHTML='<h3>Bị từ chối ('+r.status+')</h3><pre>'+JSON.stringify(j.detail||j,null,2)+'</pre>';return}
  let rows=Object.entries(j.probabilities).sort((x,y)=>y[1]-x[1]).map(([k,v])=>'<tr><td>'+k+'</td><td style="width:260px"><div class="bar" style="width:'+(v*100)+'%"></div></td><td>'+(v*100).toFixed(1)+'%</td></tr>').join('');
  out.innerHTML='<h3>Kết quả: '+j.prediction+' ('+(j.confidence*100).toFixed(1)+'%)</h3><table>'+rows+'</table>'+
   '<p>Độ mờ (Laplacian var): '+j.quality.blur_var.toFixed(1)+' | độ sáng: '+j.quality.brightness.toFixed(1)+'</p>'+
   '<p>Thời gian: máy chủ '+j.timing_ms.total_ms+' ms (suy luận '+j.timing_ms.inference_ms+' ms), trình duyệt '+dt+' ms</p>';
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML
'''
(WEBAPP_DIR / "app" / "main.py").write_text(APP_MAIN.lstrip("\n"), encoding="utf-8")
(WEBAPP_DIR / "app" / "__init__.py").write_text("", encoding="utf-8")
(WEBAPP_DIR / "requirements.txt").write_text(
    "fastapi\nuvicorn\nsqlalchemy\npsycopg2-binary\npython-multipart\nonnxruntime\nopencv-python-headless\nnumpy\n", encoding="utf-8")
(WEBAPP_DIR / "Dockerfile").write_text(textwrap.dedent("""\
    FROM python:3.11-slim
    RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
    WORKDIR /srv
    COPY requirements.txt .
    RUN pip install --no-cache-dir -r requirements.txt
    COPY app ./app
    ENV PYTHONPATH=/srv/app
    CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
    """), encoding="utf-8")
(WEBAPP_DIR / "docker-compose.yml").write_text(textwrap.dedent("""\
    services:
      db:
        image: postgres:16
        environment: {POSTGRES_USER: ham, POSTGRES_PASSWORD: ham, POSTGRES_DB: hamdb}
        volumes: ["pgdata:/var/lib/postgresql/data"]
      web:
        build: .
        environment:
          DATABASE_URL: postgresql+psycopg2://ham:ham@db:5432/hamdb
        ports: ["8000:8000"]
        depends_on: [db]
    volumes: {pgdata: {}}
    """), encoding="utf-8")
(WEBAPP_DIR / "README.md").write_text(textwrap.dedent("""\
    # Ứng dụng web phân loại tổn thương da (nguyên mẫu nghiên cứu)
    Không phải thiết bị y tế.

    ## Chạy bằng Docker (PostgreSQL + FastAPI)
        docker compose up --build        # mở http://localhost:8000

    ## Chạy thủ công
        pip install -r requirements.txt
        export DATABASE_URL=postgresql+psycopg2://ham:ham@localhost:5432/hamdb
        uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000

    ## API
    - POST /predict  (form: file, age, sex, force)  - dự đoán + kiểm tra độ mờ/độ sáng + thời gian từng bước
    - GET  /stats    - p50/p95/p99 thời gian phản hồi từ CSDL
    - GET  /history, /health, /model
    Ảnh KHÔNG được lưu; CSDL chỉ lưu SHA-256 của ảnh, kết quả và thời gian.
    """), encoding="utf-8")
print("Đã ghi mã ứng dụng vào:", WEBAPP_DIR)
for p in sorted(WEBAPP_DIR.rglob("*")):
    if p.is_file() and "__pycache__" not in p.parts: print("  ", p.relative_to(WEBAPP_DIR), f"({p.stat().st_size/1e3:.1f} KB)")
print("CELL 28 hoàn thành.")

# %% CELL-NB 38
# ============================================================
# CELL 29: CHẠY THỬ ỨNG DỤNG WEB: PostgreSQL + FastAPI + KIỂM THỬ TỰ ĐỘNG
#  1) khởi động PostgreSQL (cài bằng apt trên Colab; nếu không được thì
#     dùng SQLite và CẢNH BÁO - thuyết minh yêu cầu PostgreSQL)
#  2) khởi động uvicorn
#  3) kiểm thử: (a) kết quả web == mô hình PyTorch trên cùng ảnh gốc,
#     (b) cổng chất lượng: ảnh mờ / tối / sáng bị từ chối, ảnh tốt qua,
#     (c) lỗi đầu vào, (d) đo thời gian phản hồi tuần tự và đồng thời
#  4) kiểm tra dữ liệu thực sự được ghi vào PostgreSQL
# ============================================================

import subprocess, sys, os, time, json, shutil, signal, textwrap
import httpx
from concurrent.futures import ThreadPoolExecutor
from sqlalchemy import create_engine, text

PORT = 8000
TARGET_P95_MS = 2000.0          # MỤC TIÊU độ trễ p95 (giả định, hãy sửa theo thuyết minh)
N_SEQ = 60 if RUN_MODE == "smoke" else 200
N_CONC, CONC_WORKERS = (80, 8) if RUN_MODE == "smoke" else (400, 8)
KEEP_SERVER_RUNNING = False     # True: giữ server chạy và hiển thị ứng dụng trong notebook

def setup_postgres():
    try:
        if os.name == "nt":
            # Windows: không tự cài PostgreSQL. Đặt biến môi trường DATABASE_URL nếu bạn đã có PostgreSQL.
            _u = os.environ.get("DATABASE_URL")
            if not _u:
                raise RuntimeError("Windows: chưa đặt DATABASE_URL, dùng SQLite")
            with create_engine(_u).connect() as c:
                c.execute(text("SELECT 1"))
            return _u
        if shutil.which("psql") is None:
            print("Đang cài PostgreSQL bằng apt (khoảng 1-2 phút)...")
            subprocess.run("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y postgresql postgresql-contrib",
                           shell=True, check=True, capture_output=True)
        subprocess.run("service postgresql start", shell=True, check=True, capture_output=True)
        time.sleep(4)
        script = textwrap.dedent("""\
            psql -tc "SELECT 1 FROM pg_roles WHERE rolname='ham'" | grep -q 1 || psql -c "CREATE USER ham WITH PASSWORD 'ham'"
            psql -tc "SELECT 1 FROM pg_database WHERE datname='hamdb'" | grep -q 1 || psql -c "CREATE DATABASE hamdb OWNER ham"
            """)
        Path("/tmp/pg_setup.sh").write_text(script); os.chmod("/tmp/pg_setup.sh", 0o755)
        subprocess.run('su postgres -c "bash /tmp/pg_setup.sh"', shell=True, check=True, capture_output=True)
        url = "postgresql+psycopg2://ham:ham@localhost:5432/hamdb"
        with create_engine(url).connect() as c:
            c.execute(text("SELECT 1"))
        return url
    except Exception as e:
        print("KHÔNG thiết lập được PostgreSQL:", repr(e)[:300])
        return None

DB_URL = setup_postgres()
if DB_URL is None:
    DB_URL = f"sqlite:///{WEBAPP_DIR / 'hamdb_fallback.sqlite'}"
    print("!!! DÙNG SQLITE THAY THẾ. Hãy chạy lại cell này sau khi cài được PostgreSQL.")
DB_BACKEND = "postgresql" if DB_URL.startswith("postgresql") else "sqlite"
print("Cơ sở dữ liệu:", DB_BACKEND)

# xóa dữ liệu thử cũ (nếu có)
eng = create_engine(DB_URL)
with eng.begin() as c:
    try: c.execute(text("DELETE FROM predictions"))
    except Exception: pass

# ---------- khởi động server ----------
APP_DIR = WEBAPP_DIR / "app"
log_f = open(WEBAPP_DIR / "server.log", "w")
env = dict(os.environ, DATABASE_URL=DB_URL, PYTHONPATH=str(APP_DIR))
server = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--app-dir", str(APP_DIR),
                           "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
                          env=env, stdout=log_f, stderr=subprocess.STDOUT)
BASE = f"http://127.0.0.1:{PORT}"
client = httpx.Client(base_url=BASE, timeout=60)
for _ in range(60):
    try:
        if client.get("/health").status_code == 200: break
    except Exception:
        time.sleep(1)
else:
    server.terminate(); print(open(WEBAPP_DIR / "server.log").read()[-3000:]); raise RuntimeError("Server không khởi động được.")
print("Server chạy:", client.get("/health").json())

test_report = {"db_backend": DB_BACKEND, "tests": {}}
def record(name, ok, detail=""):
    test_report["tests"][name] = {"passed": bool(ok), "detail": detail}
    print(("[ĐẠT]   " if ok else "[LỖI]   ") + name + (f" - {detail}" if detail else ""))

try:
    # ---------- (a) khớp với PyTorch trên ảnh gốc ----------
    rng_t = np.random.default_rng(SEED + 5)
    par_idx = rng_t.choice(N, size=min(20, N), replace=False)
    diffs, agree = [], []
    for ii in par_idx:
        row = run_df.loc[ii]
        data = open(row["image_path"], "rb").read()
        form = {"force": "true", "sex": row["sex"]}
        if not np.isnan(row["age"]): form["age"] = str(row["age"])
        r = client.post("/predict", files={"file": ("x.jpg", data, "image/jpeg")}, data=form)
        assert r.status_code == 200, r.text
        pw = np.array([r.json()["probabilities"][c] for c in CLASS_NAMES])
        with torch.no_grad():
            lg = FINAL_MODEL(to_input(IMG_T[ii:ii + 1]), FINAL_META_T[ii:ii + 1], FINAL_COLOR_T[ii:ii + 1]).float().cpu().numpy()
        pt = softmax_np(lg.astype(np.float64))[0]
        diffs.append(np.abs(pw - pt).max()); agree.append(pw.argmax() == pt.argmax())
    record("web khớp PyTorch (cùng ảnh gốc, tuổi, giới)", max(diffs) < 2e-3 and all(agree),
           f"sai khác xác suất lớn nhất {max(diffs):.2e}, trùng nhãn {np.mean(agree)*100:.0f}% ({len(par_idx)} ảnh)")

    # ---------- (b) cổng chất lượng ----------
    th = QUALITY_THRESHOLDS
    good = run_df[(run_df.blur_var > th["blur_min"] * 1.3) & run_df.brightness.between(th["brightness_min"] + 5, th["brightness_max"] - 5)]
    assert len(good) > 0, "Không có ảnh đạt chuẩn để thử."
    good_rows = good.sample(n=min(30, len(good)), random_state=SEED)
    src = cv2.imread(good_rows.iloc[0]["image_path"])
    enc = lambda im: cv2.imencode(".jpg", im)[1].tobytes()
    variants = {
        "ảnh tốt": (enc(src), None),
        "ảnh mờ": (enc(cv2.GaussianBlur(src, (0, 0), 12)), "anh_qua_mo"),
        "ảnh quá tối": (enc((src * 0.08).astype(np.uint8)), "anh_qua_toi"),
        "ảnh quá sáng": (enc(np.clip(src.astype(np.float32) * 0.15 + 225, 0, 255).astype(np.uint8)), "anh_qua_sang"),
    }
    for name, (data, want) in variants.items():
        r = client.post("/predict", files={"file": ("t.jpg", data, "image/jpeg")})
        if want is None:
            record(f"chất lượng: {name} được chấp nhận", r.status_code == 200 and r.json()["quality"]["ok"])
        else:
            det = r.json().get("detail", {}) if r.status_code == 422 else {}
            reasons = det.get("quality", {}).get("reasons", []) if isinstance(det, dict) else []
            record(f"chất lượng: {name} bị từ chối ({want})", r.status_code == 422 and want in reasons, f"HTTP {r.status_code}, lý do {reasons}")
    r = client.post("/predict", files={"file": ("t.jpg", variants["ảnh mờ"][0], "image/jpeg")}, data={"force": "true"})
    record("force=true vẫn dự đoán ảnh mờ", r.status_code == 200 and r.json()["quality"]["ok"] is False)

    # ---------- (c) lỗi đầu vào ----------
    r = client.post("/predict", files={"file": ("bad.jpg", b"khong phai anh", "image/jpeg")})
    record("file không phải ảnh -> 400", r.status_code == 400)
    r = client.post("/predict", files={"file": ("t.jpg", variants["ảnh tốt"][0], "image/jpeg")}, data={"age": "200"})
    record("tuổi ngoài 0-120 -> 422", r.status_code == 422)

    # ---------- (d) thời gian phản hồi ----------
    payloads = [open(p, "rb").read() for p in good_rows["image_path"]]
    for _ in range(5): client.post("/predict", files={"file": ("w.jpg", payloads[0], "image/jpeg")})   # khởi động nóng

    def one_call(k):
        t0 = time.perf_counter()
        r = httpx.post(f"{BASE}/predict", files={"file": ("a.jpg", payloads[k % len(payloads)], "image/jpeg")}, timeout=120)
        wall = (time.perf_counter() - t0) * 1000
        j = r.json()
        return dict(status=r.status_code, wall_ms=wall, **({f"srv_{k_}": v for k_, v in j.get("timing_ms", {}).items()}))

    seq = pd.DataFrame([one_call(k) for k in range(N_SEQ)])
    t0 = time.perf_counter()
    with ThreadPoolExecutor(CONC_WORKERS) as ex:
        conc = pd.DataFrame(list(ex.map(one_call, range(N_CONC))))
    conc_s = time.perf_counter() - t0

    def pcts(s): return {f"p{p}": float(np.percentile(s, p)) for p in (50, 95, 99)}
    lat = dict(sequential=dict(n=len(seq), wall=pcts(seq.wall_ms), server_total=pcts(seq.srv_total_with_db_ms), inference=pcts(seq.srv_inference_ms)),
               concurrent=dict(n=len(conc), workers=CONC_WORKERS, wall=pcts(conc.wall_ms), throughput_rps=len(conc) / conc_s))
    test_report["latency"] = lat; test_report["target_p95_ms"] = TARGET_P95_MS
    print(f"\nĐỘ TRỄ tuần tự   (n={len(seq)}): trình duyệt p50 {lat['sequential']['wall']['p50']:.0f} | p95 {lat['sequential']['wall']['p95']:.0f} | "
          f"p99 {lat['sequential']['wall']['p99']:.0f} ms; riêng suy luận p50 {lat['sequential']['inference']['p50']:.1f} ms")
    print(f"ĐỘ TRỄ đồng thời (n={len(conc)}, {CONC_WORKERS} luồng): p50 {lat['concurrent']['wall']['p50']:.0f} | p95 {lat['concurrent']['wall']['p95']:.0f} | "
          f"p99 {lat['concurrent']['wall']['p99']:.0f} ms | {lat['concurrent']['throughput_rps']:.1f} yêu cầu/giây")
    record(f"p95 tuần tự <= {TARGET_P95_MS:.0f} ms", lat["sequential"]["wall"]["p95"] <= TARGET_P95_MS)
    record(f"p95 đồng thời <= {TARGET_P95_MS:.0f} ms", lat["concurrent"]["wall"]["p95"] <= TARGET_P95_MS)
    record("mọi yêu cầu đo độ trễ trả về 200", bool((seq.status == 200).all() and (conc.status == 200).all()))

    # ---------- (e) dữ liệu trong CSDL ----------
    st_ = client.get("/stats").json(); hist = client.get("/history", params={"limit": 5}).json()
    with eng.connect() as c:
        n_db = c.execute(text("SELECT COUNT(*) FROM predictions")).scalar()
        n_ok = c.execute(text("SELECT COUNT(*) FROM predictions WHERE status='ok'")).scalar()
        n_rej = c.execute(text("SELECT COUNT(*) FROM predictions WHERE status='rejected_quality'")).scalar()
        ver = c.execute(text("SELECT version()")).scalar() if DB_BACKEND == "postgresql" else "sqlite"
    expected_ok = len(par_idx) + 1 + 1 + 5 + N_SEQ + N_CONC      # parity + ảnh tốt + force + warm-up + đo
    record("PostgreSQL ghi đủ dự đoán", DB_BACKEND == "postgresql" and n_ok == expected_ok and n_rej == 3,
           f"{DB_BACKEND}: tổng {n_db} dòng, ok {n_ok} (kỳ vọng {expected_ok}), bị từ chối chất lượng {n_rej} (kỳ vọng 3); {ver[:40]}")
    record("/stats và /history hoạt động", st_["n_requests"] > 0 and len(hist) == 5, str(st_["total_ms"]))
    test_report["stats_endpoint"] = st_

    # ---------- biểu đồ ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    axes[0].hist(seq.wall_ms, bins=30, alpha=0.7, label="tuần tự", color="#2e86c1")
    axes[0].hist(conc.wall_ms, bins=30, alpha=0.6, label=f"đồng thời ({CONC_WORKERS} luồng)", color="#e67e22")
    axes[0].axvline(TARGET_P95_MS, color="red", ls="--", label="mục tiêu p95"); axes[0].set_xlabel("ms"); axes[0].legend(fontsize=8)
    axes[0].set_title("Phân bố thời gian phản hồi (phía client)")
    parts = ["srv_decode_resize_ms", "srv_quality_ms", "srv_preprocess_ms", "srv_inference_ms", "srv_db_ms"]
    means = seq[parts].mean(); axes[1].barh([p.replace("srv_", "").replace("_ms", "") for p in parts], means.values, color="#5dade2")
    for i, v in enumerate(means.values): axes[1].text(v, i, f" {v:.1f}", va="center", fontsize=8)
    axes[1].set_title("Thời gian trung bình từng bước (ms)")
    axes[2].plot(seq.wall_ms.values, lw=0.8, label="client"); axes[2].plot(seq.srv_total_with_db_ms.values, lw=0.8, label="server (gồm DB)")
    axes[2].set_xlabel("yêu cầu"); axes[2].set_ylabel("ms"); axes[2].legend(); axes[2].set_title("Theo thứ tự yêu cầu")
    fig.tight_layout(); save_fig(fig, "fig20_webapp_latency.png")
finally:
    json.dump(test_report, open(E_DIR / "webapp_test_report.json", "w"), indent=2, ensure_ascii=False, default=float)
    n_fail = sum(not t["passed"] for t in test_report["tests"].values())
    print(f"\nTỔNG KẾT KIỂM THỬ WEB: {len(test_report['tests']) - n_fail}/{len(test_report['tests'])} đạt")
    if KEEP_SERVER_RUNNING:
        try:
            from google.colab import output
            output.serve_kernel_port_as_iframe(PORT, height=700)
        except Exception as e:
            print("Không mở được iframe:", e)
    else:
        server.send_signal(signal.SIGTERM)
        try: server.wait(timeout=10)
        except Exception: server.kill()
        log_f.close()
        print("Đã dừng server. Muốn dùng thử bằng tay: đặt KEEP_SERVER_RUNNING = True rồi chạy lại cell này.")
print("CELL 29 hoàn thành.")

# %% CELL-NB 40
# ============================================================
# CELL 30: TỔNG KẾT - ĐỐI CHIẾU VỚI THUYẾT MINH
# Kiểm tra bằng code: mỗi hạng mục có đủ sản phẩm (file) và đạt tiêu chí kỹ thuật.
# ============================================================

def exists(p): return Path(p).exists()
checks = []
def add(item, ok, detail): checks.append(dict(hạng_mục=item, đạt=bool(ok), chi_tiết=detail))

# 1. Bootstrap + so sánh cặp
add("1. Khoảng tin cậy 95% bootstrap", exists(R_DIR / "model_summary_bootstrap.csv") and N_BOOT >= (300 if RUN_MODE == "smoke" else 1000),
    f"B={N_BOOT}, bootstrap theo lesion_id; model_summary_bootstrap.csv, fig01")
add("1. So sánh cặp giữa các mô hình (Holm)", exists(R_DIR / "pairwise_comparisons.csv"),
    f"{len(pairs_df)//2} cặp; pairwise_comparisons.csv, fig02")
# 2. Quy tắc chọn mô hình
add("2. Quy tắc chọn mô hình bằng code", exists(R_DIR / "model_selection.json"), f"chọn {SELECTED_BACKBONE}: {reason}")
# 3. XAI
cls_cov = set(xai_df["dx"]); n_ov = len(list(X_DIR.glob("*.png")))
add("3. Grad-CAM tầng tích chập cuối, ~200 ảnh đủ 7 nhóm",
    cls_cov == set(CLASS_NAMES) and (len(xai_df) >= 195 or RUN_MODE == "smoke"),
    f"{len(xai_df)} ảnh, {len(cls_cov)}/7 lớp, {n_ov} ảnh overlay")
add("3. Đường xóa dần + AUC, so với che ngẫu nhiên", exists(R_DIR / "xai_deletion_summary.json"),
    f"AUC CAM {xai_summary['auc_gradcam_mean']:.3f} vs ngẫu nhiên {xai_summary['auc_random_mean']:.3f} (p={xai_summary['wilcoxon_p_one_sided']:.1e})")
add("3. Kiểm tra xáo trộn trọng số", exists(R_DIR / "xai_randomization_summary.csv"),
    f"Spearman gốc 1.00 -> xáo trộn toàn bộ {rho_last:.2f}")
# 4. ONNX
add("4. Xuất ONNX cho mô hình được chọn", exists(onnx_path) and onnx_report["max_abs_diff"] < 1e-2,
    f"{SELECTED_BACKBONE}, {onnx_report['size_mb']:.1f} MB, sai khác so với PyTorch {onnx_report['max_abs_diff']:.1e}, "
    f"p50 {onnx_report['latency_ort_cpu_ms_p50']:.1f} ms")
# 5. Web
wr = json.load(open(E_DIR / "webapp_test_report.json")) if exists(E_DIR / "webapp_test_report.json") else {"tests": {}, "db_backend": "?"}
add("5. Web: FastAPI + PostgreSQL", wr["db_backend"] == "postgresql" and len(wr["tests"]) > 0,
    f"CSDL: {wr['db_backend']}; mã nguồn: {WEBAPP_DIR}")
add("5. Web: kiểm tra độ mờ và độ sáng", all(v["passed"] for k, v in wr["tests"].items() if k.startswith("chất lượng")) and any(k.startswith("chất lượng") for k in wr["tests"]),
    f"ngưỡng {({k: round(v, 1) for k, v in QUALITY_THRESHOLDS.items() if k != 'rule'})}")
lat_ok = "latency" in wr
add("5. Web: đo thời gian phản hồi", lat_ok, (f"p95 tuần tự {wr['latency']['sequential']['wall']['p95']:.0f} ms, p95 đồng thời "
    f"{wr['latency']['concurrent']['wall']['p95']:.0f} ms (mục tiêu giả định {wr.get('target_p95_ms')} ms)") if lat_ok else "chưa chạy")
add("5. Web: tests tự động đều đạt", bool(wr["tests"]) and all(v["passed"] for v in wr["tests"].values()),
    f"{sum(v['passed'] for v in wr['tests'].values())}/{len(wr['tests'])} đạt")
# 6. Tái lập
dv = json.load(open(REPRO_DIR / "data_version.json"))
add("6. Ghi phiên bản dữ liệu", exists(REPRO_DIR / "data_version.json"), dv["dataset_version"])
add("6. File chia dữ liệu + cấu hình + môi trường", exists(SPLIT_DIR / "stratified_group_5fold.csv") and exists(CONFIG_DIR / "experiment_config.json")
    and exists(REPRO_DIR / "requirements_lock.txt"), "stratified_group_5fold.csv (SHA-256 trong data_version.json), experiment_config.json, requirements_lock.txt")
n_done = len(list((R_DIR / "runs").glob("*/done.json")))
add("6. Checkpoint định kỳ + tốt nhất", n_done > 0 and all(exists(CK_DIR / d.parent.name / "best.pth") for d in (R_DIR / "runs").glob("*/done.json")),
    f"{n_done} lượt: best.pth theo BACC; last.pth lưu mỗi {TRAIN_CFG['ckpt_every']} epoch (tự resume, xóa khi lượt hoàn tất)")
# Bổ sung
add("+ Phân tích theo màu da (ITA), tuổi, giới tính", exists(R_DIR / "subgroup_analysis.csv"), "subgroup_analysis.csv, fig14-17, 19")
add("+ Hiệu chỉnh xác suất (calibration) + hồi quy hiệu chỉnh đa biến", exists(R_DIR / "calibration_summary.csv"),
    f"ECE: " + ", ".join(f"{k} {v:.3f}" for k, v in cal_df['ece'].items()))
add("+ Biểu đồ so sánh trực quan", len(list(F_DIR.glob("fig*.png"))) >= 20, f"{len(list(F_DIR.glob('fig*.png')))} hình trong {F_DIR}")

chk_df = pd.DataFrame(checks)
pd.set_option("display.max_colwidth", 140, "display.width", 250)
print(chk_df.assign(đạt=chk_df["đạt"].map({True: "ĐẠT", False: "CHƯA"})).to_string(index=False))
print(f"\n{int(chk_df['đạt'].sum())}/{len(chk_df)} hạng mục đạt.")
if RUN_MODE == "smoke":
    print("\n*** ĐÂY LÀ LẦN CHẠY SMOKE (tập con, 2 epoch): chỉ chứng tỏ pipeline chạy thông. "
          "Đặt RUN_MODE = 'main' ở CELL 14 rồi chạy lại từ CELL 14 để có kết quả khoa học. ***")

lines = [f"# Báo cáo tự động ({RUN_MODE}) - {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"- Phiên bản dữ liệu: `{dv['dataset_version']}`", f"- Mô hình được chọn: **{SELECTED_BACKBONE}** ({SELECTION_EXPERIMENT})",
         f"- Lý do: {reason}", f"- BACC (OOF): {summary_df.loc[SELECTED_BACKBONE,'bacc']:.4f} "
         f"[{summary_df.loc[SELECTED_BACKBONE,'bacc_ci_low']:.4f}, {summary_df.loc[SELECTED_BACKBONE,'bacc_ci_high']:.4f}]", "",
         "## Đối chiếu thuyết minh", "", "| Hạng mục | Kết quả | Chi tiết |", "|---|---|---|"]
for r in checks: lines.append(f"| {r['hạng_mục']} | {'ĐẠT' if r['đạt'] else 'CHƯA'} | {r['chi_tiết']} |")
(R_DIR / "REPORT_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
chk_df.to_csv(R_DIR / "checklist_vs_proposal.csv", index=False)
print("Đã lưu:", R_DIR / "REPORT_SUMMARY.md")
print("CELL 30 hoàn thành.")

