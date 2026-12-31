"""Cấu hình ứng dụng. Đọc từ biến môi trường hoặc file .env ở thư mục gốc dự án."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "backend" / "model"))
FRONTEND_DIR = Path(os.environ.get("FRONTEND_DIR", ROOT / "frontend"))
# Mặc định SQLite để chạy được ngay; đặt DATABASE_URL trong .env để dùng PostgreSQL.
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{(ROOT / 'backend' / 'history.sqlite').as_posix()}")
DEVICE = os.environ.get("DEVICE", "auto")                  # auto | cpu | cuda
TORCH_THREADS = int(os.environ.get("TORCH_THREADS", "4"))
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "15"))
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))

# Phép xóa dần để tính độ tin cậy giải thích của TỪNG ảnh
DELETION_STEPS = int(os.environ.get("DELETION_STEPS", "21"))
DELETION_RANDOM_ORDERS = int(os.environ.get("DELETION_RANDOM_ORDERS", "3"))
# Ngưỡng phân mức (tạm thời, chưa có trong thuyết minh; hãy chốt lại theo phân phối trên ~200 ảnh XAI)
EXPLAIN_LEVEL_HIGH = float(os.environ.get("EXPLAIN_LEVEL_HIGH", "0.25"))
EXPLAIN_LEVEL_MID = float(os.environ.get("EXPLAIN_LEVEL_MID", "0.05"))
