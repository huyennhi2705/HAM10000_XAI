"""Chép mô hình đã huấn luyện từ thư mục kết quả sang backend/model.
Ví dụ:  python scripts/export_model.py --tag main
        python scripts/export_model.py --tag smoke      (mô hình chạy thử)"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\HAM10000_work", help="HAM_ROOT dùng khi huấn luyện")
    ap.add_argument("--tag", default="main", help="main | full | smoke")
    a = ap.parse_args()
    proj = Path(a.root) / "HAM10000_XAI"
    exp = proj / "exports" / a.tag
    final = exp / "final"
    ckpts = sorted(final.glob("final_*.pth"))
    card = exp / "model_card.json"
    if not ckpts or not card.is_file():
        sys.exit(f"Không thấy mô hình ở {final}. Hãy chạy xong CELL 23 của chế độ '{a.tag}' trước.")
    out = ROOT / "backend" / "model"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("final_*.pth"):
        old.unlink()
    shutil.copy2(ckpts[-1], out / ckpts[-1].name)
    shutil.copy2(card, out / "model_card.json")
    xai = proj / "results" / a.tag / "xai_deletion_summary.json"
    if xai.is_file():
        shutil.copy2(xai, out / "xai_deletion_summary.json")
    print("Đã chép vào", out)
    for p in sorted(out.iterdir()):
        print("  ", p.name, f"({p.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
