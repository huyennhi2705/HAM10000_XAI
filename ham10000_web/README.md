# Hệ thống web phân loại tổn thương da có giải thích (backend + frontend)

Nguyên mẫu nghiên cứu cho đề tài XAI trên HAM10000. **Không phải thiết bị y tế.**

## Chức năng (đối chiếu thuyết minh mục 12 và 15)

| Yêu cầu thuyết minh | Thực hiện |
|---|---|
| Tải ảnh | Kéo thả, bấm chọn, hoặc dán Ctrl+V |
| Kiểm tra chất lượng ảnh | Độ mờ (phương sai Laplacian) và độ sáng; ảnh kém bị từ chối, có thể chọn "vẫn phân tích" |
| Xác suất 7 nhóm | Danh sách xếp theo xác suất, đánh dấu nhóm ác tính/tiền ác tính |
| Bản đồ Grad-CAM | Ảnh chồng bản đồ nhiệt, kéo thanh trượt để so với ảnh gốc; bấm một nhóm để xem giải thích cho nhóm đó |
| Chỉ số độ tin cậy giải thích | Đường xóa dần cho từng ảnh (Grad-CAM so với ngẫu nhiên), diện tích dưới đường, mức Cao/Trung bình/Thấp |
| Lưu lịch sử | Bảng `scan_history` (SQLite hoặc PostgreSQL). Không lưu ảnh, chỉ lưu SHA-256 và kết quả |
| Ghi rõ chỉ mang tính tham khảo | Dòng cảnh báo cố định trên giao diện và trong mọi phản hồi API |
| Số liệu thời gian phản hồi | Từng bước trong mỗi lần phân tích, trang "Về mô hình" có p50/p95/p99 |

## Cấu trúc

```
ham10000_web/
  run.py                  khởi động ứng dụng
  requirements.txt
  .env.example            cấu hình (PostgreSQL, thiết bị, cổng)
  backend/
    app/main.py           API FastAPI + phục vụ giao diện
    app/inference.py      nạp mô hình PyTorch, suy luận
    app/explain.py        Grad-CAM, đường xóa dần, ảnh chồng
    app/model_def.py      kiến trúc giống CELL 12 của notebook
    app/ham_common.py     tiền xử lý dùng chung với lúc huấn luyện
    app/db.py             bảng lịch sử
    model/                chứa final_*.pth và model_card.json (do export_model.py chép vào)
  frontend/               index.html, style.css, app.js (không cần npm)
  scripts/export_model.py chép mô hình từ kết quả huấn luyện
  scripts/selftest.py     kiểm tra không cần mô hình thật
```

## Chạy trên Windows / PyCharm

1. Dùng cùng `.venv` đã cài (torch, timm, fastapi, uvicorn, sqlalchemy, opencv…). Nếu thiếu: `python -m pip install -r requirements.txt` (PyTorch đã cài sẵn thì bỏ qua).
2. Chép thư mục `ham10000_web` vào `D:\HAM10000_XAI\`.
3. Kiểm tra cài đặt, không cần mô hình thật (khoảng 20 giây):
   ```powershell
   python ham10000_web\scripts\selftest.py
   ```
   Kết quả đúng: `14/14 đạt`.
4. Chép mô hình đã huấn luyện vào backend. Dùng mô hình chạy thử (smoke) ngay bây giờ:
   ```powershell
   python ham10000_web\scripts\export_model.py --tag smoke
   ```
   Sau khi chạy xong chế độ `main`: `--tag main`.
5. Khởi động và mở http://127.0.0.1:8000
   ```powershell
   python ham10000_web\run.py
   ```
   Trong PyCharm: chuột phải `run.py`, chọn Run.

Khi đang dùng mô hình smoke, giao diện hiện dải vàng "chỉ để kiểm tra hệ thống".

## Dùng PostgreSQL (database `ham10000`)

Sao chép `.env.example` thành `.env`, bỏ dấu `#` ở dòng `DATABASE_URL` và điền mật khẩu. Bảng `scan_history` tự được tạo khi khởi động. (Bảng `predictions` của notebook là bảng khác, không bị ảnh hưởng.)

## API

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| POST | `/api/analyze` | `file`, `age`, `sex`, `force`, `explain`, `explain_class` |
| GET | `/api/history?limit=&offset=` | Lịch sử |
| DELETE | `/api/history/{id}` | Xóa một bản ghi |
| GET | `/api/stats` | Thời gian phản hồi p50/p95/p99 |
| GET | `/api/model` | Thông tin mô hình, hiệu năng CV, tóm tắt XAI toàn cục |
| GET | `/api/health` | Trạng thái |

Tài liệu tương tác của API: http://127.0.0.1:8000/docs

## Lưu ý khoa học (nên ghi vào báo cáo)

- **Mức Cao/Trung bình/Thấp của độ tin cậy giải thích là ngưỡng tạm** (0,25 và 0,05, chỉnh trong `.env` bằng `EXPLAIN_LEVEL_HIGH` và `EXPLAIN_LEVEL_MID`). Thuyết minh chưa quy định ngưỡng này. Nên chốt lại theo phân phối trên khoảng 200 ảnh XAI của chế độ `main` trước khi công bố.
- Chỉ số mỗi ảnh dùng 3 thứ tự xóa ngẫu nhiên (cấu hình `DELETION_RANDOM_ORDERS`) để phản hồi nhanh, ít hơn 10 lần của đánh giá toàn cục, nên nhiễu hơn.
- Xác suất hiển thị là xác suất **chưa hiệu chỉnh** (notebook cho thấy ECE khoảng 0,2 ở lần smoke). Không diễn giải như xác suất mắc bệnh.
- Máy chủ chạy PyTorch thay vì ONNX vì cần gradient cho Grad-CAM. ONNX từ CELL 23 vẫn dùng được cho đường suy luận không giải thích.
- Kiểm thử của mình dùng mô hình trọng số ngẫu nhiên, nên đã kiểm tra luồng xử lý và giao diện, chưa kiểm tra chất lượng dự đoán thật.
