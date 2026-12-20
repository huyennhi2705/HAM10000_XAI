"""Thông tin hiển thị 7 nhóm chẩn đoán của HAM10000."""

CLASS_INFO = {
    "akiec": {"vi": "Dày sừng quang hóa / ung thư biểu mô tại chỗ", "group": "tien_ac_tinh"},
    "bcc": {"vi": "Ung thư biểu mô tế bào đáy", "group": "ac_tinh"},
    "bkl": {"vi": "Tổn thương sừng hóa lành tính", "group": "lanh_tinh"},
    "df": {"vi": "U xơ da", "group": "lanh_tinh"},
    "mel": {"vi": "U hắc tố (melanoma)", "group": "ac_tinh"},
    "nv": {"vi": "Nốt ruồi sắc tố", "group": "lanh_tinh"},
    "vasc": {"vi": "Tổn thương mạch máu", "group": "lanh_tinh"},
}
# Nhóm cần được bác sĩ chuyên khoa xem xét (ác tính hoặc tiền ác tính)
NEEDS_SPECIALIST = {"akiec", "bcc", "mel"}


def describe(code: str) -> dict:
    info = CLASS_INFO.get(code, {"vi": code, "group": "khac"})
    return {"code": code, "label": info["vi"], "group": info["group"], "needs_specialist": code in NEEDS_SPECIALIST}
