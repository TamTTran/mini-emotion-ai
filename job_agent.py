# ============================================================
# AGENT SĂN VIỆC - bản mẫu tối giản (Python + Claude API)
# Agent = Mô hình AI + Công cụ (tool) + Vòng lặp + Mục tiêu
#
# Cài:   pip install anthropic
# Key:   lấy API key tại console.anthropic.com, rồi:
#        export ANTHROPIC_API_KEY="sk-ant-..."   (Windows: set ANTHROPIC_API_KEY=...)
# Chạy:  python job_agent.py
# ============================================================
import datetime
import anthropic

client = anthropic.Anthropic()  # tự đọc ANTHROPIC_API_KEY

# ---- 1. MỤC TIÊU: mô tả việc agent cần làm (sửa cho đúng nhu cầu của bạn) ----
TU_KHOA = ["gán nhãn dữ liệu hình ảnh", "data labeling part-time",
           "thực tập sinh AI computer vision", "Upwork YOLO entry level"]
THANH_PHO = "TP.HCM"          # hoặc "Hà Nội"
HOM_NAY = datetime.date.today().isoformat()

SYSTEM = f"""Bạn là agent săn việc cho một người mới học AI/Computer Vision ở Việt Nam.
Hôm nay là {HOM_NAY}. Nhiệm vụ:
1. Dùng web_search tìm tin tuyển dụng CÒN HẠN cho từng từ khóa.
2. Ưu tiên {THANH_PHO} hoặc làm từ xa; ưu tiên không yêu cầu kinh nghiệm.
3. LOẠI BỎ tin có dấu hiệu lừa đảo: đòi phí, cọc, liên hệ qua Telegram, lương cao bất thường.
4. Trả về bảng Markdown: Vị trí | Công ty | Lương | Địa điểm | Hạn nộp | Link.
5. Cuối cùng gợi ý 3 job đáng nộp nhất và lý do (1 dòng mỗi job).
Không bịa thông tin; không chắc thì ghi "chưa rõ"."""

# ---- 2. CÔNG CỤ: cho agent quyền tìm kiếm web (chạy phía Anthropic) ----
TOOLS = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 8}]

# ---- 3. VÒNG LẶP: gọi mô hình; nếu nó tạm dừng giữa chừng thì cho chạy tiếp ----
messages = [{"role": "user", "content": "Tìm việc với các từ khóa: " + "; ".join(TU_KHOA)}]

for _ in range(5):
    resp = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=4000,
        system=SYSTEM,
        tools=TOOLS,
        messages=messages,
    )
    if resp.stop_reason != "pause_turn":   # xong việc
        break
    messages.append({"role": "assistant", "content": resp.content})

# ---- 4. KẾT QUẢ: in ra và lưu file ----
ket_qua = "\n".join(b.text for b in resp.content if b.type == "text")
print(ket_qua)
with open(f"jobs_{HOM_NAY}.md", "w", encoding="utf-8") as f:
    f.write(ket_qua)
print(f"\nĐã lưu: jobs_{HOM_NAY}.md")
