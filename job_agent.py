# ============================================================
# AGENT SĂN VIỆC - bản MIỄN PHÍ (Gemini -> tự chuyển Groq khi hết lượt)
#
# Agent = Mô hình AI + Công cụ (tìm web) + Vòng lặp + Mục tiêu
#
# Cài:   pip install -r requirements.txt      (openai, ddgs)
# Key miễn phí (không cần thẻ):
#   Gemini: https://aistudio.google.com  -> Get API key
#   Groq:   https://console.groq.com      -> API Keys
# Đặt key (Windows PowerShell):
#   $env:GEMINI_API_KEY="..."; $env:GROQ_API_KEY="..."
# (CMD: set GEMINI_API_KEY=...   |  macOS/Linux: export GEMINI_API_KEY=...)
# Chạy:  python job_agent.py
#
# Chỉ cần 1 trong 2 key là chạy được; có cả 2 thì Gemini hết lượt sẽ tự sang Groq.
# ============================================================
import datetime
import os
import sys

from openai import OpenAI, APIError, APIConnectionError, RateLimitError

# ---- 1. MỤC TIÊU (sửa cho đúng nhu cầu của bạn) ----
TU_KHOA = [
    "tuyển dụng gán nhãn dữ liệu hình ảnh",
    "data labeling part-time Việt Nam",
    "thực tập sinh AI computer vision",
    "Upwork YOLO computer vision entry level",
]
THANH_PHO = "TP.HCM"            # hoặc "Hà Nội"
KET_QUA_MOI_TU_KHOA = 8
HOM_NAY = datetime.date.today().isoformat()

# ---- 2. NHÀ CUNG CẤP AI (đều nói chuẩn OpenAI nên dùng chung 1 thư viện) ----
# Tên model miễn phí thay đổi theo thời gian -> có thể đổi bằng biến môi trường.
PROVIDERS = [
    {
        "name": "Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
    },
    {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    },
]


# ---- 3. CÔNG CỤ: tìm web miễn phí bằng DuckDuckGo (không cần key) ----
def tim_web(query, n=KET_QUA_MOI_TU_KHOA):
    try:
        from ddgs import DDGS
    except ImportError:  # tên gói cũ
        from duckduckgo_search import DDGS
    try:
        return list(DDGS().text(query, max_results=n))
    except Exception as e:  # mạng lỗi, bị giới hạn...
        print(f"  ! Tìm '{query}' lỗi: {e}")
        return []


def thu_thap_ket_qua():
    dong = []
    for kw in TU_KHOA:
        print(f"- Đang tìm: {kw}")
        for r in tim_web(kw):
            dong.append(f"[{kw}] {r.get('title', '')}\n  {r.get('href', '')}\n  {r.get('body', '')}")
    return "\n".join(dong)


# ---- 4. GỌI AI, HẾT LƯỢT THÌ CHUYỂN NHÀ CUNG CẤP ----
def hoi_ai(messages):
    loi = []
    for p in PROVIDERS:
        key = os.getenv(p["key_env"])
        if not key:
            loi.append(f"{p['name']}: chưa đặt {p['key_env']}")
            continue
        try:
            client = OpenAI(api_key=key, base_url=p["base_url"])
            resp = client.chat.completions.create(model=p["model"], messages=messages, temperature=0.2)
            return p["name"], resp.choices[0].message.content
        except RateLimitError:
            loi.append(f"{p['name']}: hết lượt miễn phí (429) -> chuyển tiếp")
        except (APIError, APIConnectionError) as e:
            loi.append(f"{p['name']}: lỗi {type(e).__name__}: {e}")
        print("  ! " + loi[-1])
    sys.exit("Không gọi được AI nào:\n  " + "\n  ".join(loi))


SYSTEM = f"""Bạn là agent săn việc cho một người mới học AI/Computer Vision ở Việt Nam.
Hôm nay là {HOM_NAY}. Bạn được đưa danh sách KẾT QUẢ TÌM KIẾM thô. Nhiệm vụ:
1. Chỉ giữ tin tuyển dụng thật (bỏ bài viết, khóa học, trang danh mục chung chung).
2. Ưu tiên {THANH_PHO} hoặc làm từ xa; ưu tiên không yêu cầu kinh nghiệm.
3. LOẠI tin có dấu hiệu lừa đảo: đòi phí/cọc, liên hệ qua Telegram, lương cao bất thường.
4. Bỏ tin đã rõ ràng hết hạn so với hôm nay.
5. Trả về bảng Markdown: Vị trí | Công ty | Lương | Địa điểm | Hạn nộp | Link.
6. Cuối cùng gợi ý 3 job đáng nộp nhất, mỗi job 1 dòng lý do.
CHỈ dùng thông tin có trong kết quả tìm kiếm; không có thì ghi "chưa rõ". Không bịa link."""


def main():
    print(f"== Agent săn việc {HOM_NAY} ==")
    du_lieu = thu_thap_ket_qua()
    if not du_lieu:
        sys.exit("Không tìm được kết quả nào (kiểm tra mạng).")
    ten, ket_qua = hoi_ai([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "KẾT QUẢ TÌM KIẾM:\n" + du_lieu},
    ])
    print(f"\n(Trả lời bởi: {ten})\n")
    print(ket_qua)
    ten_file = f"jobs_{HOM_NAY}.md"
    with open(ten_file, "w", encoding="utf-8") as f:
        f.write(f"# Việc làm {HOM_NAY} (AI: {ten})\n\n{ket_qua}\n")
    print(f"\nĐã lưu: {ten_file}")


if __name__ == "__main__":
    main()
