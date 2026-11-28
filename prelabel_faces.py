# ============================================================
# GÁN NHÃN TRƯỚC (PRE-LABEL) KHUÔN MẶT BẰNG MEDIAPIPE FACE LANDMARKER
#
# Máy tự đánh dấu điểm trên mặt -> NGƯỜI kiểm tra & sửa (human review).
# Nhanh hơn gán tay nhiều lần. Chỉ dùng cho dự án mà khách/nền tảng
# CHO PHÉP dùng công cụ tự động.
#
# Cài:  pip install mediapipe opencv-python numpy
# Chạy: python prelabel_faces.py <thư_mục_ảnh> [--out output_labels]
#
# Kết quả trong thư mục --out:
#   keypoints_15.csv   15 điểm theo đúng định dạng bộ Kaggle Facial Keypoints
#                      (giống dữ liệu Dự án 1 Emotion AI của khóa học)
#   labels/<ảnh>.json  đủ 478 điểm + 15 điểm + điểm biểu cảm (blendshapes)
#                      + gợi ý cảm xúc (CHỈ là gợi ý, cần người duyệt)
#   preview/<ảnh>.png  ảnh đã vẽ điểm để soát nhanh bằng mắt
#   can_kiem_tra.txt   ảnh không tìm thấy mặt -> phải gán tay
# ============================================================
import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_SIDE = 256  # ảnh nhỏ (48x48, 96x96) phóng to trước khi dò để dễ tìm mặt

# "trái/phải" theo góc nhìn của NGƯỜI TRONG ẢNH (quy ước của bộ Kaggle).
# Chỉ số điểm trong lưới 478 điểm của MediaPipe; tâm mắt = trung bình 2 khóe.
KEYPOINTS_15 = {
    "left_eye_center": (263, 362),
    "right_eye_center": (33, 133),
    "left_eye_inner_corner": (362,),
    "left_eye_outer_corner": (263,),
    "right_eye_inner_corner": (133,),
    "right_eye_outer_corner": (33,),
    "left_eyebrow_inner_end": (336,),
    "left_eyebrow_outer_end": (300,),
    "right_eyebrow_inner_end": (107,),
    "right_eyebrow_outer_end": (70,),
    "nose_tip": (1,),
    "mouth_left_corner": (291,),
    "mouth_right_corner": (61,),
    "mouth_center_top_lip": (0,),
    "mouth_center_bottom_lip": (17,),
}
CSV_COLS = ["image"] + [f"{k}_{a}" for k in KEYPOINTS_15 for a in ("x", "y")]


def tai_model(path: Path):
    if path.exists():
        return
    print(f"Đang tải model MediaPipe (~4MB) về {path} ...")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, path)


def doc_anh(path: Path):
    # np.fromfile + imdecode để đọc được đường dẫn có dấu tiếng Việt trên Windows
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # ảnh xám cũng được đọc thành 3 kênh
    return img


def ghi_anh(path: Path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))


def goi_y_cam_xuc(bs: dict) -> str:
    """Luật đơn giản từ điểm biểu cảm. CHỈ là gợi ý cho người duyệt."""
    cuoi = (bs.get("mouthSmileLeft", 0) + bs.get("mouthSmileRight", 0)) / 2
    ha_mieng = bs.get("jawOpen", 0)
    nhuong_may = bs.get("browInnerUp", 0)
    chau_may = (bs.get("browDownLeft", 0) + bs.get("browDownRight", 0)) / 2
    nhan_mui = (bs.get("noseSneerLeft", 0) + bs.get("noseSneerRight", 0)) / 2
    meo_mieng = (bs.get("mouthFrownLeft", 0) + bs.get("mouthFrownRight", 0)) / 2
    if cuoi > 0.5:
        return "vui"
    if ha_mieng > 0.4 and nhuong_may > 0.3:
        return "ngac_nhien"
    if nhan_mui > 0.4:
        return "ghe_tom"
    if chau_may > 0.4:
        return "gian"
    if meo_mieng > 0.3 or (nhuong_may > 0.4 and cuoi < 0.1):
        return "buon"
    return "chua_ro"


def tao_landmarker(model_path: Path):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        output_face_blendshapes=True,
    )
    return mp, vision.FaceLandmarker.create_from_options(opts)


def xu_ly_anh(mp, landmarker, img):
    """Trả về (478 điểm theo pixel ảnh gốc, dict blendshapes) hoặc None."""
    h, w = img.shape[:2]
    scale = max(1.0, MIN_SIDE / min(h, w))
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else img
    rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return None
    # tọa độ MediaPipe là tỉ lệ 0-1 -> nhân với kích thước ẢNH GỐC
    pts = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)
    bs = {c.category_name: round(float(c.score), 4) for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
    return pts, bs


def tinh_15_diem(pts) -> dict:
    return {name: pts[list(idx)].mean(axis=0).round(2).tolist() for name, idx in KEYPOINTS_15.items()}


def ve_preview(img, pts, kp15):
    h, w = img.shape[:2]
    scale = max(1, int(np.ceil(384 / max(h, w))))  # phóng to để nhìn rõ ảnh nhỏ
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for x, y in pts:
        cv2.circle(out, (int(x * scale), int(y * scale)), 1, (180, 180, 180), -1)
    for x, y in kp15.values():
        cv2.circle(out, (int(x * scale), int(y * scale)), 3, (0, 0, 255), -1)
    return out


def main():
    ap = argparse.ArgumentParser(description="Gán nhãn trước điểm khuôn mặt bằng MediaPipe")
    ap.add_argument("input_dir", help="thư mục chứa ảnh")
    ap.add_argument("--out", default="output_labels", help="thư mục kết quả")
    ap.add_argument("--model", default="models/face_landmarker.task", help="đường dẫn model .task")
    ap.add_argument("--no-preview", action="store_true", help="không xuất ảnh preview")
    args = ap.parse_args()

    src, out = Path(args.input_dir), Path(args.out)
    images = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not images:
        sys.exit(f"Không thấy ảnh nào trong {src}")
    (out / "labels").mkdir(parents=True, exist_ok=True)
    if not args.no_preview:
        (out / "preview").mkdir(parents=True, exist_ok=True)

    tai_model(Path(args.model))
    mp, landmarker = tao_landmarker(Path(args.model))

    khong_thay, dem = [], 0
    with open(out / "keypoints_15.csv", "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(CSV_COLS)
        for i, path in enumerate(images, 1):
            rel = path.relative_to(src).as_posix()
            img = doc_anh(path)
            kq = xu_ly_anh(mp, landmarker, img) if img is not None else None
            if kq is None:
                khong_thay.append(rel)
                print(f"[{i}/{len(images)}] {rel}: KHÔNG thấy mặt -> cần gán tay")
                continue
            pts, bs = kq
            kp15 = tinh_15_diem(pts)
            writer.writerow([rel] + [v for xy in kp15.values() for v in xy])
            stem = rel.replace("/", "__").rsplit(".", 1)[0]
            label = {
                "image": rel,
                "width": img.shape[1], "height": img.shape[0],
                "keypoints_15": kp15,
                "landmarks_478": pts.round(2).tolist(),
                "blendshapes": bs,
                "goi_y_cam_xuc": goi_y_cam_xuc(bs),
                "trang_thai": "chua_duyet",  # người duyệt đổi thành "da_duyet" sau khi sửa
            }
            (out / "labels" / f"{stem}.json").write_text(json.dumps(label, ensure_ascii=False), encoding="utf-8")
            if not args.no_preview:
                ghi_anh(out / "preview" / f"{stem}.png", ve_preview(img, pts, kp15))
            dem += 1
            print(f"[{i}/{len(images)}] {rel}: OK, gợi ý cảm xúc = {label['goi_y_cam_xuc']}")

    (out / "can_kiem_tra.txt").write_text("\n".join(khong_thay), encoding="utf-8")
    landmarker.close()
    print(f"\nXong: {dem}/{len(images)} ảnh có nhãn. {len(khong_thay)} ảnh cần gán tay -> {out / 'can_kiem_tra.txt'}")
    print("Nhớ: đây là nhãn MÁY GỢI Ý, hãy mở thư mục preview để soát và sửa trước khi giao.")


if __name__ == "__main__":
    main()
