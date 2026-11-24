"""
Thêm người mới bằng dòng lệnh (chạy trên Pi qua SSH, dùng cho chủ nhà đầu tiên hoặc khi cần).

LƯU Ý: khi service nhận diện đang chạy, nó giữ camera nên script này không mở được camera.
Hoặc dừng service trước:  sudo systemctl stop face-door   (xong thì: sudo systemctl start face-door)
Hoặc thêm người mới ngay từ app (khuyến nghị) mà không cần terminal.
"""
import os
import sys
import time
import argparse

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from camera_source import open_camera, prepare_for_ai
from face_store import (DB_PATH, load_db, save_db, load_members,
                        validate_name, name_taken)

# Phải GIỐNG với code nhận diện, nếu không embedding sẽ không so khớp được
MODEL_NAME = "buffalo_l"
DET_SIZE = (320, 320)
CTX_ID = -1
MIN_FACE_SIZE = 60

# "csi" = camera CSI cổng 22 pin của Pi 5; "0" = webcam USB. Ghi đè bằng biến môi trường CAMERA_SOURCE.
CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE", "csi")
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480


def load_model():
    app = FaceAnalysis(name=MODEL_NAME)
    app.prepare(ctx_id=CTX_ID, det_size=DET_SIZE)
    return app


def _detect_one(app, prepared):
    """Dò đúng 1 mặt đủ lớn trên ảnh đã qua prepare_for_ai. Trả về (face, None) hoặc (None, lý do)."""
    faces = app.get(prepared)
    if len(faces) == 0:
        return None, "không thấy mặt"
    if len(faces) > 1:
        return None, "có nhiều hơn 1 mặt"
    face = faces[0]
    w = face.bbox[2] - face.bbox[0]
    h = face.bbox[3] - face.bbox[1]
    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return None, f"mặt quá nhỏ ({int(w)}x{int(h)}px)"
    return face, None


def extract_embedding(app, img):
    """Trả về embedding của mặt lớn nhất, hoặc None nếu ảnh không dùng được."""
    face, err = _detect_one(app, prepare_for_ai(img))   # ảnh xám + CLAHE, GIỐNG HỆT lúc nhận diện
    if face is None:
        return None, err
    return face.normed_embedding.astype(np.float32), None


# ============ TĂNG CƯỜNG MẪU: 1 LẦN CHỤP -> MẪU CHO NHIỀU ĐIỀU KIỆN ÁNH SÁNG ============
# Từ mỗi khung chụp tốt, tạo thêm các biến thể mô phỏng điều kiện xấu rồi lưu luôn làm mẫu,
# để không phải chờ ban đêm / lúc ngược sáng mới đăng ký thêm.
AUG_MIN_SIM = 0.5     # biến thể lệch quá xa mẫu gốc (độ giống < 0.5) -> bỏ, tránh lưu mẫu rác


def lighting_variants(frame, rng=None):
    """Các biến thể ánh sáng của 1 khung BGR: [(tên, ảnh), ...]."""
    rng = rng or np.random.default_rng()
    f = frame.astype(np.float32)
    v = [
        ("toi_nhieu", f * 0.35 + rng.normal(0, 6, f.shape)),   # ban đêm / thiếu sáng: tối + nhiễu hạt (gain cao)
        ("thieu_sang", f * 0.6 + rng.normal(0, 3, f.shape)),   # đèn phòng yếu
        ("choi", f * 1.6),                                      # đứng sát đèn IR / nắng rọi: cháy sáng
        ("mo_nhat", f * 0.5 + 64),                              # lóa, ngược sáng làm nhạt tương phản
        ("nhoe", cv2.GaussianBlur(frame, (5, 5), 0)),          # rung tay / phơi sáng dài / lệch nét
    ]
    return [(n, np.clip(img, 0, 255).astype(np.uint8)) for n, img in v]


def extract_embeddings(app, img, augment=True, rng=None):
    """Như extract_embedding nhưng trả về CẢ mẫu gốc lẫn mẫu của các biến thể ánh sáng.
    Mặt chỉ dò 1 lần trên ảnh gốc; biến thể dùng lại điểm mốc đó để căn mặt (ảnh tối không làm dò hỏng).
    Trả về (danh_sách_embedding, khung_mặt hoặc None, lý do lỗi hoặc None)."""
    face, err = _detect_one(app, prepare_for_ai(img))
    if face is None:
        return [], None, err
    base = face.normed_embedding.astype(np.float32)
    embs = [base]
    rec = app.models.get("recognition") if augment else None
    if rec is not None:
        for _, variant in lighting_variants(img, rng):
            e = np.asarray(rec.get(prepare_for_ai(variant), face), dtype=np.float32).ravel()
            n = float(np.linalg.norm(e))
            if n > 0:
                e = e / n
                if float(e @ base) >= AUG_MIN_SIM:
                    embs.append(e)
    return embs, face.bbox.astype(int), None


def enroll_from_images(app, name, image_paths, augment=True):
    embeddings = []
    shots = 0
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Bỏ qua {path}: không đọc được file")
            continue
        embs, _, err = extract_embeddings(app, img, augment)
        if not embs:
            print(f"Bỏ qua {path}: {err}")
            continue
        embeddings.extend(embs)
        shots += 1
    return embeddings, shots


def enroll_from_camera(app, name, n_samples=8, interval=1.0, augment=True):
    """Chụp trực tiếp từ camera, mỗi `interval` giây lấy 1 mẫu."""
    try:
        cap = open_camera(CAMERA_SOURCE, CAMERA_WIDTH, CAMERA_HEIGHT)
    except RuntimeError as e:
        raise RuntimeError(f"Không mở được camera ({e}). Nếu service nhận diện đang chạy, "
                           "dừng nó trước: sudo systemctl stop face-door")

    print(f"Chuẩn bị chụp {n_samples} mẫu cho '{name}'.")
    print("Hãy nhìn camera và xoay đầu nhẹ qua lại giữa các lần chụp. Bắt đầu sau 3 giây...")
    time.sleep(3)

    embeddings = []
    shots = 0
    last_shot = 0
    try:
        while shots < n_samples:
            ret, frame = cap.read()
            if not ret:
                continue
            if time.time() - last_shot < interval:
                continue
            embs, _, err = extract_embeddings(app, frame, augment)
            last_shot = time.time()
            if not embs:
                print(f"  (bỏ qua: {err})")
                continue
            embeddings.extend(embs)
            shots += 1
            print(f"  Đã lấy mẫu {shots}/{n_samples}"
                  f"{f' (+{len(embs) - 1} biến thể ánh sáng)' if augment else ''}")
    finally:
        cap.release()
    return embeddings, shots


def main():
    parser = argparse.ArgumentParser(description="Thêm người mới vào models/face_database.pkl")
    parser.add_argument("name", help="Tên người cần thêm")
    parser.add_argument("--images", nargs="+", help="Danh sách ảnh (nếu không có sẽ dùng camera)")
    parser.add_argument("--samples", type=int, default=8, help="Số mẫu khi chụp bằng camera")
    parser.add_argument("--replace", action="store_true",
                        help="Ghi đè nếu tên đã tồn tại (mặc định: thêm vào embedding hiện có)")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                        help="Tạo thêm mẫu mô phỏng tối/thiếu sáng/chói/nhoè từ mỗi lần chụp (mặc định bật; "
                             "--no-augment để tắt)")
    args = parser.parse_args()

    name, err = validate_name(args.name)
    if err:
        sys.exit(f"Tên không hợp lệ ({err}). Tối đa 30 ký tự, không chứa / \\ \" , và không trùng 'unknown'.")

    db = load_db(DB_PATH)
    members = load_members(db)
    # Cùng tên khác hoa/thường (vd. 'minh' và 'Minh') dễ gây nhầm lẫn -> chặn
    if name not in db and name_taken(members, db, name):
        sys.exit(f"Đã có người tên gần giống '{name}' (khác hoa/thường). Hãy dùng đúng tên cũ hoặc đặt tên khác.")

    app = load_model()

    if args.images:
        new_embs, shots = enroll_from_images(app, name, args.images, args.augment)
    else:
        new_embs, shots = enroll_from_camera(app, name, n_samples=args.samples, augment=args.augment)

    if shots < 3:
        print(f"Chỉ có {shots} lần chụp hợp lệ, quá ít. Thử lại với ảnh rõ hơn. DB KHÔNG bị thay đổi.")
        sys.exit(1)
    print(f"{shots} lần chụp -> {len(new_embs)} embedding (gồm biến thể ánh sáng).")

    if name in db and not args.replace:
        db[name] = list(db[name]) + new_embs
        print(f"'{name}' đã tồn tại, thêm {len(new_embs)} embedding vào dữ liệu cũ.")
    else:
        db[name] = new_embs
        print(f"Đã lưu '{name}' với {len(new_embs)} embedding.")

    save_db(db, DB_PATH)
    members = load_members(db)          # tự tạo hồ sơ cho người mới (owner nếu thuộc INITIAL_OWNERS)
    m = members[name]
    print(f"Database hiện có {len(db)} người: {list(db.keys())}")
    print(f"Hồ sơ: role={m['role']}, can_unlock={m['can_unlock']}")
    if not m["can_unlock"]:
        print("Người này CHƯA được mở cửa. Chủ nhà cấp quyền trong app (nút 'Cấp lại quyền').")
    print(f"Database: {DB_PATH}")
    print("Nếu service nhận diện đang chạy, nó tự tải lại sau vài giây (không cần restart).")


if __name__ == "__main__":
    main()
