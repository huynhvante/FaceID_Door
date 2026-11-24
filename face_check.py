"""Kiểm tra nhanh mẫu khuôn mặt: đứng trước camera, xem điểm giống với TỪNG người trong database.

Chạy trên Pi (service đang giữ camera nên phải dừng trước):
    sudo systemctl stop face_door
    python3 face_check.py
    sudo systemctl start face_door

Dùng cùng biến môi trường với service (lật ảnh, chế độ IR) bằng cách:
    set -a; source /etc/face_door.env; set +a; python3 face_check.py
"""
import os
import sys
import time

import numpy as np

from camera_source import open_camera, FACE_IR_MODE
from enroll import CAMERA_SOURCE, CAMERA_WIDTH, CAMERA_HEIGHT, load_model, extract_embedding
from face_store import DB_PATH, load_db

THRESHOLD = 0.8   # phải giống THRESHOLD trong recognition_faceID.py


def main():
    db = load_db(DB_PATH)
    if not db:
        sys.exit("Database trống.")
    print(f"Database: {DB_PATH}  (sửa lần cuối {time.ctime(os.path.getmtime(DB_PATH))})")
    for name, embs in db.items():
        print(f"  {name:<30} {len(np.asarray(embs))} mẫu")
    print(f"Ảnh AI: {FACE_IR_MODE}  |  CAMERA_HFLIP={os.environ.get('CAMERA_HFLIP', '0')} "
          f"CAMERA_VFLIP={os.environ.get('CAMERA_VFLIP', '0')}")

    mats = {n: np.asarray(e, dtype=np.float32) for n, e in db.items()}
    app = load_model()
    cap = open_camera(CAMERA_SOURCE, CAMERA_WIDTH, CAMERA_HEIGHT)
    print("Đứng trước camera. Ctrl+C để thoát.\n")
    try:
        last = 0.0
        while True:
            ok, frame = cap.read()
            if not ok or time.time() - last < 1.0:
                continue
            last = time.time()
            emb, err = extract_embedding(app, frame)
            if emb is None:
                print(f"[{time.strftime('%H:%M:%S')}] {err}")
                continue
            scores = sorted(((float(np.max(m @ emb)), n) for n, m in mats.items()), reverse=True)
            best, who = scores[0]
            verdict = f"=> {who}" if best >= THRESHOLD else "=> unknown"
            others = "  ".join(f"{n}={s:.2f}" for s, n in scores[:4])
            print(f"[{time.strftime('%H:%M:%S')}] {others}   {verdict}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    main()
