"""
ir_check.py - In số đo dùng để phân biệt ảnh BAN NGÀY (màu) và BAN ĐÊM (đèn hồng ngoại).

Chạy trên Pi (phải dừng face_door trước vì chỉ 1 chương trình được mở camera):
    sudo systemctl stop face_door
    cd ~/code/face_ID && python3 ir_check.py
    (Ctrl+C để dừng)  ->  sudo systemctl start face_door

Mỗi giây in:
    sat      = độ bão hoà màu trung bình (code hiện tại: < IR_SATURATION_MAX thì coi là ban đêm)
    chroma   = độ lệch màu giữa các điểm ảnh (ảnh hồng ngoại bị ám MỘT màu đều nên rất nhỏ)
    v        = độ sáng trung bình
    is_ir    = kết quả của hàm is_ir_scene() đang dùng trong recognition_faceID.py
Đo cả lúc bật đèn phòng và lúc tắt đèn (đèn IR sáng), gửi lại các con số để chỉnh ngưỡng.
"""
import time

import cv2
import numpy as np

from camera_source import open_camera, is_ir_scene, IR_SATURATION_MAX


def measure(frame):
    small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    usable = (hsv[:, :, 2] > 30) & (hsv[:, :, 2] < 235)
    if usable.sum() < usable.size * 0.1:
        return None
    sat = float(hsv[:, :, 1][usable].mean())
    a, b = lab[:, :, 1][usable], lab[:, :, 2][usable]
    chroma = float(np.sqrt(a.std() ** 2 + b.std() ** 2))
    v = float(hsv[:, :, 2].mean())
    return sat, chroma, v


def main():
    cap = open_camera("csi", 640, 480, fps=15)
    print(f"IR_SATURATION_MAX hiện tại = {IR_SATURATION_MAX}")
    last = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            now = time.time()
            if now - last < 1.0:
                continue
            last = now
            m = measure(frame)
            if m is None:
                print("ảnh quá tối / quá cháy sáng, không đo được")
                continue
            sat, chroma, v = m
            print(f"sat={sat:5.1f}  chroma={chroma:5.1f}  v={v:5.1f}  is_ir={is_ir_scene(frame)}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()


if __name__ == "__main__":
    main()
