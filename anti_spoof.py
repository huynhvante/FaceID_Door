"""
anti_spoof.py - Phân biệt KHUÔN MẶT THẬT với ẢNH / VIDEO (ảnh in, ảnh hoặc video trên màn hình điện thoại).

Mô hình: Silent-Face-Anti-Spoofing (Minivision, giấy phép Apache-2.0)
  - MiniFASNetV2   : cắt vùng mặt nới rộng x2.7, ảnh 80x80
  - MiniFASNetV1SE : cắt vùng mặt nới rộng x4.0, ảnh 80x80 (thấy cả viền màn hình / mép giấy quanh mặt)
Đã chuyển từ PyTorch (.pth) sang ONNX để chạy bằng onnxruntime (cùng thư viện InsightFace đang dùng).
Mỗi mô hình trả 3 xác suất: lớp 1 = mặt thật, lớp 0 và 2 = giả mạo (ảnh in / phát lại trên màn hình).
Điểm "thật" = trung bình xác suất lớp 1 của 2 mô hình (giống cách cộng 2 mô hình trong repo gốc).

Giới hạn: mô hình học trên ảnh MÀU. Ban đêm camera chạy bằng đèn hồng ngoại (ảnh đen trắng) nên điểm kém
tin cậy -> recognition_faceID.py khi đó dùng thêm thử thách quay mặt ngẫu nhiên.
"""
import os

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:          # thiếu thư viện -> AntiSpoof.ready = False, nhận diện vẫn chạy bằng thử thách
    ort = None

MODEL_FILES = [
    ("2.7_80x80_MiniFASNetV2.onnx", 2.7),
    ("4_0_0_80x80_MiniFASNetV1SE.onnx", 4.0),
]
INPUT_SIZE = 80
MIN_FACE_PX = 40             # mặt nhỏ hơn thế này thì không chấm (quá ít chi tiết)


def _expand_box(src_w, src_h, box, scale):
    """Nới khung mặt (x, y, w, h) theo scale, giữ nguyên tâm, dịch vào trong ảnh nếu tràn
    (y hệt CropImage._get_new_box của repo gốc để ảnh đầu vào giống lúc huấn luyện)."""
    x, y, bw, bh = box
    scale = min((src_h - 1) / bh, min((src_w - 1) / bw, scale))
    new_w, new_h = bw * scale, bh * scale
    cx, cy = bw / 2 + x, bh / 2 + y
    x1, y1 = cx - new_w / 2, cy - new_h / 2
    x2, y2 = cx + new_w / 2, cy + new_h / 2
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > src_w - 1:
        x1 -= x2 - src_w + 1
        x2 = src_w - 1
    if y2 > src_h - 1:
        y1 -= y2 - src_h + 1
        y2 = src_h - 1
    return int(x1), int(y1), int(x2), int(y2)


class AntiSpoof:
    def __init__(self, model_dir, threads=1):
        self.sessions = []
        if ort is None:
            print("[AntiSpoof] Không có onnxruntime -> TẮT mô hình, chỉ dùng thử thách quay mặt.")
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        for fname, scale in MODEL_FILES:
            path = os.path.join(model_dir, fname)
            if not os.path.exists(path):
                print(f"[AntiSpoof] Thiếu file mô hình {path} -> TẮT mô hình, chỉ dùng thử thách quay mặt.")
                self.sessions = []
                return
            sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.sessions.append((sess, sess.get_inputs()[0].name, scale))
        print(f"[AntiSpoof] Sẵn sàng ({len(self.sessions)} mô hình MiniFASNet, {threads} luồng).")

    @property
    def ready(self):
        return bool(self.sessions)

    def score(self, frame_bgr, box_xyxy):
        """Xác suất là mặt THẬT (0..1) cho khuôn mặt trong box (x1, y1, x2, y2) của ảnh màu gốc.
        Trả None nếu không chấm được (chưa có mô hình, mặt quá nhỏ)."""
        if not self.sessions or frame_bgr is None or box_xyxy is None:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(w - 1.0, x2), min(h - 1.0, y2)
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        if bw < MIN_FACE_PX or bh < MIN_FACE_PX:
            return None
        total = 0.0
        for sess, in_name, scale in self.sessions:
            ex1, ey1, ex2, ey2 = _expand_box(w, h, (x1, y1, bw, bh), scale)
            patch = cv2.resize(frame_bgr[ey1:ey2 + 1, ex1:ex2 + 1], (INPUT_SIZE, INPUT_SIZE))
            # Mô hình gốc nhận ảnh BGR giá trị 0..255 (KHÔNG chia 255)
            blob = patch.astype(np.float32).transpose(2, 0, 1)[None]
            prob = sess.run(None, {in_name: blob})[0][0]
            total += float(prob[1])
        return total / len(self.sessions)
