"""Xem trực tiếp camera (CSI cổng 22 pin hoặc USB) qua trình duyệt - để test camera, không chạy nhận diện.

Chạy trên Pi:
    sudo systemctl stop face_door        # service nhận diện đang giữ camera, phải dừng trước
    python3 camera_stream_test.py        # mặc định camera CSI, cổng 5001
    python3 camera_stream_test.py --source 0 --port 8080   # webcam USB, cổng 8080

Mở trình duyệt:  http://<IP-của-Pi>:5001   (ngay trên Pi: http://localhost:5001)
Ctrl+C để dừng, xong nhớ:  sudo systemctl start face_door

Lật ảnh: CAMERA_VFLIP=1 / CAMERA_HFLIP=1 python3 camera_stream_test.py
Xem đúng ảnh AI nhận (xám + CLAHE):  python3 camera_stream_test.py --ai
"""
import argparse
import os
import threading
import time

import cv2
from flask import Flask, Response

from camera_source import open_camera, prepare_for_ai, is_ir_scene

app = Flask(__name__)
_latest_jpeg = None
_lock = threading.Lock()
_stop = False


def _capture_loop(cap, quality: int, ai_view: bool = False):
    global _latest_jpeg
    frames, t0, fps = 0, time.time(), 0.0
    while not _stop:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        frames += 1
        now = time.time()
        if now - t0 >= 1.0:
            fps, frames, t0 = frames / (now - t0), 0, now
        ir = is_ir_scene(frame)
        if ai_view:
            frame = prepare_for_ai(frame)      # đúng ảnh mà AI nhận diện nhìn thấy
        h, w = frame.shape[:2]
        label = f"{w}x{h}  {fps:.1f} fps{'  IR' if ir else ''}{'  [AI view]' if ai_view else ''}"
        cv2.putText(frame, label, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            with _lock:
                _latest_jpeg = buf.tobytes()


@app.route("/")
def index():
    return ('<html><body style="margin:0;background:#111;text-align:center">'
            '<h3 style="color:#ddd;font-family:sans-serif">Camera test - live</h3>'
            '<img src="/video" style="max-width:100%"></body></html>')


@app.route("/video")
def video():
    def gen():
        last = None
        while True:
            with _lock:
                jpg = _latest_jpeg
            if jpg is None or jpg is last:
                time.sleep(0.02)
                continue
            last = jpg
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main():
    global _stop
    p = argparse.ArgumentParser(description="Livestream camera ra cổng web để kiểm tra")
    p.add_argument("--source", default=os.environ.get("CAMERA_SOURCE", "csi"),
                   help="csi (mặc định, cổng 22 pin) | csi1 | 0 (USB) | URL")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--port", type=int, default=5001)
    p.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = xem từ máy khác; 127.0.0.1 = chỉ trên Pi")
    p.add_argument("--quality", type=int, default=80, help="chất lượng JPEG 1-100")
    p.add_argument("--ai", action="store_true",
                   help="hiện ảnh AI nhận (xám + CLAHE) thay vì ảnh màu gốc")
    args = p.parse_args()

    cap = open_camera(args.source, args.width, args.height, fps=args.fps)
    t = threading.Thread(target=_capture_loop, args=(cap, args.quality, args.ai), daemon=True)
    t.start()

    print(f"Đang phát: http://<IP-của-Pi>:{args.port}  (trên Pi: http://localhost:{args.port})")
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        _stop = True
        t.join(timeout=2)
        cap.release()
        print("Đã giải phóng camera.")


if __name__ == "__main__":
    main()
