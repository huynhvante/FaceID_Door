"""Mở camera dùng chung cho recognition_faceID.py, enroll.py, enroll_live.py.

Nguồn camera (CAMERA_SOURCE hoặc --source):
  "csi"  / "csi0"  -> camera CSI cắm cổng CAM0 (cổng 22 pin) của Pi 5, đọc qua Picamera2/libcamera
  "csi1"           -> cổng CAM1 (Pi 5 có 2 cổng camera)
  "0", "1", ...    -> webcam USB (/dev/video0...) như trước
  "rtsp://..."     -> stream mạng

Đối tượng trả về có giao diện giống cv2.VideoCapture:
  isOpened() / grab() / retrieve() / read() / set() / release()
nên vòng lặp đọc frame cũ dùng được nguyên.

Lật ảnh CSI theo chiều gắn camera (đọc từ biến môi trường, mặc định không lật):
  CAMERA_HFLIP=1  lật ngang      CAMERA_VFLIP=1  lật dọc (2 cái = xoay 180°)

Cài trên Pi:  sudo apt install -y python3-picamera2
Picamera2 chỉ cài được qua apt -> chạy bằng Python hệ thống (/usr/bin/python3), không dùng venv.
"""
import os
import sys
import time

import cv2
import numpy as np


# Trời tối: camera được phép giảm tới bấy nhiêu khung/giây để phơi sáng lâu hơn.
# 8 fps = 125 ms/khung: đủ chỗ cho chế độ phơi sáng dài (120 ms) khi bật tăng sáng; chớp mắt (100-300 ms)
# vẫn lọt 1-2 khung. Chế độ thường camera chỉ phơi tối đa ~66 ms nên vẫn chạy 15 fps như cũ.
LOWLIGHT_MIN_FPS = float(os.environ.get("CAMERA_LOWLIGHT_MIN_FPS", "8"))


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


class CsiCamera:
    """Camera CSI qua Picamera2, giả lập giao diện cv2.VideoCapture."""

    def __init__(self, width: int, height: int, fps=None, camera_num: int = 0,
                 hflip: bool = False, vflip: bool = False):
        from picamera2 import Picamera2
        from libcamera import Transform

        self._frame = None
        self._cam = None

        cams = Picamera2.global_camera_info()
        if camera_num >= len(cams):
            raise RuntimeError(
                f"Không thấy camera CSI số {camera_num} (libcamera thấy {len(cams)} camera). "
                "Kiểm tra cáp 22 pin (mặt tiếp xúc, chốt khoá), rồi chạy: rpicam-hello --list-cameras")

        cam = Picamera2(camera_num)
        controls = {}
        if fps:
            # Sáng: tối đa `fps` khung/giây (đỡ CPU). Tối: cho phép chậm xuống LOWLIGHT_MIN_FPS để mỗi khung
            # phơi sáng lâu hơn (15 fps -> tối đa 66 ms; 10 fps -> 100 ms) => ảnh sáng hơn, ít nhiễu hơn.
            min_fps = min(float(fps), LOWLIGHT_MIN_FPS)
            controls["FrameDurationLimits"] = (int(1_000_000 / fps), int(1_000_000 / min_fps))
        # "RGB888" của libcamera lưu theo thứ tự B,G,R -> dùng thẳng với OpenCV, không cần cvtColor
        config = cam.create_video_configuration(
            main={"size": (int(width), int(height)), "format": "RGB888"},
            transform=Transform(hflip=hflip, vflip=vflip),
            buffer_count=4,
            controls=controls,
        )
        cam.configure(config)
        cam.start()

        # Camera Module 3 (IMX708) có lấy nét tự động: bật lấy nét liên tục.
        # Camera lấy nét cố định (v2 IMX219, OV5647...) không có AfMode -> bỏ qua.
        if "AfMode" in cam.camera_controls:
            try:
                from libcamera import controls as lc
                cam.set_controls({"AfMode": lc.AfModeEnum.Continuous})
            except Exception as e:
                print(f"[Camera] Không bật được lấy nét tự động: {e}")

        time.sleep(0.5)   # chờ cân bằng sáng/trắng (AE/AWB) ổn định
        self._cam = cam
        name = cams[camera_num].get("Model", "?")
        print(f"[Camera] CSI{camera_num} ({name}) {width}x{height}"
              f"{f' @{fps} fps' if fps else ''}"
              f"{' hflip' if hflip else ''}{' vflip' if vflip else ''}")

    def isOpened(self) -> bool:
        return self._cam is not None

    # Bù sáng của cảm biến (EV). Dùng cho bộ xử lý ngược sáng: dương = sáng hơn, âm = tối hơn.
    supports_ev = True

    def set_low_light_boost(self, on: bool):
        """Bật: phơi sáng dài (tới ~120 ms, gain 12x thay vì 66 ms, 8x) + đo sáng ưu tiên vùng tối.
        Dùng khi mặt tối mà bù sáng EV đã hết mức (camera đã chạm giới hạn của chế độ thường)."""
        if self._cam is None:
            return
        try:
            from libcamera import controls as lc
            ctrl = {}
            if "AeExposureMode" in self._cam.camera_controls:
                ctrl["AeExposureMode"] = lc.AeExposureModeEnum.Long if on else lc.AeExposureModeEnum.Normal
            if "AeConstraintMode" in self._cam.camera_controls:
                ctrl["AeConstraintMode"] = lc.AeConstraintModeEnum.Shadows if on else lc.AeConstraintModeEnum.Normal
            if ctrl:
                self._cam.set_controls(ctrl)
        except Exception as e:
            print(f"[Camera] Không đổi được chế độ phơi sáng: {e}")

    def set_exposure_value(self, ev: float):
        if self._cam is not None:
            try:
                self._cam.set_controls({"ExposureValue": float(ev)})
            except Exception as e:
                print(f"[Camera] Không đặt được ExposureValue: {e}")

    def grab(self) -> bool:
        """Chờ và lấy khung mới nhất (chặn tới khi camera có khung, giống VideoCapture.grab)."""
        if self._cam is None:
            return False
        try:
            frame = self._cam.capture_array("main")
        except Exception as e:
            print(f"[Camera] Lỗi đọc khung CSI: {e}")
            self._frame = None
            return False
        # Ảnh có thể bị cắt từ bộ đệm có padding -> không liền bộ nhớ; OpenCV vẽ chữ cần mảng liền.
        self._frame = frame if frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame)
        return True

    def retrieve(self):
        frame, self._frame = self._frame, None
        return frame is not None, frame

    def read(self):
        if not self.grab():
            return False, None
        return self.retrieve()

    def set(self, prop_id, value) -> bool:
        return False      # kích thước/fps đã đặt lúc mở; giữ cho code cũ gọi cap.set() không lỗi

    def release(self):
        cam, self._cam = self._cam, None
        if cam is not None:
            try:
                cam.stop()
            finally:
                cam.close()


# ===================== XỬ LÝ ẢNH CHO CAMERA HỒNG NGOẠI =====================
# Camera OV5647 nhìn đêm: KHÔNG có kính lọc IR + 2 đèn IR tự bật khi tối (cảm biến quang trên bo đèn,
# code không điều khiển được). Ban ngày ảnh ám hồng, ban đêm ảnh gần như đen trắng.
# -> Ảnh đưa vào AI (nhận diện, MediaPipe, ĐĂNG KÝ mặt) luôn là ảnh xám + tăng tương phản cục bộ (CLAHE),
#    để ngày/đêm cùng một dạng ảnh. Đăng ký và nhận diện PHẢI dùng chung hàm này.
# FACE_IR_MODE=gray (mặc định) | off (giữ ảnh màu như webcam cũ)
FACE_IR_MODE = os.environ.get("FACE_IR_MODE", "gray").strip().lower()
IR_CLAHE_CLIP = 2.0          # mức tăng tương phản (cao hơn = rõ hơn nhưng nhiễu hạt nhiều hơn)
IR_CLAHE_TILES = (8, 8)
IR_SATURATION_MAX = 18       # độ bão hoà màu trung bình < 18/255 -> coi là ảnh hồng ngoại (đèn IR đang chiếu)

_clahe = cv2.createCLAHE(clipLimit=IR_CLAHE_CLIP, tileGridSize=IR_CLAHE_TILES)


_gamma_luts = {}


def _gamma_lut(gamma: float):
    key = round(gamma, 2)
    lut = _gamma_luts.get(key)
    if lut is None:
        lut = np.clip(((np.arange(256) / 255.0) ** key) * 255.0, 0, 255).astype(np.uint8)
        _gamma_luts[key] = lut
    return lut


DARK_MEAN = 70               # độ sáng trung bình khung < 70/255 -> coi là thiếu sáng
_clahe_dark = cv2.createCLAHE(clipLimit=3.0, tileGridSize=IR_CLAHE_TILES)


def prepare_for_ai(frame, gamma: float = 1.0):
    """Ảnh BGR -> ảnh đưa vào InsightFace/MediaPipe (vẫn 3 kênh BGR để model dùng được).
    gamma < 1 làm sáng vùng tối (do BacklightCompensator tính khi mặt bị ngược sáng)."""
    if abs(gamma - 1.0) >= 0.02:
        frame = cv2.LUT(frame, _gamma_lut(gamma))
    if FACE_IR_MODE == "off":
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < DARK_MEAN:
        # Thiếu sáng: ảnh nhiễu hạt (gain cao). Lọc nhiễu nhẹ giữ cạnh rồi tăng tương phản mạnh hơn,
        # nếu không CLAHE sẽ khuếch đại luôn cả nhiễu làm hỏng điểm mốc mắt/mũi.
        gray = cv2.bilateralFilter(gray, 5, 25, 5)
        gray = _clahe_dark.apply(gray)
    else:
        gray = _clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ===================== XỬ LÝ NGƯỢC SÁNG =====================
# Người đứng trước nền sáng (cửa mở ra ngoài trời, cửa sổ) -> camera đo sáng theo nền -> mặt tối đen.
# Ngược lại ban đêm đứng sát đèn IR -> mặt cháy trắng.
# Cách xử lý (giống "face auto-exposure" của camera an ninh):
#   1. Đo độ sáng NGAY TRÊN MẶT (khung mặt AI vừa tìm được), chưa thấy mặt thì đo vùng giữa khung hình.
#   2. Camera CSI: chỉnh dần bù sáng ExposureValue của cảm biến để mặt về độ sáng mục tiêu.
#   3. Đã bù hết mức (hoặc webcam USB không chỉnh được) mà mặt vẫn tối -> gamma phần mềm cho ảnh AI.
#   4. Không còn mặt/chuyển động một lúc -> trả bù sáng về 0.
BACKLIGHT_ENABLED = os.environ.get("BACKLIGHT_COMP", "1").strip().lower() not in ("0", "false", "off")
BL_FACE_TARGET = 120         # độ sáng mục tiêu trên mặt (0..255)
BL_DEADBAND = 22             # lệch trong ±22 thì không chỉnh (tránh chập chờn)
BL_INTERVAL = 0.4            # giây giữa 2 lần đo độ sáng mặt
BL_SETTLE_SECONDS = 1.2      # sau mỗi lần chỉnh camera, chờ bấy nhiêu giây cho camera sáng/tối hẳn rồi mới đo lại
BL_EV_MIN, BL_EV_MAX = -1.5, 2.5   # giới hạn bù sáng cảm biến (EV)
BL_EV_STEP_MAX = 1.5         # mỗi lần chỉnh tối đa 1.5 EV (có chờ ổn định nên dám bước lớn)
BL_GAMMA_MIN = 0.5           # gamma phần mềm mạnh nhất (nhỏ hơn = sáng hơn nhưng nhiễu hơn)
BL_RESET_SECONDS = 6.0       # không thấy mặt bấy lâu -> trả bù sáng về 0
# Vùng giữa khung (tỉ lệ 0..1) dùng để đo khi CHƯA thấy mặt: chỗ người thường đứng trước cửa
BL_CENTER_ROI = (0.25, 0.15, 0.75, 0.85)
BL_BRIGHT_BG_FRAC = 0.12     # >12% điểm ảnh gần trắng (>235) mà giữa khung tối -> coi là ngược sáng


class BacklightCompensator:
    def __init__(self, cap):
        self.cap = cap
        self.can_ev = bool(getattr(cap, "supports_ev", False))
        self.boost = False        # đang bật phơi sáng dài + ưu tiên vùng tối?
        self.last_luma = None     # độ sáng mặt/giữa khung đo gần nhất (để hiển thị)
        self.settle_until = 0.0   # đang chờ camera ổn định sau lần chỉnh gần nhất
        self._now = 0.0
        self.ev = 0.0
        self.gamma = 1.0
        self.last_adjust = 0.0
        self.last_face_t = 0.0
        self.state = "normal"

    @staticmethod
    def _face_box(ops):
        """Khung mặt lớn nhất trong danh sách vẽ của DoorController (kiểu ("box", x1, y1, x2, y2, ...))."""
        best, best_area = None, 0
        for op in ops or ():
            if op and op[0] == "box":
                x1, y1, x2, y2 = op[1:5]
                area = (x2 - x1) * (y2 - y1)
                if area > best_area:
                    best, best_area = (x1, y1, x2, y2), area
        return best

    @staticmethod
    def _luma(gray, box):
        h, w = gray.shape
        x1, y1, x2, y2 = box
        # Thu nhỏ khung 20% mỗi bên: chỉ lấy da mặt, bỏ tóc/nền lọt vào khung
        dx, dy = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
        x1, x2 = max(0, x1 + dx), min(w, x2 - dx)
        y1, y2 = max(0, y1 + dy), min(h, y2 - dy)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        return float(gray[y1:y2, x1:x2].mean())

    def _set_boost(self, on):
        if self.can_ev and on != self.boost:
            self.boost = on
            self.cap.set_low_light_boost(on)
            self.settle_until = self._now + BL_SETTLE_SECONDS

    def _reset(self):
        if self.can_ev:
            self._set_ev(0.0)
            self._set_boost(False)
        self.gamma = 1.0
        self._log("normal", "trả về bình thường")

    def _set_ev(self, ev):
        ev = max(BL_EV_MIN, min(BL_EV_MAX, round(ev * 4) / 4))   # bước 0.25 EV
        if ev != self.ev:
            self.ev = ev
            self.cap.set_exposure_value(ev)
            self.settle_until = self._now + BL_SETTLE_SECONDS

    def update(self, frame, ops, now, hold=False):
        """Gọi sau mỗi khung AI đã xử lý. hold=True (đang xác minh chớp mắt): giữ nguyên mức hiện tại."""
        if not BACKLIGHT_ENABLED or hold or now - self.last_adjust < BL_INTERVAL:
            return
        self.last_adjust = now
        self._now = now

        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sx, sy = 160 / frame.shape[1], 120 / frame.shape[0]

        box = self._face_box(ops)
        if box is not None:
            self.last_face_t = now
            luma = self._luma(gray, (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)))
            source = "mặt"
        else:
            # Chưa thấy mặt: chỉ bù khi khung hình RÕ RÀNG là ngược sáng (nền cháy trắng + giữa tối),
            # để mặt tối quá không dò được vẫn có cơ hội được kéo sáng lên.
            rx1, ry1, rx2, ry2 = BL_CENTER_ROI
            center = (int(rx1 * 160), int(ry1 * 120), int(rx2 * 160), int(ry2 * 120))
            x1, y1, x2, y2 = center
            roi = gray[y1:y2, x1:x2]
            subject = roi[roi < 230]          # bỏ phần nền cháy trắng, chỉ đo phần người/vật ở giữa
            luma = float(subject.mean()) if subject.size >= roi.size * 0.1 else None
            bright_frac = float((gray > 235).mean())
            if luma is None or not (bright_frac > BL_BRIGHT_BG_FRAC and luma < BL_FACE_TARGET - BL_DEADBAND):
                luma = None
            source = "giữa khung"

        if luma is None:
            # Không mặt, không ngược sáng: lâu rồi thì trả về bình thường
            if now - self.last_face_t > BL_RESET_SECONDS and (self.ev != 0.0 or self.gamma != 1.0 or self.boost):
                self._reset()
            return

        luma = max(luma, 1.0)
        self.last_luma = luma
        err = BL_FACE_TARGET - luma

        # Camera cần ~1 s để thật sự sáng/tối đi sau mỗi lần chỉnh: chưa ổn định thì CHƯA quyết định gì,
        # nếu không sẽ tưởng chỉnh vô tác dụng và đẩy lên hết mức chỉ trong 2 giây.
        if now < self.settle_until:
            return
        if abs(err) <= BL_DEADBAND:
            return
        self._now = now

        # Mặt đã quá sáng mà đang phơi sáng dài -> tắt phơi sáng dài trước, rồi mới hạ EV
        if err < 0 and self.boost:
            self._set_boost(False)
            self._log("bright", f"{source} sáng {luma:.0f}/255 -> tắt phơi sáng dài")
            return
        # Mặt sáng lên rồi thì nới gamma về 1 trước khi hạ EV
        if err < 0 and self.gamma < 1.0:
            self.gamma = min(1.0, self.gamma + 0.15)
            return

        # 1. Bù sáng ở cảm biến: mỗi 1 EV = gấp đôi độ sáng -> log2(mục tiêu / hiện tại).
        #    Chỉ chuyển sang bước sau khi EV ĐÃ ở giới hạn và đã chờ camera ổn định mà vẫn chưa đạt.
        if self.can_ev:
            at_limit = self.ev >= BL_EV_MAX if err > 0 else self.ev <= BL_EV_MIN
            if not at_limit:
                step = float(np.clip(np.log2(BL_FACE_TARGET / luma) * 0.8, -BL_EV_STEP_MAX, BL_EV_STEP_MAX))
                self._set_ev(self.ev + step)
                self._log("dark" if err > 0 else "bright",
                          f"{source} sáng {luma:.0f}/255 -> bù sáng camera EV {self.ev:+.2f}")
                return
            if err < 0:
                return            # đã giảm hết mức, không làm gì thêm

        # 2. EV đã hết mức (và đã chờ) mà vẫn tối = camera chạm giới hạn chế độ thường (phòng thiếu sáng)
        #    -> bật phơi sáng dài + ưu tiên vùng tối, chờ camera ổn định rồi mới xét tiếp
        if err > 0 and self.can_ev and not self.boost:
            self._set_boost(True)
            self._log("boost", f"{source} sáng {luma:.0f}/255, bù sáng đã hết mức -> bật phơi sáng dài")
            return

        # 3. Vẫn tối (hoặc webcam USB): gamma phần mềm cho ảnh AI (chỉ làm sáng)
        if err > 0:
            g = float(np.log(BL_FACE_TARGET / 255.0) / np.log(luma / 255.0)) if luma < 255 else 1.0
            self.gamma = max(BL_GAMMA_MIN, min(1.0, g))
            self._log("gamma", f"{source} sáng {luma:.0f}/255 -> thêm gamma {self.gamma:.2f}")

    def status(self) -> str:
        """Một dòng trạng thái để vẽ lên stream (STREAM_VIEW=ai)."""
        luma = "-" if self.last_luma is None else f"{self.last_luma:.0f}"
        return (f"mat {luma}/255  EV {self.ev:+.2f}  {'PHOI LAU' if self.boost else ''}"
                f"  gamma {self.gamma:.2f}  [{self.state}]")

    def relax(self, now):
        """Gọi khi hệ thống đang ngủ (không có chuyển động): đủ lâu không thấy mặt thì trả bù sáng về 0."""
        self._now = now
        if (BACKLIGHT_ENABLED and now - self.last_face_t > BL_RESET_SECONDS
                and (self.ev != 0.0 or self.gamma != 1.0 or self.boost)):
            self._reset()

    def _log(self, state, msg):
        if state != self.state:
            self.state = state
            print(f"[Ngược sáng] {msg}")


def is_ir_scene(frame) -> bool:
    """True nếu khung gần như không màu = đang chạy bằng đèn hồng ngoại (ban đêm)."""
    small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Bỏ vùng cháy trắng (nền sau lưng khi bù ngược sáng) và vùng đen kịt: ở đó màu nào cũng thành xám,
    # nếu tính vào thì ảnh ban ngày ngược sáng bị nhận nhầm là ảnh hồng ngoại.
    usable = (hsv[:, :, 2] > 30) & (hsv[:, :, 2] < 235)
    if int(usable.sum()) < usable.size * 0.1:
        return False
    return float(hsv[:, :, 1][usable].mean()) < IR_SATURATION_MAX


def _parse_csi(src: str):
    """'csi' -> 0, 'csi1' -> 1, khác -> None."""
    s = src.strip().lower()
    for prefix in ("csi", "picam", "picamera"):
        if s.startswith(prefix):
            rest = s[len(prefix):]
            if rest == "":
                return 0
            if rest.isdigit():
                return int(rest)
    return None


def open_camera(source, width: int = 640, height: int = 480, fps=None):
    """Mở camera theo `source` (xem đầu file). Không mở được -> RuntimeError."""
    src = str(source).strip()

    csi_num = _parse_csi(src)
    if csi_num is not None:
        try:
            return CsiCamera(width, height, fps=fps, camera_num=csi_num,
                             hflip=_env_flag("CAMERA_HFLIP"), vflip=_env_flag("CAMERA_VFLIP"))
        except ImportError as e:
            raise RuntimeError(
                f"Thiếu Picamera2 ({e}). Cài: sudo apt install -y python3-picamera2 "
                "và chạy bằng /usr/bin/python3 (không dùng venv)") from e

    if src.isdigit():
        index = int(src)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        elif sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
    else:
        cap = cv2.VideoCapture(src)   # URL stream

    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video: {src}")
    print(f"[Camera] Nguồn OpenCV: {src}")
    return cap
