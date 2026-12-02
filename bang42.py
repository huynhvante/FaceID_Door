"""
bang42.py - Tính số liệu Bảng 4.2 (nhận diện khuôn mặt mở cửa) từ thư mục log của ghi_log.sh.

Dùng (trên Pi):
    python3 bang42.py ~/code/log/FACE-SANG-01 ~/code/log/FACE-NGUOCSANG-01 ~/code/log/FACE-DEM-01 ...
    python3 bang42.py ~/code/log/FACE-SANG-01:20      # ":20" = N do bạn tự đếm (số lượt đã thử)

Mỗi thư mục cần 2 file do ghi_log.sh tạo: journal.log và face.csv.
  N          : số lượt thử. Mặc định = số phiên xác minh tìm thấy trong log; lượt nào camera KHÔNG nhận ra
               người thì không có phiên -> nên ghi N tự đếm bằng ":N" cho đúng.
  TP         : số lượt mở cửa đúng (status UNLOCKED trong face.csv).
  Cosine     : điểm Cosine (đã gộp nhiều khung) của các lượt mở đúng, trung bình ± độ lệch chuẩn.
  t_phiên    : từ lúc bắt đầu xác minh ("Hãy nhìn thẳng") đến lúc xác thực xong, trung bình ± SD (giây).
  t_chốt     : từ lúc xác thực xong (face_door) đến lúc gateway quay servo xong "[DOOR] Mở khoá bởi: face" (ms).
"""
import csv
import os
import re
import statistics as st
import sys
from datetime import datetime

TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+[+-]\d{2}:?\d{2})\s")


def _ts(line):
    m = TS_RE.match(line)
    if not m:
        return None
    s = m.group(1)
    if re.search(r"[+-]\d{4}$", s):                 # +0700 -> +07:00 cho fromisoformat
        s = s[:-2] + ":" + s[-2:]
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _ms(xs, scale=1.0, fmt="{:.2f}"):
    if not xs:
        return "-"
    xs = [x * scale for x in xs]
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    return f"{fmt.format(st.mean(xs))} ± {fmt.format(sd)}"


def analyse(folder):
    jpath, cpath = os.path.join(folder, "journal.log"), os.path.join(folder, "face.csv")
    sessions, t_sess, t_lock = 0, [], []
    start = ok_t = None
    challenges = 0
    if os.path.exists(jpath):
        with open(jpath, encoding="utf-8", errors="replace") as f:
            for line in f:
                t = _ts(line)
                if t is None:
                    continue
                if "[Verify] Hãy nhìn thẳng" in line:
                    sessions += 1
                    start, ok_t = t, None
                elif "Thử thách quay mặt" in line:
                    challenges += 1
                elif "xác thực thành công" in line and start is not None:
                    ok_t = t
                    t_sess.append(t - start)
                    start = None
                elif ("[FAIL]" in line or "[GIẢ MẠO]" in line or "[Huỷ]" in line) and start is not None:
                    start = None
                elif "[DOOR] Mở khoá bởi: face" in line and ok_t is not None:
                    if 0 <= t - ok_t < 5:
                        t_lock.append(t - ok_t)
                    ok_t = None
    tp, scores, statuses = 0, [], {}
    if os.path.exists(cpath):
        with open(cpath, encoding="utf-8", errors="replace") as f:
            for row in csv.reader(f):
                if len(row) < 5 or row[0] == "timestamp":
                    continue
                statuses[row[4]] = statuses.get(row[4], 0) + 1
                if row[4] == "UNLOCKED":
                    tp += 1
                    try:
                        scores.append(float(row[2]))
                    except ValueError:
                        pass
    return {"sessions": sessions, "tp": tp, "scores": scores, "t_sess": t_sess, "t_lock": t_lock,
            "statuses": statuses, "challenges": challenges}


def main(args):
    if not args:
        print(__doc__)
        return
    rows, all_ = [], {"n": 0, "tp": 0, "scores": [], "t_sess": [], "t_lock": []}
    for a in args:
        folder, _, n_manual = a.partition(":")
        folder = os.path.expanduser(folder.rstrip("/"))
        r = analyse(folder)
        n = int(n_manual) if n_manual.isdigit() else r["sessions"]
        rows.append((os.path.basename(folder), n, r))
        all_["n"] += n
        all_["tp"] += r["tp"]
        for k in ("scores", "t_sess", "t_lock"):
            all_[k] += r[k]

    head = f"{'Kịch bản':<22}{'N':>4}{'Cosine TB ± SD':>18}{'TP/N (%)':>16}{'t_phiên (s)':>16}{'t_chốt (ms)':>16}"
    print(head)
    print("-" * len(head))
    for name, n, r in rows:
        pct = f"{r['tp']}/{n} ({100 * r['tp'] / n:.0f}%)" if n else f"{r['tp']}/?"
        print(f"{name:<22}{n:>4}{_ms(r['scores'], fmt='{:.3f}'):>18}{pct:>16}"
              f"{_ms(r['t_sess']):>16}{_ms(r['t_lock'], 1000, '{:.0f}'):>16}")
    n = all_["n"]
    pct = f"{all_['tp']}/{n} ({100 * all_['tp'] / n:.0f}%)" if n else "-"
    print("-" * len(head))
    print(f"{'TỔNG HỢP':<22}{n:>4}{_ms(all_['scores'], fmt='{:.3f}'):>18}{pct:>16}"
          f"{_ms(all_['t_sess']):>16}{_ms(all_['t_lock'], 1000, '{:.0f}'):>16}")
    print()
    for name, n, r in rows:
        extra = f", thử thách quay mặt {r['challenges']} lần" if r["challenges"] else ""
        print(f"{name}: kết quả từng lượt {r['statuses']}{extra}")


if __name__ == "__main__":
    main(sys.argv[1:])
