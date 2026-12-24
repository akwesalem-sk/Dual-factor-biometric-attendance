#!/usr/bin/env python3
"""
Entrance (Face) + Exit (Fingerprint) + OLED attendance system (ESP32-S3 Wi-Fi).

Commands
  python attendance.py enroll                 build face signatures from photos/
  python attendance.py run                    live face check-in + fingerprint check-out
  python attendance.py run --ip 172.20.10.7   override ESP32-S3 IP if hotspot DHCP changes
  python attendance.py report                 rewrite and print the attendance sheet
"""
import argparse
import csv
import json
import re
import sqlite3
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------- settings
BASE = Path(__file__).resolve().parent
PHOTOS_DIR = BASE / "photos"
SHEETS_DIR = BASE / "sheets"
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
STUDENTS_CSV = BASE / "students.csv"
DB_PATH = DATA_DIR / "attendance.db"
EMB_PATH = DATA_DIR / "embeddings.npz"

DETECTOR_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
MODEL_URLS = {
    DETECTOR_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/"
                   "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_PATH: "https://github.com/opencv/opencv_zoo/raw/main/models/"
                     "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

DEFAULT_ESP_IP = "172.20.10.7"

MATCH_THRESHOLD = 0.363   # cosine similarity needed to accept a face match
CONFIRM_FRAMES = 3        # frames in a row a face must match for entrance
MIN_FACE_PX = 80          # faces narrower than this are ignored (too far away)
DETECT_SCORE = 0.8        # face detector confidence
FP_POLL_SEC = 1.0         # background poll interval for exit fingerprint sensor
OLED_HOLD_SEC = 3.5       # seconds to show status alerts before returning to idle


# ------------------------------------------------------------------- helpers
def norm_reg(text):
    """Reg numbers are matched ignoring case, spaces and / (not allowed in file names)."""
    return re.sub(r"[\s/\\]+", "-", text.strip()).upper()


def scan_fingerprint(url):
    """Poll the ESP32-S3 fingerprint endpoint."""
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"status": "offline"}


class OledNotifier:
    """Updates the ESP32-S3 OLED asynchronously and resets to idle after a hold time."""
    def __init__(self, base_url, idle_l1="ATTENDANCE READY", idle_l2="SCAN FACE OR FP"):
        self.base_url = base_url
        self.idle_l1 = idle_l1[:21]
        self.idle_l2 = idle_l2[:21]
        self._lock = threading.Lock()
        self._pending = None
        self._reset_at = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()
        self.show(self.idle_l1, self.idle_l2, hold=0)

    def stop(self):
        self._stop.set()

    def show(self, line1, line2="", hold=OLED_HOLD_SEC):
        l1 = (line1 or "")[:21]
        l2 = (line2 or "")[:21]
        with self._lock:
            self._pending = (l1, l2)
            self._reset_at = (time.time() + hold) if hold and hold > 0 else None

    def _send(self, l1, l2):
        if not self.base_url:
            return
        qs = urllib.parse.urlencode({"l1": l1, "l2": l2})
        try:
            with urllib.request.urlopen(f"{self.base_url}?{qs}", timeout=1.0):
                pass
        except Exception:
            pass

    def _loop(self):
        while not self._stop.is_set():
            msg = None
            with self._lock:
                if self._pending is not None:
                    msg = self._pending
                    self._pending = None
                elif self._reset_at is not None and time.time() >= self._reset_at:
                    self._reset_at = None
                    msg = (self.idle_l1, self.idle_l2)
            if msg is not None:
                self._send(*msg)
            self._stop.wait(0.1)


class FingerprintPoller:
    """Polls /fp/scan in a background thread so the camera stream never freezes."""
    def __init__(self, url, interval=FP_POLL_SEC):
        self.url = url
        self.interval = interval
        self._lock = threading.Lock()
        self._latest = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            res = scan_fingerprint(self.url)
            if res.get("status") in {"match", "no_match"}:
                with self._lock:
                    self._latest = res
            self._stop.wait(self.interval)

    def pop_event(self):
        with self._lock:
            ev = self._latest
            self._latest = None
            return ev


# ------------------------------------------------------------------- models
def ensure_models():
    MODELS_DIR.mkdir(exist_ok=True)
    for path, url in MODEL_URLS.items():
        if path.exists() and path.stat().st_size > 100_000:
            continue
        print(f"Downloading {path.name} ...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as exc:
            sys.exit(f"Could not download {path.name}: {exc}\n"
                     f"Download it manually from:\n  {url}\n"
                     f"and save it in the 'models' folder.")
        if path.stat().st_size < 100_000:
            path.unlink()
            sys.exit(f"{path.name} did not download correctly. "
                     f"Download it manually from:\n  {url}")


def load_models():
    ensure_models()
    detector = cv2.FaceDetectorYN.create(
        str(DETECTOR_PATH), "", (320, 320), DETECT_SCORE, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_PATH), "")
    return detector, recognizer


def detect_faces(detector, img, max_side=640):
    """Detect faces. Shrinking to 640px max side keeps frame rate fast."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img
    sh, sw = small.shape[:2]
    detector.setInputSize((sw, sh))
    _, faces = detector.detect(small)
    if faces is None:
        return []
    out = []
    for f in faces:
        f = np.array(f, dtype=np.float32)
        f[:14] /= scale
        out.append(f)
    return out


def face_signature(recognizer, img, face):
    aligned = recognizer.alignCrop(img, face)
    vec = recognizer.feature(aligned).flatten().astype(np.float32)
    return vec / (np.linalg.norm(vec) + 1e-9)


# ----------------------------------------------------------------- database
def get_db():
    DATA_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS students (
            reg_no TEXT PRIMARY KEY, name TEXT,
            department TEXT, level TEXT, fp_id INTEGER);
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session TEXT NOT NULL, reg_no TEXT NOT NULL,
            marked_at TEXT NOT NULL, time_out TEXT, confidence REAL,
            UNIQUE(session, reg_no));
    """)
    s_cols = {r[1] for r in conn.execute("PRAGMA table_info(students)")}
    if "fp_id" not in s_cols:
        conn.execute("ALTER TABLE students ADD COLUMN fp_id INTEGER")
    a_cols = {r[1] for r in conn.execute("PRAGMA table_info(attendance)")}
    if "time_out" not in a_cols:
        conn.execute("ALTER TABLE attendance ADD COLUMN time_out TEXT")
    conn.commit()
    return conn


def read_students_csv():
    """students.csv columns: reg_no,name,department,level,fp_id"""
    if not STUDENTS_CSV.exists():
        return {}
    students = {}
    with open(STUDENTS_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            if row.get("reg_no"):
                row["reg_no"] = norm_reg(row["reg_no"])
                students[row["reg_no"]] = row
    return students


def sync_students(conn, students, enrolled_regs):
    """Make sure every enrolled student exists in the database with their fp_id."""
    for reg in enrolled_regs:
        s = students.get(reg, {})
        fp_raw = s.get("fp_id", "")
        fp_id = int(fp_raw) if fp_raw.isdigit() else None
        conn.execute(
            "INSERT INTO students(reg_no,name,department,level,fp_id) VALUES(?,?,?,?,?) "
            "ON CONFLICT(reg_no) DO UPDATE SET name=excluded.name, "
            "department=excluded.department, level=excluded.level, fp_id=excluded.fp_id",
            (reg, s.get("name", reg), s.get("department", ""), s.get("level", ""), fp_id))
    conn.commit()


def mark_entrance(conn, session, reg_no, confidence):
    """Logs check-in (face). Returns True if this is the first check-in in this session."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO attendance(session,reg_no,marked_at,confidence) "
        "VALUES(?,?,?,?)",
        (session, reg_no, datetime.now().isoformat(timespec="seconds"), float(confidence)))
    conn.commit()
    return cur.rowcount == 1


def mark_exit(conn, session, reg_no):
    """Logs check-out (fingerprint) ONLY if entrance already exists and time_out is empty."""
    cur = conn.execute(
        "UPDATE attendance SET time_out=? "
        "WHERE session=? AND reg_no=? AND time_out IS NULL",
        (datetime.now().isoformat(timespec="seconds"), session, reg_no))
    conn.commit()
    return cur.rowcount == 1


def session_rows(conn, session):
    return conn.execute(
        "SELECT s.reg_no, s.name, s.department, s.level, a.marked_at, a.time_out "
        "FROM students s LEFT JOIN attendance a "
        "ON a.reg_no = s.reg_no AND a.session = ? ORDER BY s.reg_no",
        (session,)).fetchall()


def sheet_path(session):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", session)
    return SHEETS_DIR / f"attendance_{safe}.csv"


def write_sheet(conn, session):
    """Rewrite the whole sheet: every student, Status, Time In, and Time Out."""
    SHEETS_DIR.mkdir(exist_ok=True)
    rows = session_rows(conn, session)
    path = sheet_path(session)
    try:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Reg No", "Name", "Department", "Level",
                        "Status", "Time In", "Time Out"])
            for reg, name, dept, level, t_in, t_out in rows:
                if t_in and t_out:
                    status = "Checked Out"
                elif t_in:
                    status = "Checked In"
                else:
                    status = "Absent"
                w.writerow([reg, name, dept, level, status,
                            t_in.replace("T", " ") if t_in else "",
                            t_out.replace("T", " ") if t_out else ""])
        return True
    except PermissionError:
        print(f"[!] Cannot write {path.name} - close it in Excel. "
              f"Attendance is still saved in the database.")
        return False


# ------------------------------------------------------------------- enroll
def cmd_enroll(_args):
    detector, recognizer = load_models()
    students = read_students_csv()
    if not students:
        print("[!] students.csv not found or empty - names will default to reg numbers.")
    PHOTOS_DIR.mkdir(exist_ok=True)

    files = sorted(p for p in PHOTOS_DIR.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if not files:
        sys.exit(f"No photos found. Put photos in: {PHOTOS_DIR}")

    sigs, regs, rejected = [], [], []
    for p in files:
        reg = norm_reg(re.sub(r"__\d+$", "", p.stem))
        img = cv2.imread(str(p))
        if img is None:
            rejected.append((p.name, "cannot open image"))
            continue
        faces = [f for f in detect_faces(detector, img, max_side=960)]
        if len(faces) == 0:
            rejected.append((p.name, "no face found"))
        elif len(faces) > 1:
            rejected.append((p.name, f"{len(faces)} faces found (need exactly one)"))
        elif faces[0][2] < MIN_FACE_PX:
            rejected.append((p.name, "face too small - retake closer"))
        else:
            sigs.append(face_signature(recognizer, img, faces[0]))
            regs.append(reg)

    if not sigs:
        sys.exit("No usable photos. Fix the problems below and retry.\n" +
                 "\n".join(f"  {n}: {why}" for n, why in rejected))

    DATA_DIR.mkdir(exist_ok=True)
    np.savez(EMB_PATH, sigs=np.stack(sigs), regs=np.array(regs))
    conn = get_db()
    sync_students(conn, students, sorted(set(regs)))

    enrolled = sorted(set(regs))
    print(f"\nEnrolled {len(enrolled)} students from {len(sigs)} photos.")
    if rejected:
        print("\nRejected photos (retake these):")
        for name, why in rejected:
            print(f"  {name}: {why}")
    no_photo = sorted(set(students) - set(enrolled))
    if no_photo:
        print("\nIn students.csv but no usable photo:", ", ".join(no_photo))
    unknown = sorted(set(enrolled) - set(students))
    if unknown and students:
        print("\nHave photos but are missing from students.csv:", ", ".join(unknown))


# ---------------------------------------------------------------------- run
class MJPEGStream:
    """Reads the latest MJPEG frame continuously in a thread to prevent lag/drops."""
    def __init__(self, url):
        self.url = url
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        deadline = time.time() + 4.0
        while time.time() < deadline:
            if self._ok:
                break
            time.sleep(0.05)

    def _reader(self):
        while not self._stop.is_set():
            stream = None
            try:
                stream = urllib.request.urlopen(self.url, timeout=5)
                buf = b""
                while not self._stop.is_set():
                    chunk = stream.read(8192)
                    if not chunk:
                        break
                    buf += chunk
                    end = buf.rfind(b"\xff\xd9")
                    if end != -1:
                        start = buf.rfind(b"\xff\xd8", 0, end)
                        if start != -1:
                            jpg = buf[start:end + 2]
                            buf = buf[end + 2:]
                            frame = cv2.imdecode(
                                np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                with self._lock:
                                    self._frame = frame
                                    self._ok = True
                        else:
                            buf = buf[end + 2:]
                    if len(buf) > 200_000:
                        buf = buf[-50_000:]
            except Exception:
                with self._lock:
                    self._ok = False
                time.sleep(0.5)
            finally:
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def isOpened(self):
        return self._ok

    def read(self):
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._stop.set()


def open_source(source):
    if source.isdigit():
        idx = int(source)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == "win32" \
            else cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    return MJPEGStream(source)


def cmd_run(args):
    if not EMB_PATH.exists():
        sys.exit("No face signatures yet. Run:  py attendance.py enroll")
    detector, recognizer = load_models()
    store = np.load(EMB_PATH)
    sigs, regs = store["sigs"], [str(r) for r in store["regs"]]

    stream_url = args.source or f"http://{args.ip}/stream"
    fp_scan_url = f"http://{args.ip}:81/fp/scan"
    oled_url = f"http://{args.ip}:81/oled"

    session = args.session or datetime.now().strftime("%Y-%m-%d")
    conn = get_db()
    sync_students(conn, read_students_csv(), sorted(set(regs)))

    names = {}
    fp_to_reg = {}
    for reg, name, fp_id in conn.execute("SELECT reg_no, name, fp_id FROM students"):
        names[reg] = name
        if fp_id is not None:
            fp_to_reg[int(fp_id)] = reg

    checked_in = set()
    checked_out = set()
    for reg, t_out in conn.execute(
            "SELECT reg_no, time_out FROM attendance WHERE session=?", (session,)):
        checked_in.add(reg)
        if t_out:
            checked_out.add(reg)

    write_sheet(conn, session)
    total = len(names)

    cap = open_source(stream_url)
    if not cap.isOpened():
        sys.exit(f"Cannot open stream ({stream_url}). Close any browser tab viewing /stream and verify IP {args.ip}.")

    oled = OledNotifier(oled_url)
    oled.start()

    fp_poller = FingerprintPoller(fp_scan_url, FP_POLL_SEC)
    fp_poller.start()

    print(f"ESP32 IP: {args.ip}   |   Session: {session}   |   In: {len(checked_in)}/{total}   Out: {len(checked_out)}/{total}")
    print("Entrance = Face Camera   |   Exit = Fingerprint Sensor (requires Entrance first)")
    print("Press  q  in the video window to stop.")

    streak = {}
    banner, banner_color, banner_until = "", (0, 120, 0), 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            seen = set()
            now = cv2.getTickCount() / cv2.getTickFrequency()

            # 1. ENTRANCE: Facial recognition check-in
            for face in detect_faces(detector, frame):
                x, y, w, h = [int(v) for v in face[:4]]
                if w < MIN_FACE_PX:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 255), 2)
                    cv2.putText(frame, "Come closer", (x, max(y - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                    continue
                sig = face_signature(recognizer, frame, face)
                sims = sigs @ sig
                best = int(np.argmax(sims))
                score = float(sims[best])

                if score >= args.threshold:
                    reg = regs[best]
                    name = names.get(reg, reg)
                    seen.add(reg)
                    streak[reg] = streak.get(reg, 0) + 1

                    if reg in checked_out:
                        colour, label = (180, 180, 0), f"{name} - CHECKED OUT"
                    elif reg in checked_in:
                        colour, label = (0, 160, 0), f"{name} - CHECKED IN"
                    else:
                        colour, label = (0, 200, 0), f"{name} ({score:.2f})"
                        if streak[reg] >= CONFIRM_FRAMES:
                            if mark_entrance(conn, session, reg, score):
                                checked_in.add(reg)
                                stamp = datetime.now().strftime("%H:%M:%S")
                                banner = f"ENTRANCE (IN): {name} ({reg}) at {stamp}"
                                banner_color = (0, 130, 0)
                                banner_until = now + 4
                                print(banner)
                                oled.show("CHECKED IN", name.upper())
                                write_sheet(conn, session)
                            label = f"{name} - CHECKED IN"
                else:
                    colour, label = (0, 0, 255), "Unknown"

                cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 2)
                cv2.putText(frame, label, (x, max(y - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

            for reg in list(streak):
                if reg not in seen:
                    streak[reg] = 0

            # 2. EXIT: Non-blocking fingerprint check-out event
            res = fp_poller.pop_event()
            if res:
                st = res.get("status")
                if st == "match":
                    fp_id = res.get("id")
                    reg = fp_to_reg.get(int(fp_id)) if fp_id is not None else None
                    if not reg:
                        banner = f"EXIT DENIED: Unassigned FP ID {fp_id}"
                        banner_color = (0, 0, 180)
                        banner_until = now + 4
                        print(f"[!] {banner}")
                        oled.show("EXIT DENIED", f"UNASSIGNED ID {fp_id}")
                    else:
                        name = names.get(reg, reg)
                        if reg not in checked_in:
                            banner = f"EXIT DENIED: {name} has no entrance record!"
                            banner_color = (0, 0, 180)
                            banner_until = now + 4
                            print(f"[!] {banner}")
                            oled.show("NO ENTRANCE LOG", name.upper())
                        elif reg in checked_out:
                            banner = f"{name} already checked out"
                            banner_color = (140, 100, 0)
                            banner_until = now + 3
                            oled.show("ALREADY OUT", name.upper())
                        else:
                            if mark_exit(conn, session, reg):
                                checked_out.add(reg)
                                stamp = datetime.now().strftime("%H:%M:%S")
                                banner = f"EXIT (OUT): {name} (FP ID {fp_id}) at {stamp}"
                                banner_color = (160, 90, 0)
                                banner_until = now + 4
                                print(banner)
                                oled.show("CHECKED OUT", name.upper())
                                write_sheet(conn, session)
                elif st == "no_match":
                    banner = "EXIT DENIED: Fingerprint not recognized"
                    banner_color = (0, 0, 180)
                    banner_until = now + 3
                    print(f"[!] {banner}")
                    oled.show("EXIT DENIED", "UNKNOWN FINGER")

            if not args.headless:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
                cv2.putText(frame, f"Session {session}   In: {len(checked_in)}/{total}   Out: {len(checked_out)}/{total}",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                if banner and now < banner_until:
                    cv2.rectangle(frame, (0, frame.shape[0] - 40),
                                  (frame.shape[1], frame.shape[0]), banner_color, -1)
                    cv2.putText(frame, banner, (10, frame.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow("Attendance", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        fp_poller.stop()
        oled.show("SESSION ENDED", f"IN:{len(checked_in)} OUT:{len(checked_out)}", hold=0)
        time.sleep(0.3)
        oled.stop()
        cap.release()
        cv2.destroyAllWindows()
        write_sheet(conn, session)
        print(f"\nStopped. In: {len(checked_in)}/{total}, Out: {len(checked_out)}/{total}. Sheet: {sheet_path(session)}")


# ------------------------------------------------------------------- report
def cmd_report(args):
    session = args.session or datetime.now().strftime("%Y-%m-%d")
    conn = get_db()
    rows = session_rows(conn, session)
    write_sheet(conn, session)
    present = sum(1 for r in rows if r[4])
    out_cnt = sum(1 for r in rows if r[5])
    print(f"Session {session}: {present} checked in, {out_cnt} checked out, {len(rows) - present} absent\n")
    for reg, name, _d, _l, t_in, t_out in rows:
        in_str = t_in[11:] if t_in else "--:--:--"
        out_str = t_out[11:] if t_out else "--:--:--"
        status = "Checked Out" if t_out else ("Checked In" if t_in else "Absent")
        print(f"{reg:<18} {name:<26} {status:<13} In: {in_str}  Out: {out_str}")
    print(f"\nSheet saved: {sheet_path(session)}")


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Entrance (Face) + Exit (Fingerprint) attendance")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("enroll", help="build face signatures from photos/")
    r = sub.add_parser("run", help="live entrance (face) and exit (fingerprint)")
    r.add_argument("--ip", default=DEFAULT_ESP_IP,
                   help="ESP32-S3 IP address shown on the OLED (default: 172.20.10.7)")
    r.add_argument("--session", help='session name, e.g. "EEE501-2026-11-24" '
                                     "(default: today's date)")
    r.add_argument("--source", default=None,
                   help="optional camera index (0, 1) or custom stream URL override")
    r.add_argument("--threshold", type=float, default=MATCH_THRESHOLD)
    r.add_argument("--headless", action="store_true", help="no video window")
    p = sub.add_parser("report", help="print and rewrite the attendance sheet")
    p.add_argument("--session")
    args = ap.parse_args()
    {"enroll": cmd_enroll, "run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()