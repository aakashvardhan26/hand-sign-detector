"""
db_build.py  —  Hand Sign Database Builder
===========================================
Run this ONCE before using app.py with the database.

HOW TO USE:
  1. Run:  python db_build.py
  2. A webcam window opens showing your hand landmarks.
  3. The script cycles through every sign: A-Z, 0-9, gestures.
  4. Hold the correct hand shape steady inside the GREEN BORDER.
  5. Press SPACE 5 times — each press saves one sample.
  6. A flash message confirms each capture.
  7. Press S to skip a sign.  Press Q to quit early.
  8. When done, gestures.db is created in the same folder.

Re-run any time to re-record specific signs.
Stores 5 SEPARATE samples per sign (not averaged) for better matching.

IMPORTANT: Uses the MediaPipe Tasks API — identical to app.py so
           landmark vectors are guaranteed compatible.
"""

import cv2
import mediapipe as mp
import numpy as np
import sqlite3
import os
import sys
import time

# ── MediaPipe Tasks API (same as app.py — guarantees format compatibility) ────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode

# ── Paths — abspath so script works from any working directory ────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
DB_PATH    = os.path.join(_HERE, "gestures.db")
MODEL_PATH = os.path.join(_HERE, "hand_landmarker.task")

ALL_SIGNS = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z",
    "0","1","2","3","4","5","6","7","8","9",
    "Thumbs Up","Peace","Open Palm",
]

SAMPLES_PER_SIGN = 5
FLASH_DURATION   = 0.45   # seconds

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


# ── Database ──────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH, timeout=5)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS gestures (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            label      TEXT    NOT NULL,
            sample_idx INTEGER NOT NULL DEFAULT 0,
            landmarks  BLOB    NOT NULL
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_label ON gestures(label)")
    conn.commit()
    conn.close()


def save_samples(label, vectors):
    """Replace all samples for label with new ones."""
    conn = sqlite3.connect(DB_PATH, timeout=5)
    c = conn.cursor()
    c.execute("DELETE FROM gestures WHERE label = ?", (label,))
    for idx, vec in enumerate(vectors):
        c.execute(
            "INSERT INTO gestures (label, sample_idx, landmarks) VALUES (?,?,?)",
            (label, idx, vec.tobytes())
        )
    conn.commit()
    conn.close()


def count_recorded():
    if not os.path.exists(DB_PATH):
        return 0
    conn = sqlite3.connect(DB_PATH, timeout=5)
    c = conn.cursor()
    c.execute("SELECT COUNT(DISTINCT label) FROM gestures")
    n = c.fetchone()[0]
    conn.close()
    return n


def already_recorded(label):
    if not os.path.exists(DB_PATH):
        return False
    conn = sqlite3.connect(DB_PATH, timeout=5)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM gestures WHERE label = ?", (label,))
    n = c.fetchone()[0]
    conn.close()
    return n > 0


# ── Landmark normalisation — IDENTICAL to app.py ─────────────────────────────

def landmarks_to_vector(landmarks_list):
    """
    MediaPipe Tasks API landmark list → normalised float32 array (63,).
    Wrist = origin.  Scale = wrist-to-middle-MCP distance.
    Must stay byte-for-byte identical to app.py's version.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks_list],
                   dtype=np.float32)
    pts -= pts[0]
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts  /= scale
    return pts.flatten()


# ── Drawing ───────────────────────────────────────────────────────────────────

def draw_hand(frame, landmarks_list, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks_list]
    for (a, b) in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 120), 2, cv2.LINE_AA)
    for idx, (px, py) in enumerate(pts):
        tip   = idx in (4, 8, 12, 16, 20)
        r     = 6 if tip else 4
        color = (0, 255, 160) if tip else (255, 255, 255)
        cv2.circle(frame, (px, py), r,     color,     -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), r + 1, (0, 0, 0),  1, cv2.LINE_AA)


def draw_ui(frame, sign, n_samples, recorded, flash, flash_end):
    h, w = frame.shape[:2]

    # Top bar
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 96), (12, 12, 18), -1)
    cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)

    cv2.putText(frame, f"Sign: {sign}", (16, 36),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, (0, 230, 130), 2, cv2.LINE_AA)

    bx, by, bw = 16, 54, 220
    cv2.rectangle(frame, (bx, by), (bx + bw, by + 14), (45, 45, 50), -1)
    filled = int(bw * n_samples / SAMPLES_PER_SIGN)
    if filled > 0:
        cv2.rectangle(frame, (bx, by), (bx + filled, by + 14), (0, 200, 100), -1)
    cv2.putText(frame, f"{n_samples}/{SAMPLES_PER_SIGN} samples",
                (bx + bw + 10, by + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (170, 170, 180), 1, cv2.LINE_AA)

    cv2.putText(frame, f"Progress: {recorded}/{len(ALL_SIGNS)} signs saved",
                (16, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 110, 130), 1, cv2.LINE_AA)

    # Flash confirmation
    if flash and time.time() < flash_end:
        fs = 1.1
        (fw, fh), _ = cv2.getTextSize(flash, cv2.FONT_HERSHEY_DUPLEX, fs, 2)
        fx, fy = (w - fw) // 2, h // 2 + 20
        pad = 14
        ov2 = frame.copy()
        cv2.rectangle(ov2, (fx-pad, fy-fh-pad), (fx+fw+pad, fy+pad), (0, 40, 20), -1)
        cv2.addWeighted(ov2, 0.72, frame, 0.28, 0, frame)
        cv2.putText(frame, flash, (fx, fy),
                    cv2.FONT_HERSHEY_DUPLEX, fs, (0, 230, 100), 2, cv2.LINE_AA)

    # Bottom bar
    ov3 = frame.copy()
    cv2.rectangle(ov3, (0, h-42), (w, h), (12, 12, 18), -1)
    cv2.addWeighted(ov3, 0.78, frame, 0.22, 0, frame)
    cv2.putText(frame, "SPACE = capture sample     S = skip sign     Q = quit",
                (12, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 170), 1, cv2.LINE_AA)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at:\n  {MODEL_PATH}")
        print("Run  python setup.py  first to download it.")
        sys.exit(1)

    init_db()

    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        sys.exit(1)

    recorded  = count_recorded()
    flash     = ""
    flash_end = 0.0
    sign_idx  = 0

    print(f"\n{'─'*52}")
    print(f"  Hand Sign DB Builder  —  {len(ALL_SIGNS)} signs total")
    print(f"  Already recorded: {recorded}")
    print(f"{'─'*52}")

    while sign_idx < len(ALL_SIGNS):
        current = ALL_SIGNS[sign_idx]
        samples = []
        print(f"\n[{sign_idx+1}/{len(ALL_SIGNS)}]  Sign: {current}")

        while len(samples) < SAMPLES_PER_SIGN:
            ret, frame = cap.read()
            if not ret:
                break

            frame  = cv2.flip(frame, 1)
            h, w   = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)

            hand_detected = False
            lm_found      = None

            if result.hand_landmarks:
                for lm_list in result.hand_landmarks:
                    draw_hand(frame, lm_list, w, h)
                    hand_detected = True
                    lm_found      = lm_list

            # Border colour: green = hand visible, dim = no hand
            border = (0, 200, 80) if hand_detected else (55, 55, 70)
            cv2.rectangle(frame, (4, 4), (w-4, h-4), border, 2)

            draw_ui(frame, current, len(samples), recorded, flash, flash_end)
            cv2.imshow("Hand Sign DB Builder", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("Quit — saved signs are kept.")
                cap.release(); cv2.destroyAllWindows(); detector.close()
                return

            elif key == ord('s'):
                print(f"  Skipped: {current}")
                sign_idx += 1
                break

            elif key == ord(' '):
                if not hand_detected or lm_found is None:
                    print("  ⚠  No hand in frame.")
                    flash     = "No hand detected!"
                    flash_end = time.time() + 0.7
                    continue

                vec = landmarks_to_vector(lm_found)
                samples.append(vec)
                n = len(samples)
                print(f"  ✓ Sample {n}/{SAMPLES_PER_SIGN}")
                flash     = f"✓ Sample {n}/{SAMPLES_PER_SIGN}"
                flash_end = time.time() + FLASH_DURATION

        else:
            # All 5 samples collected
            save_samples(current, samples)
            recorded  = count_recorded()
            flash     = f"✅ Saved: {current}"
            flash_end = time.time() + 1.0
            print(f"  ✅ Saved '{current}' to DB.")

            # Hold the saved-flash visible for 1 second before advancing
            deadline = time.time() + 1.0
            while time.time() < deadline:
                ret2, f2 = cap.read()
                if ret2:
                    f2 = cv2.flip(f2, 1)
                    draw_ui(f2, current, SAMPLES_PER_SIGN, recorded, flash, flash_end)
                    cv2.imshow("Hand Sign DB Builder", f2)
                    cv2.waitKey(1)

            sign_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    print(f"\n{'─'*52}")
    print(f"  ✅ Done!  {count_recorded()}/{len(ALL_SIGNS)} signs recorded.")
    print(f"  DB: {DB_PATH}")
    print(f"  Next step:  python app.py")
    print(f"{'─'*52}\n")


if __name__ == "__main__":
    main()
