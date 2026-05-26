"""
Real-Time ASL Hand Sign Detection Web App
==========================================
Uses MediaPipe HandLandmarker Tasks API (v0.10+) + SQLite landmark database.

Detection strategy:
  PRIMARY  — DB nearest-neighbour across all stored samples
  FALLBACK — rule-based geometry (when DB has < 5 distinct signs)

Run db_build.py first to record your hand shapes into gestures.db.
Then:  python app.py  →  open http://localhost:5000
"""

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, render_template, jsonify
import math, os, sqlite3, time

app = Flask(__name__)

# ── MediaPipe Tasks API ───────────────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_HERE, "hand_landmarker.task")
DB_PATH    = os.path.join(_HERE, "gestures.db")

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP,  THUMB_TIP  = 1,  2,  3,  4
INDEX_MCP,  INDEX_PIP,  INDEX_DIP,  INDEX_TIP  = 5,  6,  7,  8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9,  10, 11, 12
RING_MCP,   RING_PIP,   RING_DIP,   RING_TIP   = 13, 14, 15, 16
PINKY_MCP,  PINKY_PIP,  PINKY_DIP,  PINKY_TIP  = 17, 18, 19, 20


# ── Database ──────────────────────────────────────────────────────────────────

def load_gesture_db():
    """
    Load all gesture samples from gestures.db.
    Returns list of (label, np.float32 array (63,)).
    Multiple rows per label are all kept — nearest-neighbour checks all of them.
    """
    if not os.path.exists(DB_PATH):
        return []
    try:
        conn = sqlite3.connect(DB_PATH, timeout=5)
        c = conn.cursor()
        c.execute("SELECT label, landmarks FROM gestures ORDER BY label, sample_idx")
        rows = c.fetchall()
        conn.close()
        return [(lbl, np.frombuffer(blob, dtype=np.float32).copy())
                for lbl, blob in rows]
    except Exception as e:
        print(f"[DB] Load error: {e}")
        return []


def count_distinct_labels(gesture_db):
    return len({lbl for lbl, _ in gesture_db})


# Load at startup
GESTURE_DB  = load_gesture_db()
print(f"[DB] Loaded {len(GESTURE_DB)} sample(s) "
      f"({count_distinct_labels(GESTURE_DB)} distinct sign(s)).")


# ── Landmark normalisation — IDENTICAL to db_build.py ────────────────────────

def landmarks_to_vector(landmarks_list):
    """
    MediaPipe Tasks API landmark list → normalised float32 (63,).
    Wrist = origin.  Scale = wrist-to-middle-MCP distance.
    Must stay byte-for-byte identical to db_build.py's version.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks_list],
                   dtype=np.float32)
    pts -= pts[0]
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts  /= scale
    return pts.flatten()


# ── DB Nearest-Neighbour Detection ───────────────────────────────────────────
#
# Confidence thresholds (Euclidean distance in normalised landmark space).
# Use /debug_distances in the browser while showing a sign to see real values
# and tune these numbers for your hand.
#
THRESH_HIGH   = 1.0
THRESH_MEDIUM = 1.8
THRESH_LOW    = 2.8


def db_detect(landmarks_list):
    """
    Check query against ALL stored samples (including multiple per sign).
    Returns (label, confidence) or None if DB is empty.
    """
    if not GESTURE_DB:
        return None

    query     = landmarks_to_vector(landmarks_list)
    best_lbl  = "?"
    best_dist = float("inf")

    for label, ref_vec in GESTURE_DB:
        d = float(np.linalg.norm(query - ref_vec))
        if d < best_dist:
            best_dist = d
            best_lbl  = label

    if   best_dist <= THRESH_HIGH:   return best_lbl, "High"
    elif best_dist <= THRESH_MEDIUM: return best_lbl, "Medium"
    elif best_dist <= THRESH_LOW:    return best_lbl, "Low"
    else:                            return "?", "Low"


# ── Geometry helpers (for fallback rule-based detector) ───────────────────────

def lm_to_arr(lm):
    return np.array([lm.x, lm.y, lm.z])

def dist(a, b):
    return float(np.linalg.norm(a - b))

def finger_extended(lms, tip, pip, mcp):
    return dist(lm_to_arr(lms[tip]), lm_to_arr(lms[WRIST])) > \
           dist(lm_to_arr(lms[pip]), lm_to_arr(lms[WRIST]))

def thumb_extended(lms, hand_label="Right"):
    tip = lm_to_arr(lms[THUMB_TIP]);  mcp = lm_to_arr(lms[THUMB_MCP])
    return tip[0] < mcp[0] - 0.02 if hand_label == "Right" else tip[0] > mcp[0] + 0.02

def get_finger_states(lms, hand_label="Right"):
    return {
        "thumb":  thumb_extended(lms, hand_label),
        "index":  finger_extended(lms, INDEX_TIP,  INDEX_PIP,  INDEX_MCP),
        "middle": finger_extended(lms, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        "ring":   finger_extended(lms, RING_TIP,   RING_PIP,   RING_MCP),
        "pinky":  finger_extended(lms, PINKY_TIP,  PINKY_PIP,  PINKY_MCP),
    }

def tips_touching(lms, a, b, thr=0.06):
    return dist(lm_to_arr(lms[a]), lm_to_arr(lms[b])) < thr

def angle_at_joint(lms, a, b, c):
    va = lm_to_arr(lms[a]); vb = lm_to_arr(lms[b]); vc = lm_to_arr(lms[c])
    ba = va - vb;  bc = vc - vb
    cos_a = np.clip(np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6), -1, 1)
    return math.degrees(math.acos(cos_a))

def finger_vert(lms, tip, pip):
    t = lm_to_arr(lms[tip]); p = lm_to_arr(lms[pip])
    return abs(t[1]-p[1]) > abs(t[0]-p[0])


# ── Fallback rule-based detector ─────────────────────────────────────────────

def rule_detect(lms, hand_label="Right"):
    fs = get_finger_states(lms, hand_label)
    t, i, m, r, p = fs["thumb"], fs["index"], fs["middle"], fs["ring"], fs["pinky"]

    thm = lm_to_arr(lms[THUMB_TIP]); thm_mcp = lm_to_arr(lms[THUMB_MCP])
    idx = lm_to_arr(lms[INDEX_TIP]); mid     = lm_to_arr(lms[MIDDLE_TIP])
    imcp = lm_to_arr(lms[INDEX_MCP])
    spread = abs(idx[0] - mid[0])

    if t and i and m and r and p:
        if dist(thm, imcp) > 0.10: return "Open Palm", "High"

    if t and not i and not m and not r and not p:
        return ("Thumbs Up", "High") if thm[1] < thm_mcp[1] - 0.04 else ("A", "Medium")

    if tips_touching(lms, THUMB_TIP, INDEX_TIP, 0.07) and m and r and p:
        return "9", "High"
    if tips_touching(lms, THUMB_TIP, MIDDLE_TIP, 0.07) and not i and not r and not p:
        return "8", "High"
    if tips_touching(lms, THUMB_TIP, INDEX_TIP, 0.09):
        if not i and m and r and p:   return "F", "High"
        if not i and not m and not r and not p: return "O", "Medium"
        if not m and not r and not p: return "0", "High"

    if t and not i and not m and not r and p:
        return ("6","High") if abs(thm[0]-thm_mcp[0])>abs(thm[1]-thm_mcp[1]) else ("Y","High")

    if t and i and not r and not p:
        if not m: return "L", "High"
        toward = (mid[0] < idx[0]) if hand_label=="Right" else (mid[0] > idx[0])
        return ("K","Medium") if toward else ("3","High")

    if i and m and r and p:
        return ("B","Medium") if dist(thm, imcp) < 0.09 else ("4","High")

    if not t and i and m and r and not p: return "W", "High"

    if not t and i and not m and not r and not p:
        return ("D","Medium") if tips_touching(lms,THUMB_TIP,MIDDLE_TIP,0.09) else ("1","High")

    if not t and not i and not m and not r and p: return "I", "High"

    if not t and i and m and not r and not p:
        if spread < 0.03:  return "R", "Medium"
        if spread < 0.055: return "U", "Medium"
        if finger_vert(lms,INDEX_TIP,INDEX_PIP) and finger_vert(lms,MIDDLE_TIP,MIDDLE_PIP):
            return "Peace", "High"
        return "V", "Medium"

    if not t and not m and not r and not p:
        ang = angle_at_joint(lms, INDEX_MCP, INDEX_PIP, INDEX_TIP)
        if 55 < ang < 135: return "X", "Medium"

    if not t and not i and not m and not r and not p:
        ia = angle_at_joint(lms, INDEX_MCP,  INDEX_PIP,  INDEX_TIP)
        ma = angle_at_joint(lms, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        if 100 < ia < 165 and 100 < ma < 165: return "C", "Low"
        if ia < 100 and ma < 100:             return "E", "Medium"
        return "S", "Medium"

    return "?", "Low"


# ── Unified detect — DB first, rules as fallback ──────────────────────────────

def detect(landmarks_list, hand_label="Right"):
    """
    Returns (label, confidence, method).
    Reads GESTURE_DB directly so /reload_db updates take effect immediately.
    """
    n_distinct = count_distinct_labels(GESTURE_DB)
    if n_distinct >= 5:
        result = db_detect(landmarks_list)
        if result:
            return result[0], result[1], "DB"
    lbl, conf = rule_detect(landmarks_list, hand_label)
    return lbl, conf, "Rules"


# ── Drawing ───────────────────────────────────────────────────────────────────

def draw_landmarks_on_frame(frame, lms, w, h):
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0,200,120), 2, cv2.LINE_AA)
    for idx, (px, py) in enumerate(pts):
        tip   = idx in (4,8,12,16,20)
        r     = 6 if tip else 4
        color = (0,255,160) if tip else (255,255,255)
        cv2.circle(frame, (px,py), r,     color,     -1, cv2.LINE_AA)
        cv2.circle(frame, (px,py), r+1,   (0,0,0),    1, cv2.LINE_AA)


# ── MediaPipe init ────────────────────────────────────────────────────────────

options = HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
detector         = HandLandmarker.create_from_options(options)
camera           = cv2.VideoCapture(0)
CAMERA_AVAILABLE = camera.isOpened()
DEMO_W, DEMO_H   = 640, 480


# ── Demo frame ────────────────────────────────────────────────────────────────

def make_demo_frame(fc):
    frame = np.zeros((DEMO_H, DEMO_W, 3), dtype=np.uint8)
    for y in range(DEMO_H):
        v = int(20 + 15*(y/DEMO_H))
        frame[y,:] = [v, v+5, v+10]
    pulse = int(30 + 20*abs(math.sin(fc*0.05)))
    cx, cy = DEMO_W//2, DEMO_H//2-60
    cv2.circle(frame,(cx,cy),pulse+40,(30,80,60),2,cv2.LINE_AA)
    cv2.circle(frame,(cx,cy),8,(0,200,120),-1,cv2.LINE_AA)
    for text,scale,color,thick in [
        ("No Webcam Detected",1.1,(0,220,120),2),
        ("Connect a webcam and restart.",0.6,(180,180,180),1),
    ]:
        (tw,th),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_DUPLEX,scale,thick)
        cv2.putText(frame,text,((DEMO_W-tw)//2,cy+80),
                    cv2.FONT_HERSHEY_DUPLEX,scale,color,thick,cv2.LINE_AA)
        cy+=int(th*1.8+6)
    cv2.putText(frame,"ASL Hand Sign Detector",(10,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.72,(255,255,255),1,cv2.LINE_AA)
    return frame


# ── Frame generator ───────────────────────────────────────────────────────────

def generate_frames():
    fc = 0
    if not CAMERA_AVAILABLE:
        while True:
            frame = make_demo_frame(fc); fc += 1
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY,85])
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+buf.tobytes()+b"\r\n"
            time.sleep(1/15)
        return

    while True:
        ok, frame = camera.read()
        if not ok: break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_img)

        label = "No hand detected"; confidence = ""; method = ""
        color = (100,100,100)

        if result.hand_landmarks:
            for hidx, lm_list in enumerate(result.hand_landmarks):
                hl = "Right"
                if result.handedness and hidx < len(result.handedness):
                    hl = result.handedness[hidx][0].category_name
                draw_landmarks_on_frame(frame, lm_list, w, h)
                label, confidence, method = detect(lm_list, hl)
                color = {"High":(0,220,60),"Medium":(0,180,255),"Low":(0,100,255)}.get(
                    confidence,(180,180,180))

        # Overlay
        ov = frame.copy()
        cv2.rectangle(ov,(0,h-120),(w,h),(15,15,15),-1)
        cv2.addWeighted(ov,0.65,frame,0.35,0,frame)

        cv2.putText(frame,label,(20,h-56),
                    cv2.FONT_HERSHEY_DUPLEX,1.7,color,2,cv2.LINE_AA)
        if confidence:
            tag = f"Confidence: {confidence}  [{method}]"
            cv2.putText(frame,tag,(20,h-18),
                        cv2.FONT_HERSHEY_SIMPLEX,0.60,(160,160,180),1,cv2.LINE_AA)

        # DB count top-right
        nd = count_distinct_labels(GESTURE_DB)
        db_txt = f"DB: {nd} signs"
        db_col = (0,200,80) if nd >= 5 else (0,160,255)
        (tw,_),_ = cv2.getTextSize(db_txt,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
        cv2.putText(frame,db_txt,(w-tw-12,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.55,db_col,1,cv2.LINE_AA)

        cv2.putText(frame,"ASL Hand Sign Detector",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.72,(255,255,255),1,cv2.LINE_AA)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY,85])
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+buf.tobytes()+b"\r\n"


# ── Flask routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/db_status")
def db_status():
    labels = sorted({lbl for lbl,_ in GESTURE_DB})
    return jsonify({"count": len(labels), "signs": labels,
                    "total_samples": len(GESTURE_DB)})

@app.route("/reload_db")
def reload_db():
    global GESTURE_DB
    GESTURE_DB = load_gesture_db()
    nd = count_distinct_labels(GESTURE_DB)
    print(f"[DB] Reloaded: {len(GESTURE_DB)} samples, {nd} signs.")
    return jsonify({"status":"ok","count":nd,"total_samples":len(GESTURE_DB)})

@app.route("/debug_distances")
def debug_distances():
    """
    Hold a hand sign in front of the camera and visit this URL.
    Returns the top-5 closest DB matches and their distances so you
    can tune THRESH_HIGH / THRESH_MEDIUM / THRESH_LOW in this file.
    """
    if not CAMERA_AVAILABLE:
        return jsonify({"error": "No webcam available."})
    if not GESTURE_DB:
        return jsonify({"error": "DB is empty — run db_build.py first."})

    ok, frame = camera.read()
    if not ok:
        return jsonify({"error": "Could not read frame."})

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if not result.hand_landmarks:
        return jsonify({"error": "No hand detected in current frame."})

    query = landmarks_to_vector(result.hand_landmarks[0])

    # Compute distance to every sample, keep best per label
    best_per_label = {}
    for lbl, ref in GESTURE_DB:
        d = float(np.linalg.norm(query - ref))
        if lbl not in best_per_label or d < best_per_label[lbl]:
            best_per_label[lbl] = d

    top5 = sorted(best_per_label.items(), key=lambda x: x[1])[:5]
    return jsonify({
        "top_matches": [{"label": lbl, "distance": round(d,4)} for lbl,d in top5],
        "thresholds": {
            "HIGH":   THRESH_HIGH,
            "MEDIUM": THRESH_MEDIUM,
            "LOW":    THRESH_LOW,
        },
        "tip": "Tune THRESH_HIGH/MEDIUM/LOW in app.py based on distances you see here."
    })


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
