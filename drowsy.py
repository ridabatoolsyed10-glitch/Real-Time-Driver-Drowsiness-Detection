"""
BlinkGuard - Drowsy Driver Detection (ANN + MediaPipe)

Just run this file (press the Run / play button in VS Code, or: python drowsy.py).
It installs what is missing, trains the model the first time, and opens the app.

Developer commands:
    python drowsy.py collect   # record your own data from the webcam
    python drowsy.py train     # train the ANN
    python drowsy.py run       # simple live window (no start page)
"""
import os
import sys
import json
import time
import platform
import threading
import subprocess
import urllib.request
from collections import deque



def _ensure_packages():
    """Installs any missing library automatically (first run only)."""
    import importlib.util
    need = {
        "numpy": "numpy", "pandas": "pandas", "cv2": "opencv-python", "joblib": "joblib",
        "mediapipe": "mediapipe", "tensorflow": "tensorflow", "sklearn": "scikit-learn",
        "matplotlib": "matplotlib", "seaborn": "seaborn",
    }
    missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Installing missing libraries (first run only):", ", ".join(missing))
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


_ensure_packages()

import numpy as np
import pandas as pd
import cv2
import joblib

APP_NAME = "BlinkGuard"
HOOK = ["The copilot", "that never blinks."]
DESCRIPTION = ["Tracks your eyes in real time and", "sounds an alarm if you get sleepy."]

# ---------------- paths ----------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
MODEL_DIR = os.path.join(BASE, "models")
RESULT_DIR = os.path.join(BASE, "results")
for d in (DATA_DIR, MODEL_DIR, RESULT_DIR):
    os.makedirs(d, exist_ok=True)

DEMO_CSV = os.path.join(DATA_DIR, "drowsiness_demo_dataset.csv")
OWN_CSV = os.path.join(DATA_DIR, "my_drowsiness_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "drowsiness_ann.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FACE_MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
SETTINGS_PATH = os.path.join(BASE, "settings.json")
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

# ---------------- settings ----------------
CAMERA_INDEX = 0          # default webcam (can be changed in Settings)
EYE_CLOSED_LIMIT = 0.21   # ratio below this = eye closed
SMOOTH_FRAMES = 15        # average over the last N frames (~0.5 sec)
DROWSY_LIMIT = 0.7        # average above this = DROWSY (so a blink does not trigger the alarm)
ALARM_GAP = 3             # minimum seconds between alarms
YAWN_LIMIT = 0.45         # mouth ratio above this for a moment = yawn
SENSITIVITY = {"Low": 0.85, "Medium": 0.7, "High": 0.55}

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# the model gets these 6 numbers
# (face_height is left out: it depends on distance from the camera, not on drowsiness)
FEATURES = [
    "left_eye_ratio", "right_eye_ratio", "average_eye_ratio",
    "mouth_ratio", "left_eye_closed", "right_eye_closed",
]
ALL_COLUMNS = FEATURES + ["face_height"]


# =====================================================
# MEDIAPIPE
# =====================================================
_landmarker = None


def get_landmarker():
    global _landmarker
    if _landmarker is not None:
        return _landmarker

    import mediapipe as mp

    if not os.path.exists(FACE_MODEL_PATH):
        print("Downloading the face landmarker model (one time)...")
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    _landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    return _landmarker


def _pt(lms, i, w, h):
    return np.array([lms[i].x * w, lms[i].y * h])


def eye_ratio(lms, ids, w, h):
    # EAR = (two vertical distances) / (2 x horizontal distance)
    p = [_pt(lms, i, w, h) for i in ids]
    up_down = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    side = np.linalg.norm(p[0] - p[3])
    return float(up_down / (2 * side + 1e-6))


def _track_info(lms, w, h):
    """Face box + eye/mouth outlines in pixels (for drawing only)."""
    xs = [p.x * w for p in lms]
    ys = [p.y * h for p in lms]
    pad_x = (max(xs) - min(xs)) * 0.05
    pad_y = (max(ys) - min(ys)) * 0.05
    box = (
        int(max(min(xs) - pad_x, 0)), int(max(min(ys) - pad_y, 0)),
        int(min(max(xs) + pad_x, w - 1)), int(min(max(ys) + pad_y, h - 1)),
    )
    pts = lambda ids: [(int(lms[i].x * w), int(lms[i].y * h)) for i in ids]
    return {
        "box": box,
        "left": pts(LEFT_EYE),
        "right": pts(RIGHT_EYE),
        "mouth": pts([78, 13, 308, 14]),
    }


def get_features(frame):
    """Extracts the feature numbers from a BGR frame. Returns None if no face is found."""
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = get_landmarker().detect(mp_image)

    if not res.face_landmarks:
        return None

    lms = res.face_landmarks[0]
    h, w = frame.shape[:2]

    left = eye_ratio(lms, LEFT_EYE, w, h)
    right = eye_ratio(lms, RIGHT_EYE, w, h)

    # mouth: inner lip gap (13 top, 14 bottom) / mouth width (78, 308)
    mouth = float(
        np.linalg.norm(_pt(lms, 13, w, h) - _pt(lms, 14, w, h))
        / (np.linalg.norm(_pt(lms, 78, w, h) - _pt(lms, 308, w, h)) + 1e-6)
    )

    return {
        "left_eye_ratio": left,
        "right_eye_ratio": right,
        "average_eye_ratio": (left + right) / 2,
        "mouth_ratio": mouth,
        "left_eye_closed": int(left < EYE_CLOSED_LIMIT),
        "right_eye_closed": int(right < EYE_CLOSED_LIMIT),
        "face_height": float(abs(lms[152].y - lms[10].y)),
        "_track": _track_info(lms, w, h),   # only used for drawing
    }


# =====================================================
# SMALL HELPERS
# =====================================================
def open_camera(index=None):
    cap = cv2.VideoCapture(CAMERA_INDEX if index is None else index)
    if not cap.isOpened():
        print("Could not open the camera. Check:")
        print(" - another app may be using the camera")
        print(" - Mac: System Settings > Privacy > Camera, allow VS Code / Terminal")
        print(" - try another camera number in Settings (or CAMERA_INDEX)")
        sys.exit(1)
    return cap


def try_open_camera(index):
    """Like open_camera but returns None instead of exiting."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def banner(frame, text, color=(255, 255, 255)):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(frame, text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)


ALARM_WAV = os.path.join(MODEL_DIR, "alarm.wav")


def make_alarm_wav(path, seconds=1.8, rate=44100):
    """Loud two-tone siren (police style), saved as a WAV file."""
    import wave
    t = np.arange(int(seconds * rate)) / rate
    freq = np.where((t // 0.18) % 2 == 0, 1000.0, 1700.0)      # switches every 0.18 s
    phase = 2 * np.pi * np.cumsum(freq) / rate
    wave_ = 0.55 * np.sign(np.sin(phase)) + 0.35 * np.sin(phase) + 0.1 * np.sin(2 * phase)
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.02)    # tiny fade to avoid clicks
    data = (np.clip(wave_ * fade, -1, 1) * 0.97 * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def _beep_now():
    try:
        if not os.path.exists(ALARM_WAV):
            make_alarm_wav(ALARM_WAV)
        system = platform.system()
        if system == "Windows":
            import winsound
            winsound.PlaySound(ALARM_WAV, winsound.SND_FILENAME)
        elif system == "Darwin":
            subprocess.Popen(["afplay", ALARM_WAV])
        else:
            for player in (["paplay"], ["aplay", "-q"]):
                try:
                    subprocess.Popen(player + [ALARM_WAV])
                    return
                except FileNotFoundError:
                    continue
            print("\a", end="", flush=True)
    except Exception:
        print("\a", end="", flush=True)


def beep():
    threading.Thread(target=_beep_now, daemon=True).start()


def classify(features, model, scaler, history, limit=None):
    limit = DROWSY_LIMIT if limit is None else limit
    x = np.array([[features[n] for n in FEATURES]])
    x = np.clip(scaler.transform(x), -5, 5)     # guards against out-of-range values
    prob = float(model(x, training=False).numpy()[0][0])
    history.append(prob)
    avg = float(np.mean(history))
    return ("DROWSY" if avg >= limit else "AWAKE"), avg


# =====================================================
# COLORS + DRAWING HELPERS (OpenCV uses BGR)
# =====================================================
def bgr(h):
    return (h & 255, (h >> 8) & 255, h >> 16)


C_BG = bgr(0x120E24)
C_CARD = bgr(0x1D1738)
C_LINE = bgr(0x2E2552)
C_LINE2 = bgr(0x3A3066)
C_TEXT = bgr(0xF3F0FF)
C_MUTED = bgr(0xA9A3C9)
C_VIOLET = bgr(0xA78BFA)
C_PINK = bgr(0xF472B6)
C_DARK = bgr(0x1A1033)
C_GREEN = bgr(0x4ADE80)
C_RED = bgr(0xFF5050)
C_YELLOW = bgr(0xFFE08A)
C_NEON = bgr(0xBC13FE)        # neon purple (face tracking square)
C_VIDEO = bgr(0x0B0818)
C_FACE = bgr(0x251E45)

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX


def put(img, s, x, y, scale=0.6, color=C_TEXT, th=1, font=FONT):
    cv2.putText(img, s, (int(x), int(y)), font, scale, color, th, cv2.LINE_AA)


def text_w(s, scale, th=1, font=FONT):
    return cv2.getTextSize(s, font, scale, th)[0][0]


def put_center(img, s, cx, y, scale=0.6, color=C_TEXT, th=1, font=FONT):
    put(img, s, cx - text_w(s, scale, th, font) / 2, y, scale, color, th, font)


def rrect(img, x1, y1, x2, y2, r, color, th=-1):
    """Rounded rectangle (filled when th < 0)."""
    r = int(max(1, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    A = cv2.LINE_AA
    if th < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, A)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, A)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, A)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, th, A)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, th, A)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, th, A)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, th, A)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, th, A)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, th, A)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, th, A)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0, 90, 180, color, th, A)


def rrect_gradient(img, x1, y1, x2, y2, r, c1, c2, lift=0):
    """Rounded rectangle filled with a left-to-right gradient."""
    mask = np.zeros(img.shape[:2], np.uint8)
    rrect(mask, x1, y1, x2, y2, r, 255)
    t = np.linspace(0, 1, x2 - x1)[None, :, None]
    grad = np.array(c1, float) * (1 - t) + np.array(c2, float) * t
    grad = np.clip(grad + lift, 0, 255).astype(np.uint8)
    region = img[y1:y2, x1:x2]
    m = mask[y1:y2, x1:x2] > 0
    region[m] = np.broadcast_to(grad, (y2 - y1, x2 - x1, 3))[m]


def card(img, x1, y1, x2, y2, r=16, fill=C_CARD, line=C_LINE):
    rrect(img, x1, y1, x2, y2, r, fill)
    rrect(img, x1, y1, x2, y2, r, line, 1)


def letterbox(frame, w, h):
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    nw, nh = int(fw * s), int(fh * s)
    out = np.full((h, w, 3), C_VIDEO, np.uint8)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh))
    return out


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ---------- face tracking square (neon purple) ----------
_sq = None


def reset_tracking():
    global _sq
    _sq = None


def draw_face_square(frame, f, status, prob):
    """Neon purple tracking square + percentage tag + eye/mouth outlines."""
    global _sq
    t = f["_track"]
    x1, y1, x2, y2 = t["box"]
    fh, fw = frame.shape[:2]
    k = max(1, fw // 640)

    # turn the face box into a square and smooth it so it does not shake
    cur = np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.08], float)
    _sq = cur if _sq is None else 0.65 * _sq + 0.35 * cur
    cx, cy, side = _sq
    side = int(min(side, fw - 2, fh - 2))
    sx = int(np.clip(cx - side / 2, 0, fw - 1 - side))
    sy = int(np.clip(cy - side / 2, 0, fh - 1 - side))
    ex, ey = sx + side, sy + side

    # soft glow, then crisp square
    glow = frame.copy()
    cv2.rectangle(glow, (sx, sy), (ex, ey), C_NEON, 8 * k, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, frame, 0.65, 0, frame)
    cv2.rectangle(frame, (sx, sy), (ex, ey), C_NEON, 2 * k, cv2.LINE_AA)
    L = max(24, side // 5)
    for px, py, dx, dy in ((sx, sy, 1, 1), (ex, sy, -1, 1), (sx, ey, 1, -1), (ex, ey, -1, -1)):
        cv2.line(frame, (px, py), (px + dx * L, py), C_NEON, 5 * k, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy * L), C_NEON, 5 * k, cv2.LINE_AA)

    # eye + mouth outlines (red = closed, yellow = open)
    for key, closed in (("left", f["left_eye_closed"]), ("right", f["right_eye_closed"])):
        cv2.polylines(frame, [np.array(t[key], np.int32)], True,
                      C_RED if closed else C_YELLOW, 2 * k, cv2.LINE_AA)
    cv2.polylines(frame, [np.array(t["mouth"], np.int32)], True, C_PINK, 2 * k, cv2.LINE_AA)

    # percentage tag on top of the square
    label = f"{status} {prob * 100:.0f}%"
    sc = 0.7 * k
    tw = text_w(label, sc, 2 * k, FONT_B)
    th_ = int(24 * k)
    ty = sy - 6 * k if sy - 6 * k - th_ > 0 else sy + th_ + 6 * k
    cv2.rectangle(frame, (sx, ty - th_), (sx + tw + 16 * k, ty + 8 * k), C_NEON, -1, cv2.LINE_AA)
    put(frame, label, sx + 8 * k, ty, sc, (255, 255, 255), 2 * k, FONT_B)

    # percentage bar inside the square
    bx, bw, by = sx + 12 * k, max(side - 24 * k, 10), ey - 24 * k
    cv2.rectangle(frame, (bx, by), (bx + bw, by + 12 * k), (40, 25, 40), -1)
    cv2.rectangle(frame, (bx, by), (bx + int(bw * min(prob, 1.0)), by + 12 * k), C_NEON, -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + 12 * k), (255, 255, 255), 1)


# =====================================================
# 1) COLLECT (optional)
# =====================================================
def collect(n_frames=150):
    cap = open_camera()
    rows = []

    phases = [
        (0, "AWAKE: eyes open, blink normally"),
        (1, "DROWSY: eyes closed / half closed, yawn"),
    ]

    for label, msg in phases:
        # wait until SPACE is pressed
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            banner(frame, msg, (0, 255, 255))
            cv2.putText(frame, "SPACE = start   |   q = quit", (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Collect data", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                break
            if k == ord("q"):
                cap.release(); cv2.destroyAllWindows(); return

        got, tries = 0, 0
        while got < n_frames and tries < n_frames * 6:
            tries += 1
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            f = get_features(frame)
            if f is not None:
                f["label"] = label
                rows.append(f)
                got += 1
            banner(frame, f"{msg}  [{got}/{n_frames}]", (0, 255, 0))
            cv2.imshow("Collect data", frame)
            cv2.waitKey(1)
        print(f"label {label}: {got} samples")

    cap.release()
    cv2.destroyAllWindows()

    df = pd.DataFrame(rows)[ALL_COLUMNS + ["label"]]
    df.to_csv(OWN_CSV, index=False)
    print("Saved:", OWN_CSV, df.shape)
    print(df["label"].value_counts())


# =====================================================
# 2) TRAIN
# =====================================================
def train():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Input, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, classification_report, confusion_matrix)

    # use your own data if it exists, otherwise the demo CSV
    if os.path.exists(OWN_CSV):
        csv_path = OWN_CSV
    elif os.path.exists(DEMO_CSV):
        csv_path = DEMO_CSV
        print("NOTE: this is demo data. Call it a 'demo dataset' in the report.")
    else:
        print("CSV not found. Put drowsiness_demo_dataset.csv in the data/ folder.")
        sys.exit(1)

    print("Training data:", csv_path)
    df = pd.read_csv(csv_path)
    print(df.shape)
    print(df["label"].value_counts())

    X = df[FEATURES].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = Sequential([
        Input(shape=(len(FEATURES),)),
        Dense(16, activation="relu"),
        Dropout(0.2),
        Dense(8, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])

    history = model.fit(
        X_train_s, y_train, validation_split=0.2, epochs=60, batch_size=32,
        callbacks=[EarlyStopping(patience=8, restore_best_weights=True)], verbose=0)
    print("Epochs run:", len(history.history["loss"]))

    y_prob = model.predict(X_test_s, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    print("\nAccuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred), 4))
    print("Recall   :", round(recall_score(y_test, y_pred), 4))
    print("F1-score :", round(f1_score(y_test, y_pred), 4))
    print("\n", classification_report(y_test, y_pred, target_names=["Awake", "Drowsy"]))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].legend()
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Greens",
                xticklabels=["Awake", "Drowsy"], yticklabels=["Awake", "Drowsy"], ax=ax[2])
    ax[2].set_title("Confusion Matrix"); ax[2].set_xlabel("Predicted"); ax[2].set_ylabel("Actual")
    plt.tight_layout()
    out = os.path.join(RESULT_DIR, "training_results.png")
    plt.savefig(out, dpi=150)
    print("Graphs saved:", out)

    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model + scaler saved in", MODEL_DIR)


# =====================================================
# 3) SIMPLE LIVE WINDOW (no start page)
# =====================================================
def run():
    import tensorflow as tf

    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        print("Train first:  python drowsy.py train")
        sys.exit(1)

    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    history = deque(maxlen=SMOOTH_FRAMES)
    last_alarm = 0

    cap = open_camera()
    print("Live detection is running. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        f = get_features(frame)

        if f is None:
            history.clear()
            reset_tracking()
            banner(frame, "NO FACE DETECTED", (0, 0, 255))
        else:
            status, prob = classify(f, model, scaler, history)
            banner(frame, "DROWSY - WAKE UP!" if status == "DROWSY" else "DRIVER AWAKE",
                   (0, 0, 255) if status == "DROWSY" else (0, 255, 0))
            draw_face_square(frame, f, status, prob)
            if status == "DROWSY" and time.time() - last_alarm > ALARM_GAP:
                beep()
                last_alarm = time.time()

        cv2.imshow(APP_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# =====================================================
# 4) THE APP (start page, settings, live monitor)
# =====================================================
W, H = 1000, 640
WIN = APP_NAME


def load_settings():
    s = {"sensitivity": "Medium", "alarm": True, "camera": CAMERA_INDEX}
    try:
        with open(SETTINGS_PATH) as fh:
            s.update(json.load(fh))
    except Exception:
        pass
    if s["sensitivity"] not in SENSITIVITY:
        s["sensitivity"] = "Medium"
    return s


def save_settings(s):
    try:
        with open(SETTINGS_PATH, "w") as fh:
            json.dump(s, fh)
    except Exception:
        pass


def check_camera(index):
    cap = cv2.VideoCapture(index)
    ok = cap.isOpened()
    cap.release()
    return ok


class Btn:
    def __init__(self, bid, rect, label, kind="secondary", badge=None, icon=None):
        self.id, self.rect, self.label = bid, rect, label
        self.kind, self.badge, self.icon = kind, badge, icon

    def hit(self, p):
        x1, y1, x2, y2 = self.rect
        return x1 <= p[0] <= x2 and y1 <= p[1] <= y2


def icon_play(img, cx, cy, color):
    cv2.fillPoly(img, [np.array([(cx - 7, cy - 10), (cx - 7, cy + 10), (cx + 10, cy)], np.int32)], color, cv2.LINE_AA)


def icon_speaker(img, cx, cy, color):
    cv2.fillPoly(img, [np.array([(cx - 10, cy - 4), (cx - 5, cy - 4), (cx + 2, cy - 10),
                                 (cx + 2, cy + 10), (cx - 5, cy + 4), (cx - 10, cy + 4)], np.int32)], color, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 3, cy), (7, 7), 0, -50, 50, color, 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx + 3, cy), (12, 12), 0, -50, 50, color, 2, cv2.LINE_AA)


def icon_sliders(img, cx, cy, color):
    for dy, kx in ((-8, 4), (0, -4), (8, 5)):
        cv2.line(img, (cx - 11, cy + dy), (cx + 11, cy + dy), color, 2, cv2.LINE_AA)
        cv2.circle(img, (cx + kx, cy + dy), 4, color, -1, cv2.LINE_AA)


ICONS = {"play": icon_play, "speaker": icon_speaker, "sliders": icon_sliders}


def draw_btn(img, b, hover):
    x1, y1, x2, y2 = b.rect
    cy = (y1 + y2) // 2
    if b.kind == "primary":
        rrect_gradient(img, x1, y1, x2, y2, 16, C_VIOLET, C_PINK, lift=18 if hover else 0)
        fg = C_DARK
        put(img, b.label, x1 + 62, cy + 8, 0.85, fg, 2, FONT_B)
    elif b.kind in ("secondary", "seg", "ghost"):
        if b.kind == "ghost":
            put(img, b.label, x1, cy + 6, 0.55, C_TEXT if hover else C_MUTED, 1)
            return
        rrect(img, x1, y1, x2, y2, 14 if b.kind == "secondary" else 10, C_LINE if hover else C_CARD)
        rrect(img, x1, y1, x2, y2, 14 if b.kind == "secondary" else 10, C_LINE2, 1)
        if b.kind == "secondary" and b.icon:
            put(img, b.label, x1 + 62, cy + 7, 0.7, C_TEXT, 1, FONT_B)
        elif b.kind == "secondary":
            put_center(img, b.label, (x1 + x2) / 2, cy + 6, 0.6, C_TEXT, 1, FONT_B)
        else:
            put_center(img, b.label, (x1 + x2) / 2, cy + 6, 0.6, C_TEXT, 1)
    elif b.kind == "seg_on":
        rrect_gradient(img, x1, y1, x2, y2, 10, C_VIOLET, C_PINK, lift=12 if hover else 0)
        put_center(img, b.label, (x1 + x2) / 2, cy + 6, 0.6, C_DARK, 2)
    if b.icon:
        ICONS[b.icon](img, x1 + 32, cy, C_DARK if b.kind == "primary" else C_VIOLET)
    if b.badge:
        bx = x2 - 44
        if b.kind == "primary":
            rrect(img, bx, cy - 14, bx + 28, cy + 14, 8, bgr(0xB89BF2))
            put_center(img, b.badge, bx + 14, cy + 6, 0.55, C_DARK, 1)
        else:
            rrect(img, bx, cy - 14, bx + 28, cy + 14, 8, C_LINE2, 1)
            put_center(img, b.badge, bx + 14, cy + 6, 0.55, C_MUTED, 1)


def draw_shield_logo(img, x, y, size=52):
    rrect_gradient(img, x, y, x + size, y + size, 14, C_VIOLET, C_PINK)
    cx, cy = x + size // 2, y + size // 2
    shield = np.array([(cx, cy - 15), (cx + 13, cy - 10), (cx + 13, cy + 1),
                       (cx, cy + 15), (cx - 13, cy + 1), (cx - 13, cy - 10)], np.int32)
    cv2.polylines(img, [shield], True, C_DARK, 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array([(cx - 6, cy), (cx - 2, cy + 4), (cx + 6, cy - 5)], np.int32)],
                  False, C_DARK, 2, cv2.LINE_AA)


def draw_sample_preview(img, x1, y1, x2, y2):
    """Static sample of the tracking view for the start page."""
    rrect(img, x1, y1, x2, y2, 14, C_VIDEO)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2 + 10
    cv2.ellipse(img, (cx, cy), (56, 72), 0, 0, 360, C_FACE, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (56, 72), 0, 0, 360, C_LINE2, 2, cv2.LINE_AA)
    for ex in (-26, 26):
        eye = np.array([(cx + ex - 14, cy - 18), (cx + ex, cy - 24), (cx + ex + 14, cy - 18), (cx + ex, cy - 12)], np.int32)
        cv2.polylines(img, [eye], True, C_YELLOW, 2, cv2.LINE_AA)
    mouth = np.array([(cx - 14, cy + 42), (cx, cy + 37), (cx + 14, cy + 42), (cx, cy + 47)], np.int32)
    cv2.polylines(img, [mouth], True, C_PINK, 2, cv2.LINE_AA)
    sx1, sy1, sx2, sy2 = cx - 90, cy - 88, cx + 90, cy + 88
    cv2.rectangle(img, (sx1, sy1), (sx2, sy2), C_NEON, 1, cv2.LINE_AA)
    for px, py, dx, dy in ((sx1, sy1, 1, 1), (sx2, sy1, -1, 1), (sx1, sy2, 1, -1), (sx2, sy2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * 24, py), C_NEON, 4, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * 24), C_NEON, 4, cv2.LINE_AA)
    cv2.rectangle(img, (sx1, sy1 - 26), (sx1 + 118, sy1 - 2), C_NEON, -1)
    put(img, "AWAKE 8%", sx1 + 8, sy1 - 8, 0.62, (255, 255, 255), 2, FONT_B)
    cv2.rectangle(img, (sx1 + 12, sy2 - 22), (sx2 - 12, sy2 - 12), (40, 25, 40), -1)
    cv2.rectangle(img, (sx1 + 12, sy2 - 22), (sx1 + 28, sy2 - 12), C_NEON, -1)


class App:
    def __init__(self):
        self.s = load_settings()
        self.screen = "home"
        self.mouse = (0, 0)
        self.click = None
        self.cap = None
        self.model = None
        self.scaler = None
        self.camera_ok = None
        self.last_session = None
        self.alerts_today = 0
        self.last_light = "-"
        self.toast = ("", 0)
        self.mon = None
        self.running = True

    # ---------- helpers ----------
    def say(self, msg):
        self.toast = (msg, time.time())

    def refresh_camera(self):
        self.camera_ok = check_camera(self.s["camera"])

    def limit(self):
        return SENSITIVITY[self.s["sensitivity"]]

    # ---------- buttons per screen ----------
    def buttons(self):
        if self.screen == "home":
            return [
                Btn("start", (40, 320, 440, 390), "Activate", "primary", "1", "play"),
                Btn("test", (40, 404, 440, 462), "Test Alarm", "secondary", "2", "speaker"),
                Btn("settings", (40, 476, 440, 534), "Settings", "secondary", "3", "sliders"),
                Btn("quit", (40, 566, 240, 604), "Quit  (press Q)", "ghost"),
            ]
        if self.screen == "settings":
            b = [Btn("back", (40, 30, 150, 72), "< Back", "secondary")]
            sens = self.s["sensitivity"]
            for i, name in enumerate(SENSITIVITY):
                x = 594 + i * 116
                b.append(Btn("sens_" + name, (x, 168, x + 110, 212), name, "seg_on" if sens == name else "seg"))
            for i, (name, val) in enumerate((("On", True), ("Off", False))):
                x = 710 + i * 116
                b.append(Btn("alarm_" + name, (x, 264, x + 110, 308), name, "seg_on" if self.s["alarm"] == val else "seg"))
            b.append(Btn("cam_minus", (748, 360, 792, 404), "-", "seg"))
            b.append(Btn("cam_plus", (892, 360, 936, 404), "+", "seg"))
            b.append(Btn("test", (826, 456, 936, 500), "Play", "seg"))
            return b
        return [Btn("stop", (840, 22, 976, 62), "Stop  (Esc)", "secondary")]

    # ---------- input ----------
    def on_click(self, p):
        for b in self.buttons():
            if b.hit(p):
                self.do(b.id)
                return

    def on_key(self, k):
        if k in (-1, 255):
            return
        ch = chr(k).lower() if 0 <= k < 128 else ""
        if self.screen == "home":
            if ch == "1":
                self.do("start")
            elif ch == "2":
                self.do("test")
            elif ch == "3":
                self.do("settings")
            elif ch == "q" or k == 27:
                self.do("quit")
        elif self.screen == "settings":
            if ch == "q" or k == 27:
                self.do("back")
        else:
            if ch == "q" or k == 27:
                self.do("stop")

    def do(self, action):
        if action == "quit":
            self.running = False
        elif action == "test":
            beep()
            self.say("Playing test alarm")
        elif action == "settings":
            self.screen = "settings"
        elif action == "back":
            self.screen = "home"
            self.refresh_camera()
        elif action.startswith("sens_"):
            self.s["sensitivity"] = action[5:]
            save_settings(self.s)
        elif action.startswith("alarm_"):
            self.s["alarm"] = action == "alarm_On"
            save_settings(self.s)
        elif action == "cam_minus":
            self.s["camera"] = max(0, self.s["camera"] - 1)
            save_settings(self.s)
        elif action == "cam_plus":
            self.s["camera"] = min(4, self.s["camera"] + 1)
            save_settings(self.s)
        elif action == "start":
            self.start_monitor()
        elif action == "stop":
            self.stop_monitor()

    # ---------- monitor ----------
    def start_monitor(self):
        if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
            # first time: train automatically
            self.show_splash("First time setup: training the model (about 1 minute)...")
            try:
                train()
            except SystemExit:
                self.say("Training data not found. Put the CSV in the data folder.")
                return
        self.show_splash("Loading model and camera...")
        if self.model is None:
            import tensorflow as tf
            try:
                self.model = tf.keras.models.load_model(MODEL_PATH)
                self.scaler = joblib.load(SCALER_PATH)
            except Exception:
                # saved model does not match this TensorFlow version: rebuild it
                self.show_splash("Rebuilding the model for this computer (about 1 minute)...")
                train()
                self.model = tf.keras.models.load_model(MODEL_PATH)
                self.scaler = joblib.load(SCALER_PATH)
        cap = try_open_camera(self.s["camera"])
        if cap is None:
            self.say("Could not open camera. Try another camera number in Settings.")
            return
        self.begin_monitor(cap)

    def begin_monitor(self, cap):
        self.cap = cap
        reset_tracking()
        self.mon = {
            "history": deque(maxlen=SMOOTH_FRAMES), "start": time.time(),
            "closed_since": None, "closed_for": 0.0, "blinks": 0,
            "yawn_since": None, "yawn": False, "last_alarm": 0,
            "status": "NO FACE", "prob": 0.0, "light": "-", "frame": None, "alerts": 0,
        }
        self.screen = "monitor"

    def stop_monitor(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.mon:
            self.last_session = time.time() - self.mon["start"]
            self.last_light = self.mon["light"]
        self.mon = None
        self.screen = "home"

    def monitor_step(self):
        ok, frame = self.cap.read()
        if not ok:
            return
        frame = cv2.flip(frame, 1)
        m, now = self.mon, time.time()

        small = cv2.resize(frame, (80, 60))
        lum = float(small.mean())
        m["light"] = "Low" if lum < 60 else ("Too bright" if lum > 200 else "Good")

        f = get_features(frame)
        if f is None:
            m["history"].clear()
            reset_tracking()
            m.update(status="NO FACE", prob=0.0, closed_since=None, closed_for=0.0, yawn_since=None, yawn=False)
        else:
            status, prob = classify(f, self.model, self.scaler, m["history"], self.limit())

            # eyes closed timer + blink counter
            if f["average_eye_ratio"] < EYE_CLOSED_LIMIT:
                if m["closed_since"] is None:
                    m["closed_since"] = now
                m["closed_for"] = now - m["closed_since"]
            else:
                if m["closed_since"] is not None and now - m["closed_since"] < 0.6:
                    m["blinks"] += 1
                m["closed_since"], m["closed_for"] = None, 0.0

            # yawn
            if f["mouth_ratio"] > YAWN_LIMIT:
                if m["yawn_since"] is None:
                    m["yawn_since"] = now
                m["yawn"] = now - m["yawn_since"] > 0.6
            else:
                m["yawn_since"], m["yawn"] = None, False

            # alarm
            if status == "DROWSY":
                if m["status"] != "DROWSY":
                    m["alerts"] += 1
                    self.alerts_today += 1
                if self.s["alarm"] and now - m["last_alarm"] > ALARM_GAP:
                    beep()
                    m["last_alarm"] = now
            m["status"], m["prob"] = status, prob
            draw_face_square(frame, f, status, prob)

        view = letterbox(frame, 640, 480)
        if m["status"] == "DROWSY":
            if int(now * 3) % 2 == 0:
                cv2.rectangle(view, (0, 0), (639, 479), C_RED, 8)
            rrect(view, 170, 410, 470, 460, 12, C_RED)
            put_center(view, "WAKE UP!", 320, 446, 1.0, (255, 255, 255), 2, FONT_B)
        m["frame"] = view

    # ---------- drawing ----------
    def show_splash(self, msg):
        img = np.full((H, W, 3), C_BG, np.uint8)
        put_center(img, msg, W / 2, H / 2, 0.9, C_TEXT, 1, FONT_B)
        cv2.imshow(WIN, img)
        cv2.waitKey(1)

    def render(self):
        img = np.full((H, W, 3), C_BG, np.uint8)
        if self.screen == "home":
            self.render_home(img)
        elif self.screen == "settings":
            self.render_settings(img)
        else:
            self.render_monitor(img)
        for b in self.buttons():
            draw_btn(img, b, b.hit(self.mouse))
        msg, t0 = self.toast
        if msg and time.time() - t0 < 3:
            w = text_w(msg, 0.6, 1) + 40
            rrect(img, int(W / 2 - w / 2), 590, int(W / 2 + w / 2), 628, 12, C_LINE)
            put_center(img, msg, W / 2, 615, 0.6, C_TEXT, 1)
        return img

    def render_home(self, img):
        draw_shield_logo(img, 40, 40)
        put(img, APP_NAME, 108, 78, 1.0, C_TEXT, 2, FONT_B)
        put(img, HOOK[0], 40, 158, 1.25, C_TEXT, 2, FONT_B)
        put(img, HOOK[1], 40, 205, 1.25, C_TEXT, 2, FONT_B)
        put(img, DESCRIPTION[0], 40, 255, 0.58, C_MUTED, 1)
        put(img, DESCRIPTION[1], 40, 281, 0.58, C_MUTED, 1)

        # right: live preview sample
        card(img, 476, 40, 960, 380, 20)
        put(img, "Live preview", 498, 76, 0.7, C_TEXT, 1, FONT_B)
        rrect(img, 842, 56, 940, 84, 14, C_LINE2, 1)
        put_center(img, "Sample view", 891, 76, 0.45, C_MUTED, 1)
        draw_sample_preview(img, 498, 98, 938, 332)
        put(img, "Eyes: OPEN   Closed for: 0.0s   Yawn: No", 498, 358, 0.48, C_MUTED, 1)

        # status cards
        cam = "Checking..." if self.camera_ok is None else ("Found" if self.camera_ok else "Not found")
        sess = fmt_time(self.last_session) if self.last_session is not None else "00:00:00"
        light = self.last_light
        cards = [("Camera", cam, self.camera_ok), ("Last session", sess, None),
                 ("Alerts today", str(self.alerts_today), None), ("Lighting", light, light == "Good")]
        for i, (lab, val, ok) in enumerate(cards):
            x1 = 476 + (i % 2) * 248
            y1 = 400 + (i // 2) * 92
            card(img, x1, y1, x1 + 236, y1 + 78, 14)
            put(img, lab, x1 + 16, y1 + 28, 0.46, C_MUTED, 1)
            tx = x1 + 16
            if ok:
                cv2.circle(img, (x1 + 22, y1 + 54), 5, C_GREEN, -1, cv2.LINE_AA)
                tx = x1 + 36
            put(img, val, tx, y1 + 60, 0.7, C_TEXT, 1, FONT_B)

    def render_settings(self, img):
        put(img, "Settings", 40, 128, 1.4, C_TEXT, 2, FONT_B)
        rows = [
            (150, "Sensitivity", "How quickly the alarm goes off"),
            (246, "Alarm sound", "Play a beep when you look drowsy"),
            (342, "Camera", "Change the number if the wrong camera opens"),
            (438, "Test alarm", "Check that you can hear it"),
        ]
        for y, title, sub in rows:
            card(img, 40, y, 960, y + 80, 16)
            put(img, title, 64, y + 36, 0.8, C_TEXT, 1, FONT_B)
            put(img, sub, 64, y + 62, 0.5, C_MUTED, 1)
        put_center(img, str(self.s["camera"]), 842, 392, 0.9, C_TEXT, 2, FONT_B)
        put(img, "Settings are saved automatically.", 40, 560, 0.5, C_MUTED, 1)

    def render_monitor(self, img):
        m = self.mon
        draw_shield_logo(img, 24, 14, 40)
        put(img, APP_NAME, 76, 44, 0.8, C_TEXT, 2, FONT_B)

        # video
        card(img, 20, 76, 668, 564, 10, C_VIDEO, C_LINE2)
        if m and m["frame"] is not None:
            img[80:560, 24:664] = m["frame"]
        elif m:
            put_center(img, "Waiting for camera...", 344, 324, 0.7, C_MUTED, 1)

        if not m:
            return
        # status
        status, prob = m["status"], m["prob"]
        col = C_RED if status == "DROWSY" else (C_GREEN if status == "AWAKE" else C_MUTED)
        card(img, 688, 76, 976, 196, 16)
        put(img, status, 708, 126, 1.2, col, 2, FONT_B)
        pct = f"{prob * 100:.0f}%"
        put(img, pct, 708, 160, 0.75, C_TEXT, 1, FONT_B)
        put(img, "drowsiness", 708 + text_w(pct, 0.75, 1, FONT_B) + 10, 160, 0.5, C_MUTED, 1)
        cv2.rectangle(img, (708, 172), (956, 184), C_LINE, -1)
        cv2.rectangle(img, (708, 172), (708 + int(248 * min(prob, 1.0)), 184), C_NEON, -1)

        # details
        card(img, 688, 210, 976, 564, 16)
        eyes = "-" if status == "NO FACE" else ("Closed" if m["closed_since"] else "Open")
        rows = [
            ("Eyes", eyes), ("Eyes closed for", f"{m['closed_for']:.1f}s"),
            ("Blinks", str(m["blinks"])), ("Yawn", "Yes" if m["yawn"] else "No"),
            ("Lighting", m["light"]), ("Session time", fmt_time(time.time() - m["start"])),
            ("Alerts this session", str(m["alerts"])), ("Sensitivity", self.s["sensitivity"]),
        ]
        for i, (lab, val) in enumerate(rows):
            y = 248 + i * 40
            put(img, lab, 708, y, 0.52, C_MUTED, 1)
            put(img, val, 956 - text_w(val, 0.6, 1), y, 0.6, C_TEXT, 1)
            if i < len(rows) - 1:
                cv2.line(img, (708, y + 14), (956, y + 14), C_LINE, 1)
        put(img, "Purple square = tracked face", 24, 596, 0.5, C_MUTED, 1)

    # ---------- main loop ----------
    def loop(self):
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

        def on_mouse(event, x, y, flags, param):
            self.mouse = (x, y)
            if event == cv2.EVENT_LBUTTONDOWN:
                self.click = (x, y)

        cv2.setMouseCallback(WIN, on_mouse)
        self.show_splash("Starting...")
        self.refresh_camera()

        while self.running:
            if self.screen == "monitor":
                self.monitor_step()
            cv2.imshow(WIN, self.render())
            k = cv2.waitKey(15 if self.screen != "monitor" else 1)
            if self.click:
                p, self.click = self.click, None
                self.on_click(p)
            self.on_key(k)
            try:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()


def app():
    App().loop()


# =====================================================
if __name__ == "__main__":
    commands = {"collect": collect, "train": train, "run": run, "app": app}
    if len(sys.argv) == 1:
        app()
    elif len(sys.argv) == 2 and sys.argv[1] in commands:
        commands[sys.argv[1]]()
    else:
        print(__doc__)
        sys.exit(1)
