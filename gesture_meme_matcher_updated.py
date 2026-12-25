from collections import Counter, deque
import glob
import os
import time
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

# Always resolve files relative to the folder where this script is saved
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Base names of your meme files (automatically matches .jpg, .png, .jpeg, .webp, .jfif, etc.)
MEME_BASENAMES = {
    "POINTING_UP": "andrew_tate",     # Triggers on: 2 hands detected ("Absolute Cinema")
    "INDEX_POINT": "index_point",     # Triggers on: 1 index finger raised
    "THUMB_POINT": "tom_pointing",    # Triggers on: 1 open hand wave (Jerry) OR thumb pointing sideways
    "EYEBROW_RAISE": "the_rock",      # Triggers on: Eyebrow raise / side-eye (The Rock)
    "THINKING": "thinking_monkey",    # Triggers on: 1 hand resting on chin (thinking pose)
    "CHEST_POINT": "tom_chest_point", # Triggers on: pointing / hand(s) on your own chest (Tom)
}

WINDOW_WIDTH = 640
WINDOW_HEIGHT = 480

HAND_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

FACE_MODEL_PATH = os.path.join(SCRIPT_DIR, "face_landmarker.task")
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

# Hand landmark indices (0 to 20)
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]


def ensure_model_downloaded(filepath: str, url: str) -> None:
    """Downloads the MediaPipe .task model file if it is not already in the folder."""
    if not os.path.exists(filepath):
        print(f"Downloading {os.path.basename(filepath)} (first-time setup)...")
        urllib.request.urlretrieve(url, filepath)
        print(f"Saved {os.path.basename(filepath)}.")


def find_and_load_image(base_name: str, label: str, color: tuple) -> np.ndarray:
    """Finds any image matching base_name.* (even with hidden/double extensions) and resizes it."""
    valid_exts = (".jpg", ".jpeg", ".png", ".webp", ".jfif", ".bmp")
    candidates = []

    # Check all files in the script directory that start with base_name
    for fname in os.listdir(SCRIPT_DIR):
        lower = fname.lower()
        if lower == base_name.lower() or lower.startswith(base_name.lower() + "."):
            if lower.endswith(valid_exts) or not os.path.splitext(lower)[1]:
                candidates.append(os.path.join(SCRIPT_DIR, fname))

    for path in candidates:
        # Use imdecode + fromfile so Windows paths with spaces or non-ASCII characters never fail
        try:
            raw_bytes = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img is not None:
                print(f"Loaded '{os.path.basename(path)}' for {label}")
                return cv2.resize(img, (WINDOW_WIDTH, WINDOW_HEIGHT))
        except Exception as e:
            print(f"Could not read {path}: {e}")

    print(f"WARNING: Could not find an image for '{base_name}' in {SCRIPT_DIR}")
    canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
    cv2.rectangle(canvas, (40, 40), (WINDOW_WIDTH - 40, WINDOW_HEIGHT - 40), color, 3)
    cv2.putText(
        canvas,
        f"Triggered: {label}",
        (60, WINDOW_HEIGHT // 2 - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Place '{base_name}.jpg' or '.png' in folder",
        (60, WINDOW_HEIGHT // 2 + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_hand_landmarks(frame: np.ndarray, hand_landmarks) -> None:
    """Draws hand keypoints and skeleton lines onto the webcam frame."""
    h, w = frame.shape[:2]
    pts = [
        (int(min(max(lm.x, 0.0), 1.0) * w), int(min(max(lm.y, 0.0), 1.0) * h))
        for lm in hand_landmarks
    ]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)


def dist2d(a, b) -> float:
    """Returns 2D Euclidean distance between two normalized landmarks."""
    return float(np.hypot(a.x - b.x, a.y - b.y))


def is_finger_extended(lm, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    """Checks if a finger is extended using wrist-to-joint distance and vertical orientation."""
    wrist = lm[WRIST]
    # A finger is extended if its tip is noticeably farther from the wrist than its PIP & MCP joints
    return (
        dist2d(lm[tip_idx], wrist) > dist2d(lm[pip_idx], wrist) * 1.12
        and dist2d(lm[tip_idx], wrist) > dist2d(lm[mcp_idx], wrist) * 1.25
    )


def classify_hands(hand_landmarks_list) -> str | None:
    """Classifies 1 or 2 detected hands into 'POINTING_UP' or 'THUMB_POINT'."""
    if not hand_landmarks_list:
        return None

    # If BOTH hands are raised in the frame -> "Absolute Cinema" (maps to POINTING_UP / andrew_tate)
    if len(hand_landmarks_list) >= 2:
        return "POINTING_UP"

    lm = hand_landmarks_list[0]
    palm_size = max(dist2d(lm[WRIST], lm[MIDDLE_MCP]), 1e-4)

    index_ext = is_finger_extended(lm, INDEX_TIP, INDEX_PIP, INDEX_MCP)
    middle_ext = is_finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
    ring_ext = is_finger_extended(lm, RING_TIP, RING_PIP, RING_MCP)
    pinky_ext = is_finger_extended(lm, PINKY_TIP, PINKY_PIP, PINKY_MCP)

    extended_count = sum([index_ext, middle_ext, ring_ext, pinky_ext])

    # 1. Only the index finger pointing up
    if index_ext and not middle_ext and not ring_ext and not pinky_ext:
        return "INDEX_POINT"

    # 2. Open single hand wave (like Jerry waving: 3 or 4 fingers extended on one hand)
    if extended_count >= 3:
        return "THUMB_POINT"

    # 3. Thumb pointing out to the side while other fingers are curled
    thumb_out_ratio = dist2d(lm[THUMB_TIP], lm[INDEX_MCP]) / palm_size
    if thumb_out_ratio > 0.65 and extended_count == 0:
        return "THUMB_POINT"

    return None


def is_hand_on_chin(hand_lm, face_lm) -> bool:
    """True if a single hand is resting near the chin/mouth (thinking pose)."""
    # Face landmarks: 10 = forehead top, 152 = chin tip, 17 = lower lip
    chin = face_lm[152]
    lip = face_lm[17]
    forehead = face_lm[10]
    face_height = max(dist2d(forehead, chin), 1e-4)

    # Target point sits between the lower lip and the chin tip
    class _P:
        pass
    target = _P()
    target.x = (chin.x + lip.x) / 2
    target.y = (chin.y + lip.y) / 2

    # Ignore open waving hands (3+ fingers up) so they still trigger the wave meme
    ext = sum([
        is_finger_extended(hand_lm, INDEX_TIP, INDEX_PIP, INDEX_MCP),
        is_finger_extended(hand_lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        is_finger_extended(hand_lm, RING_TIP, RING_PIP, RING_MCP),
        is_finger_extended(hand_lm, PINKY_TIP, PINKY_PIP, PINKY_MCP),
    ])
    if ext >= 3:
        return False

    # Any fingertip/knuckle close enough to the chin counts
    check_points = [THUMB_TIP, INDEX_TIP, INDEX_DIP, INDEX_PIP, INDEX_MCP, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP]
    closest = min(dist2d(hand_lm[i], target) for i in check_points)
    return closest < face_height * 0.25


def is_hand_on_chest(hand_lm, face_lm) -> bool:
    """True if a hand is in the chest area below the face, not open-waving and not pointing straight up."""
    chin = face_lm[152]
    forehead = face_lm[10]
    nose = face_lm[1]
    face_height = max(dist2d(forehead, chin), 1e-4)

    # Hand center (middle-finger knuckle) must sit in a zone below the chin, roughly centered on the body
    center = hand_lm[MIDDLE_MCP]
    below_chin = (center.y - chin.y) / face_height
    side_offset = abs(center.x - nose.x) / face_height
    if not (0.4 <= below_chin <= 3.0 and side_offset <= 1.5):
        return False

    # Open waving hands (3+ fingers up) shouldn't count
    ext = sum([
        is_finger_extended(hand_lm, INDEX_TIP, INDEX_PIP, INDEX_MCP),
        is_finger_extended(hand_lm, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        is_finger_extended(hand_lm, RING_TIP, RING_PIP, RING_MCP),
        is_finger_extended(hand_lm, PINKY_TIP, PINKY_PIP, PINKY_MCP),
    ])
    if ext >= 3:
        return False

    # A finger pointing straight up is the normal index-point meme, not a chest point
    if is_finger_extended(hand_lm, INDEX_TIP, INDEX_PIP, INDEX_MCP):
        dx = hand_lm[INDEX_TIP].x - hand_lm[INDEX_MCP].x
        dy = hand_lm[INDEX_TIP].y - hand_lm[INDEX_MCP].y
        length = max(float(np.hypot(dx, dy)), 1e-4)
        if dy / length < -0.6:
            return False

    return True


def compute_eyebrow_score(face_result) -> float:
    """Computes a head-tilt-invariant eyebrow raise score (0.0 to 1.0) using 3D Face Blendshapes."""
    if face_result.face_blendshapes:
        scores = {b.category_name: b.score for b in face_result.face_blendshapes[0]}
        brow_inner_up = scores.get("browInnerUp", 0.0)
        brow_outer_left = scores.get("browOuterUpLeft", 0.0)
        brow_outer_right = scores.get("browOuterUpRight", 0.0)
        brow_down_left = scores.get("browDownLeft", 0.0)
        brow_down_right = scores.get("browDownRight", 0.0)

        # Combine direct eyebrow raise with The Rock's classic asymmetric brow (one up, one furrowed)
        max_outer_up = max(brow_outer_left, brow_outer_right)
        asymmetry_boost = (
            max(
                brow_outer_left + brow_down_right,
                brow_outer_right + brow_down_left,
            )
            * 0.55
        )
        return float(max(brow_inner_up, max_outer_up, asymmetry_boost))

    return 0.0


WINDOW_NAME = "Gesture Meme Matcher"


def fit_to_window(img: np.ndarray, win_name: str) -> np.ndarray:
    """Scales img to fill the current window size while keeping aspect ratio (letterboxed)."""
    try:
        _, _, win_w, win_h = cv2.getWindowImageRect(win_name)
    except cv2.error:
        return img
    if win_w <= 0 or win_h <= 0:
        return img

    h, w = img.shape[:2]
    scale = min(win_w / w, win_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    x0, y0 = (win_w - new_w) // 2, (win_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def main():
    ensure_model_downloaded(HAND_MODEL_PATH, HAND_MODEL_URL)
    ensure_model_downloaded(FACE_MODEL_PATH, FACE_MODEL_URL)

    memes = {
        "POINTING_UP": find_and_load_image(MEME_BASENAMES["POINTING_UP"], "Absolute Cinema (Two Hands)", (0, 215, 255)),
        "INDEX_POINT": find_and_load_image(MEME_BASENAMES["INDEX_POINT"], "Index Finger Point", (255, 255, 0)),
        "THUMB_POINT": find_and_load_image(MEME_BASENAMES["THUMB_POINT"], "Wave / Thumb Point", (255, 180, 0)),
        "EYEBROW_RAISE": find_and_load_image(MEME_BASENAMES["EYEBROW_RAISE"], "Eyebrow Raise", (0, 255, 128)),
        "THINKING": find_and_load_image(MEME_BASENAMES["THINKING"], "Thinking (Hand on Chin)", (255, 0, 200)),
        "CHEST_POINT": find_and_load_image(MEME_BASENAMES["CHEST_POINT"], "Pointing at Chest", (0, 200, 255)),
    }
    blank_canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)

    # Use RunningMode.VIDEO so MediaPipe tracks landmarks smoothly across frames
    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    face_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH * 2, WINDOW_HEIGHT)

    # 5-frame history buffer to eliminate flickering
    trigger_history = deque(maxlen=5)
    brow_threshold = 0.30
    last_timestamp_ms = 0

    with (
        vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker,
        vision.FaceLandmarker.create_from_options(face_options) as face_landmarker,
    ):
        print("Running Gesture Meme Matcher.")
        print("Controls in webcam window: [q] Quit | [+] Raise eyebrow threshold | [-] Lower eyebrow threshold")
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Strictly increasing timestamp in ms required by RunningMode.VIDEO
            now_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(last_timestamp_ms + 1, now_ms)
            last_timestamp_ms = timestamp_ms

            raw_trigger = None
            brow_score = 0.0

            # 1. Detect face first (needed for both hand-on-chin and eyebrow raise)
            face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
            face_found = bool(face_result.face_landmarks)

            # 2. Detect hands (supports 1 or 2 hands)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
            if hand_result.hand_landmarks:
                for hand_landmarks in hand_result.hand_landmarks:
                    draw_hand_landmarks(frame, hand_landmarks)
                raw_trigger = classify_hands(hand_result.hand_landmarks)

                # Thinking pose: exactly one hand resting on the chin overrides other single-hand gestures
                if face_found and len(hand_result.hand_landmarks) == 1:
                    if is_hand_on_chin(hand_result.hand_landmarks[0], face_result.face_landmarks[0]):
                        raw_trigger = "THINKING"

                # Chest point: every detected hand (1 or 2) is on your chest, like Tom
                if raw_trigger != "THINKING" and face_found:
                    face_lm = face_result.face_landmarks[0]
                    if all(is_hand_on_chest(h, face_lm) for h in hand_result.hand_landmarks):
                        raw_trigger = "CHEST_POINT"

            # 3. Eyebrow raise (only if nothing else triggered)
            if face_found:
                brow_score = compute_eyebrow_score(face_result)
                if raw_trigger is None and brow_score >= brow_threshold:
                    raw_trigger = "EYEBROW_RAISE"

            # Smooth triggers across last 5 frames so memes stay stable
            trigger_history.append(raw_trigger)
            most_common_trigger, count = Counter(trigger_history).most_common(1)[0]
            stable_trigger = most_common_trigger if count >= 2 else None

            output_canvas = memes.get(stable_trigger, blank_canvas)

            # Draw live HUD bar at the bottom of the webcam window so you can see detection status
            cv2.rectangle(frame, (0, WINDOW_HEIGHT - 40), (WINDOW_WIDTH, WINDOW_HEIGHT), (20, 20, 20), -1)
            status_text = f"Active: {stable_trigger or 'NONE'} | Brow: {brow_score:.2f}/{brow_threshold:.2f} (+/- to tune)"
            cv2.putText(
                frame,
                status_text,
                (12, WINDOW_HEIGHT - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 180) if stable_trigger else (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            combined = np.hstack((frame, output_canvas))  # webcam on left, meme on right
            cv2.imshow(WINDOW_NAME, fit_to_window(combined, WINDOW_NAME))

            key = cv2.waitKey(5) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("+"), ord("=")):
                brow_threshold = min(0.85, brow_threshold + 0.03)
            elif key in (ord("-"), ord("_")):
                brow_threshold = max(0.10, brow_threshold - 0.03)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()