# Gesture Meme Matcher

Raise an eyebrow, point up, or rest your hand on your chin to trigger a reaction image. A single OpenCV window shows your mirrored webcam feed on the left and the matching meme on the right.

## Run on Windows

Use a webcam, Python 3.11, and PowerShell. From the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gesture_meme_matcher_updated.py
```

The first launch downloads two MediaPipe landmark models from Google if they are missing. The script processes camera frames locally and does not record them or send them to a server.

## Try a gesture

| Action | Trigger |
| --- | --- |
| Show both hands away from your chest | `POINTING_UP` |
| Extend only your index finger | `INDEX_POINT` |
| Show an open palm or extend your thumb sideways | `THUMB_POINT` |
| Rest one hand on your chin | `THINKING` |
| Place your hand or hands on your chest | `CHEST_POINT` |
| Raise an eyebrow with your hands out of view | `EYEBROW_RAISE` |

Focus the webcam window and press **q** to quit. Press **−** to make eyebrow detection more sensitive or **+** to reduce false triggers. The status bar shows the current score and threshold.

## How it works

[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) tracks up to two hands and one face. The [Python script](gesture_meme_matcher_updated.py) checks finger positions, hand proximity to the face and chest, and eyebrow scores. Hand gestures take priority over eyebrow reactions. A rolling five-frame vote reduces flicker.

To change a reaction, replace the corresponding image beside the script or edit `MEME_BASENAMES`. Keep only one file per base name. If an image cannot be read, the app shows a text label instead.
