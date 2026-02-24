"""
FacialExpression/expression.py
================================
Presentation Analyser — Facial Expression Module (INF2009)

Refactored from original to:
  - Accept shared_results dict for integration with main.py
  - Write emotion results into shared state instead of printing only
  - Retain all original optimisations (frame skip, resize, haar cascade)

Core pinning handled externally by main.py:
    os.sched_setaffinity(0, {0})
"""

import os
import time

import cv2
from deepface import DeepFace

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FRAME_SKIP    = 2      # process every Nth frame
RESIZE_WIDTH  = 320    # smaller frame = faster inference
DISPLAY_WIDTH = 640
CAP_WIDTH     = 640
CAP_HEIGHT    = 480
CAP_FPS       = 15


def init(state: dict) -> None:
    """
    Register facial expression keys into shared state.
    Called once by main.py before threads start.
    """
    state["emotion"]            = "neutral"
    state["emotion_confidence"] = 0.0
    state["emotion_fps"]        = 0.0
    print("[Facial] Ready.")


class FacialExpressionDetector:
    """
    Instantiated by main.py.
    Exposes process_video() which blocks until stopped.
    Writes emotion results into shared_results continuously.
    """

    def __init__(
        self,
        shared_results: dict = None,
        frame_skip: int = FRAME_SKIP,
        resize_width: int = RESIZE_WIDTH
    ):
        self.frame_skip   = frame_skip
        self.resize_width = resize_width
        self.frame_count  = 0
        self.state        = shared_results if shared_results is not None else {}

        # Haar cascade — fast face detection gate before DeepFace
        # Avoids running DeepFace on frames with no face — largest CPU saving
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        print(
            f"[Facial] Initialized | "
            f"Frame skip: {frame_skip} | Resize: {resize_width}px"
        )

    def _detect_emotion(self, frame) -> tuple:
        """
        DeepFace inference — O(n) in pixel count of resized frame.
        enforce_detection=False prevents crash on partial faces.
        Returns (emotion_str, confidence_float).
        """
        try:
            result = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                silent=True
            )
            if isinstance(result, list):
                result = result[0]
            emotion    = result["dominant_emotion"]
            confidence = result["emotion"][emotion]
            return emotion, confidence
        except Exception:
            # Return last known values on failure — no crash, no stale None
            return (
                self.state.get("emotion", "neutral"),
                self.state.get("emotion_confidence", 0.0)
            )

    def process_video(self, source: int = 0) -> None:
        """
        Main video capture and inference loop.
        Runs on whichever core main.py pins this thread to.
        Writes to shared state — does not own the terminal.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("[Facial] ERROR: Cannot open video source.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAP_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          CAP_FPS)

        print("[Facial] Video capture started. Press 'q' on display to stop.")

        fps_start   = time.monotonic()
        fps_frames  = 0
        fps         = 0.0

        color_map = {
            "happy"   : (0, 255, 0),
            "sad"     : (255, 0, 0),
            "angry"   : (0, 0, 255),
            "surprise": (0, 255, 255),
            "fear"    : (128, 0, 128),
            "disgust" : (0, 165, 255),
            "neutral" : (200, 200, 200),
        }

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            fps_frames       += 1

            # FPS counter — update every second
            now = time.monotonic()
            if now - fps_start > 1.0:
                fps       = fps_frames / (now - fps_start)
                fps_start = now
                fps_frames = 0

            # Process every Nth frame only — skip frames reduce CPU by 1/N
            if self.frame_count % self.frame_skip == 0:
                h, w  = frame.shape[:2]
                scale = self.resize_width / w
                small = cv2.resize(frame, (self.resize_width, int(h * scale)))

                # Haar cascade gate — O(n) in pixel count, ~1ms
                # Only run DeepFace if a face is actually detected
                gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )

                if len(faces) > 0:
                    emotion, confidence = self._detect_emotion(small)
                    # Write to shared state — read by main.py aggregator
                    self.state["emotion"]            = emotion
                    self.state["emotion_confidence"] = confidence
                    self.state["emotion_fps"]        = fps

            # --- Display ---
            display = frame.copy()
            emotion    = self.state.get("emotion", "neutral")
            confidence = self.state.get("emotion_confidence", 0.0)

            cv2.putText(
                display,
                f"Mood: {emotion} ({confidence:.1f}%)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
            cv2.putText(
                display,
                f"FPS: {fps:.1f}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )

            border = color_map.get(emotion.lower(), (255, 255, 255))
            cv2.rectangle(
                display, (0, 0),
                (display.shape[1] - 1, display.shape[0] - 1),
                border, 5
            )

            cv2.imshow("Presentation Analyser — Facial", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("[Facial] Video stopped.")


# ---------------------------------------------------------------------------
# Standalone entry point — test facial module independently
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    os.sched_setaffinity(0, {0})
    os.environ["OMP_NUM_THREADS"]      = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"]      = "1"

    state = {}
    init(state)
    FacialExpressionDetector(shared_results=state).process_video(source=0)