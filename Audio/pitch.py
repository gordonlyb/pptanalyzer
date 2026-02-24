"""
Feature 3: Pitch Variation (F0)
================================
Presentation Analyser — Audio Module (INF2009)

Uses librosa YIN algorithm for F0 extraction.
Only runs on speech chunks (RMS gate passed) — skipped on silence.

YIN complexity : O(n log n) via FFT internally — librosa implementation
Deque append   : O(1)
No nested loops in this file.

Why YIN over pYIN:
  pYIN is more accurate but ~2-3x slower.
  YIN at 16kHz / 1280 samples takes ~3-5ms on Pi 5 — fits the budget.
"""

import numpy as np
from collections import deque

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PITCH_WINDOW        = 50        # number of chunks to track for variance
F0_MIN_HZ           = 75.0     # human voice lower bound
F0_MAX_HZ           = 300.0    # human voice upper bound
MONOTONE_THRESHOLD  = 15.0     # Hz std dev below this = monotone warning
RATE                = 16000


def init(state: dict) -> None:
    """
    Initialise pitch tracking fields in shared state.
    Called once by audio_analyser.py before the loop starts.
    """
    state["pitch_current_hz"]  = 0.0
    state["pitch_variance"]    = 0.0
    state["pitch_feedback"]    = "ok"    # "monotone" | "ok"
    state["pitch_history"]     = deque(maxlen=PITCH_WINDOW)  # O(1) append
    print("[Pitch] Ready.")


def process(chunk_bytes: bytes, state: dict) -> None:
    """
    Called every speech chunk (silence already filtered by analyser).

    Writes to state:
      pitch_current_hz  — F0 of current chunk in Hz
      pitch_variance    — std dev of F0 over rolling window
      pitch_feedback    — "monotone" if variance too low, else "ok"
    """
    import librosa

    # Convert bytes -> float32 normalised [-1, 1] — O(n) numpy op
    samples = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32)
    samples /= 32768.0   # int16 max — normalise in-place, no copy

    # YIN F0 extraction — O(n log n) internally, ~3-5ms on Pi 5
    f0 = librosa.yin(
        samples,
        fmin=F0_MIN_HZ,
        fmax=F0_MAX_HZ,
        sr=RATE
    )

    # f0 is an array of frame-level estimates — take median for robustness
    # median is O(n log n) but n here is ~5-10 frames, effectively O(1)
    f0_median = float(np.median(f0))

    # Reject unvoiced frames (librosa returns fmin for silence)
    if f0_median <= F0_MIN_HZ:
        return

    state["pitch_current_hz"] = f0_median
    state["pitch_history"].append(f0_median)   # O(1)

    # Variance over rolling window — O(k), k = PITCH_WINDOW = 50, constant
    if len(state["pitch_history"]) >= 5:
        state["pitch_variance"] = float(np.std(state["pitch_history"]))

    # Feedback flag — O(1)
    state["pitch_feedback"] = (
        "monotone" if state["pitch_variance"] < MONOTONE_THRESHOLD else "ok"
    )
