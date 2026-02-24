"""
Feature 4: Volume Consistency (RMS)
=====================================
Presentation Analyser — Audio Module (INF2009)

Reuses the RMS value already computed by audio_analyser.py.
Tracks volume over time to detect uneven projection.

Complexity per call: O(1) — deque append + arithmetic.
No loops, no inference model required.
"""

import numpy as np
from collections import deque

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
VOLUME_WINDOW       = 100      # rolling window in chunks (~8 seconds at 80ms)
LOW_VOLUME_FACTOR   = 0.5      # RMS below (mean * factor) = too quiet warning
HIGH_VOLUME_FACTOR  = 2.0      # RMS above (mean * factor) = too loud warning
MIN_CHUNKS_BEFORE   = 10       # wait N chunks before giving feedback


def init(state: dict) -> None:
    """
    Initialise volume tracking fields in shared state.
    Called once by audio_analyser.py before the loop starts.
    """
    state["volume_current_rms"] = 0.0
    state["volume_mean_rms"]    = 0.0
    state["volume_feedback"]    = "ok"   # "too_quiet" | "too_loud" | "ok"
    state["volume_history"]     = deque(maxlen=VOLUME_WINDOW)  # O(1) append
    print("[Volume] Ready.")


def process(chunk_bytes: bytes, state: dict, rms: float) -> None:
    """
    Called every chunk by audio_analyser.py — including silent chunks.
    rms passed directly from analyser — no recomputation.

    Writes to state:
      volume_current_rms — RMS of current chunk
      volume_mean_rms    — rolling mean over window
      volume_feedback    — "too_quiet", "too_loud", or "ok"
    """
    state["volume_current_rms"] = rms
    state["volume_history"].append(rms)   # O(1)

    n = len(state["volume_history"])
    if n < MIN_CHUNKS_BEFORE:
        return

    # np.mean over deque — O(k), k = VOLUME_WINDOW = 100, constant cost
    mean_rms = float(np.mean(state["volume_history"]))
    state["volume_mean_rms"] = mean_rms

    if mean_rms == 0:
        return

    # Feedback — O(1) comparisons
    if rms < mean_rms * LOW_VOLUME_FACTOR:
        state["volume_feedback"] = "too_quiet"
    elif rms > mean_rms * HIGH_VOLUME_FACTOR:
        state["volume_feedback"] = "too_loud"
    else:
        state["volume_feedback"] = "ok"
