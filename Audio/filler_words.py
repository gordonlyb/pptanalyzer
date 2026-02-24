"""
Feature 1: Filler Word Detection
=================================
Presentation Analyser — Audio Module (INF2009)

Exposes a single process(chunk_bytes, state) function.
All state is written into the shared state dict — no globals.

Complexity per call:
  - AcceptWaveform : O(n), n = chunk samples
  - extract        : O(w), w = words in result
  - deque.append   : O(1)
No nested loops.
"""

import json
from collections import deque

from vosk import KaldiRecognizer, Model

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH      = "Audio/vosk-model-small-en-us-0.15"
RATE            = 16000
RATE_WINDOW_SEC = 30
CHUNK_MS        = 80

# frozenset: O(1) membership lookup
FILLERS = frozenset({
    "um", "uh", "like", "you know", "so", "basically",
    "literally", "actually", "right", "okay", "well"
})


def init(state: dict) -> None:
    """
    Initialise Vosk model and inject recogniser into state.
    Called once by audio_analyser.py before the loop starts.
    Model loading is expensive — done once, reused every chunk.
    """
    print(f"[Filler] Loading Vosk model from '{MODEL_PATH}' ...")
    model       = Model(MODEL_PATH)
    rec         = KaldiRecognizer(model, RATE)
    rec.SetWords(True)

    state["filler_rec"]          = rec
    state["filler_total"]        = 0
    state["filler_rate_per_min"] = 0.0
    state["filler_last"]         = ""
    # deque maxlen auto-evicts oldest — O(1) append
    state["filler_times"]        = deque(
        maxlen=int(RATE_WINDOW_SEC * 1000 / CHUNK_MS)
    )
    print("[Filler] Ready.")


def _extract(text: str) -> list:
    """
    O(w) scan — no nested loops.
    frozenset lookup is O(1) per word.
    """
    return [w for w in text.lower().split() if w in FILLERS]


def process(chunk_bytes: bytes, state: dict) -> None:
    """
    Called every chunk by audio_analyser.py.
    Skipped automatically if RMS gate failed (chunk not passed).

    Writes to state:
      filler_total        — cumulative count
      filler_rate_per_min — rolling rate over last 30s
      filler_last         — most recently detected filler word
    """
    import time

    rec      = state["filler_rec"]
    accepted = rec.AcceptWaveform(chunk_bytes)

    result   = json.loads(rec.Result() if accepted else rec.PartialResult())
    text     = result.get("text") or result.get("partial", "")
    if not text:
        return

    found = _extract(text)
    if not found:
        return

    now     = time.monotonic()
    elapsed = now - state["session_start"]

    for filler in found:
        state["filler_total"] += 1
        state["filler_last"]   = filler
        state["filler_times"].append(now)

    # Rolling rate — O(1) len() on deque
    window   = min(elapsed, RATE_WINDOW_SEC)
    state["filler_rate_per_min"] = (
        (len(state["filler_times"]) / window) * 60 if window > 0 else 0.0
    )
