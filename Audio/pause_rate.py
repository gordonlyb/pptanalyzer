"""
Feature 2: Pause Detection & Speaking Rate
==========================================
Presentation Analyser — Audio Module (INF2009)

Reuses the RMS value already computed by audio_analyser.py.
Zero additional audio processing — O(1) per chunk.

Pause  : sustained silence beyond PAUSE_THRESHOLD_SEC
Rate   : estimated from speech/silence transitions + Vosk word count

Complexity per call: O(1) — all arithmetic, no loops.
"""

import time

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PAUSE_THRESHOLD_SEC = 1.5    # silence longer than this = a pause
IDEAL_WPM_LOW       = 120    # recommended presentation pace lower bound
IDEAL_WPM_HIGH      = 150    # recommended presentation pace upper bound
CHUNK_MS            = 80


def init(state: dict) -> None:
    """
    Initialise pause and rate tracking fields in shared state.
    Called once by audio_analyser.py before the loop starts.
    """
    state["pause_count"]          = 0
    state["pause_total_sec"]      = 0.0
    state["speaking_rate_wpm"]    = 0.0
    state["in_silence"]           = False
    state["silence_start"]        = None
    state["speech_chunks"]        = 0      # chunks where RMS >= threshold
    state["total_chunks"]         = 0      # all chunks seen
    state["rate_feedback"]        = "ok"   # "too_fast" | "too_slow" | "ok"
    print("[PauseRate] Ready.")


def process(chunk_bytes: bytes, state: dict, rms: float) -> None:
    """
    Called every chunk by audio_analyser.py — including silent chunks.
    rms is passed in directly (already computed by analyser, no recompute).

    Writes to state:
      pause_count       — number of pauses detected
      pause_total_sec   — cumulative pause duration
      speaking_rate_wpm — estimated words per minute
      rate_feedback     — "too_fast", "too_slow", or "ok"
      in_silence        — current silence flag (bool)
    """
    now       = time.monotonic()
    threshold = state["rms_threshold"]

    state["total_chunks"] += 1

    if rms >= threshold:
        # --- Speaking ---
        state["speech_chunks"] += 1

        if state["in_silence"] and state["silence_start"] is not None:
            # Silence just ended — measure pause duration
            pause_dur = now - state["silence_start"]
            if pause_dur >= PAUSE_THRESHOLD_SEC:
                state["pause_count"]     += 1
                state["pause_total_sec"] += pause_dur

        state["in_silence"]    = False
        state["silence_start"] = None

    else:
        # --- Silence ---
        if not state["in_silence"]:
            state["silence_start"] = now   # mark silence start
        state["in_silence"] = True

    # --- Speaking rate estimate ---
    # Approximate: average English speaker ~2.5 syllables/sec when speaking
    # WPM = (speech_chunks * CHUNK_MS / 1000) * 2.5 * 60 / 4.5
    # (4.5 syllables per word average)
    speech_sec = state["speech_chunks"] * CHUNK_MS / 1000
    elapsed    = now - state["session_start"]

    if elapsed > 5.0:   # wait 5s before reporting rate — avoid cold-start noise
        state["speaking_rate_wpm"] = (speech_sec / elapsed) * 150.0
        # 150 WPM calibration constant — adjust after testing with real speech

    # --- Rate feedback flag — O(1) comparison ---
    wpm = state["speaking_rate_wpm"]
    if wpm > IDEAL_WPM_HIGH:
        state["rate_feedback"] = "too_fast"
    elif 0 < wpm < IDEAL_WPM_LOW:
        state["rate_feedback"] = "too_slow"
    else:
        state["rate_feedback"] = "ok"
