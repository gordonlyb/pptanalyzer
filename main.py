"""
main.py — Presentation Analyser
=================================
INF2009 Edge Computing (SIT)

Runs two inference modules simultaneously on a Raspberry Pi 5:
  Core 0 — FacialExpression  (DeepFace)
  Core 1 — Audio             (Vosk + librosa YIN)
  Core 3 — Main thread       (aggregator + terminal summary)

No cloud. All inference and feedback is local.
Press Ctrl+C to end the session and print the full summary.

Usage:
    source audioenv/bin/activate
    python3 main.py
"""

import os
import threading
import time

# Must be set before any numpy/cv2 import
# Prevents OpenBLAS/MKL spawning extra threads that fight for cores
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"]      = "1"

from Audio.audio_analyser        import AudioAnalyser
from FacialExpression.expression import FacialExpressionDetector, init as facial_init

# ---------------------------------------------------------------------------
# Shared results — single dict, no locks needed
# Audio writes audio keys, Facial writes facial keys — zero key collision
# Each module init() registers its own keys
# ---------------------------------------------------------------------------
shared_results: dict = {}

# ---------------------------------------------------------------------------
# Session configuration — change here only, not inside module files
# ---------------------------------------------------------------------------
SESSION_SECONDS = 600      # Ctrl+C to stop early
RMS_THRESHOLD   = 300.0    # silence gate — tune after audio test
AUDIO_DEVICE    = 0        # from sd.query_devices()
VIDEO_SOURCE    = 0        # camera index


def _run_audio() -> None:
    """Audio module — pinned to Core 1."""
    os.sched_setaffinity(0, {1})
    AudioAnalyser(
        shared_results=shared_results,
        session_seconds=SESSION_SECONDS,
        rms_threshold=RMS_THRESHOLD,
    ).run()


def _run_facial() -> None:
    """Facial expression module — pinned to Core 0."""
    os.sched_setaffinity(0, {0})
    FacialExpressionDetector(
        shared_results=shared_results
    ).process_video(source=VIDEO_SOURCE)


def _run_aggregator(stop_event: threading.Event) -> None:
    """
    Aggregator — main thread (Core 3 effectively).
    Prints combined live summary every 5 seconds.
    Reads shared_results only — never writes to it.
    """
    time.sleep(8)   # wait for modules to warm up

    while not stop_event.is_set():
        print(
            f"\n[LIVE] "
            f"Emotion: {shared_results.get('emotion', 'neutral'):10s}"
            f"({shared_results.get('emotion_confidence', 0.0):4.1f}%) | "
            f"Fillers: {shared_results.get('filler_total', 0):3d} "
            f"({shared_results.get('filler_rate_per_min', 0.0):.1f}/min) | "
            f"Pauses: {shared_results.get('pause_count', 0):2d} | "
            f"Rate: {shared_results.get('speaking_rate_wpm', 0.0):5.0f}wpm "
            f"[{shared_results.get('rate_feedback', 'ok')}] | "
            f"Pitch: [{shared_results.get('pitch_feedback', 'ok')}] | "
            f"Vol: [{shared_results.get('volume_feedback', 'ok')}]"
        )
        time.sleep(5)


def _print_final_summary() -> None:
    """Combined session report — printed once on exit."""
    print("\n" + "=" * 75)
    print("PRESENTATION SESSION SUMMARY")
    print("=" * 75)

    print("\n  AUDIO")
    print(f"    Filler words  : {shared_results.get('filler_total', 0)} "
          f"({shared_results.get('filler_rate_per_min', 0.0):.1f}/min)")
    print(f"    Pauses        : {shared_results.get('pause_count', 0)} "
          f"(total {shared_results.get('pause_total_sec', 0.0):.1f}s)")
    print(f"    Speaking rate : {shared_results.get('speaking_rate_wpm', 0.0):.0f} wpm "
          f"— {shared_results.get('rate_feedback', 'ok')}")
    print(f"    Pitch         : variance {shared_results.get('pitch_variance', 0.0):.1f} Hz "
          f"— {shared_results.get('pitch_feedback', 'ok')}")
    print(f"    Volume        : {shared_results.get('volume_mean_rms', 0.0):.0f} RMS "
          f"— {shared_results.get('volume_feedback', 'ok')}")

    print("\n  FACIAL")
    print(f"    Last emotion  : {shared_results.get('emotion', 'neutral')} "
          f"({shared_results.get('emotion_confidence', 0.0):.1f}%)")

    print("\n  SUGGESTIONS")
    print("  " + "-" * 71)
    suggestions = []

    if shared_results.get("filler_rate_per_min", 0) > 5:
        suggestions.append(
            f"  - Reduce filler words ({shared_results['filler_rate_per_min']:.1f}/min). "
            f"Pause instead of saying '{shared_results.get('filler_last', 'um')}'."
        )
    if shared_results.get("rate_feedback") == "too_fast":
        suggestions.append(
            f"  - Slow down ({shared_results.get('speaking_rate_wpm', 0):.0f} wpm). "
            f"Target 120-150 wpm."
        )
    if shared_results.get("rate_feedback") == "too_slow":
        suggestions.append(
            f"  - Speed up slightly ({shared_results.get('speaking_rate_wpm', 0):.0f} wpm). "
            f"Target 120-150 wpm."
        )
    if shared_results.get("pitch_feedback") == "monotone":
        suggestions.append(
            "  - Vary your tone. Monotone delivery reduces audience engagement."
        )
    if shared_results.get("volume_feedback") == "too_quiet":
        suggestions.append("  - Project your voice more. Volume was consistently low.")
    if shared_results.get("pause_count", 0) == 0:
        suggestions.append("  - Use deliberate pauses for emphasis.")
    if shared_results.get("emotion") in ("sad", "angry", "fear", "disgust"):
        suggestions.append(
            f"  - Expression detected as '{shared_results.get('emotion')}'. "
            f"Aim for neutral or positive expressions when presenting."
        )

    if not suggestions:
        print("  Great session! No major issues detected.")
    else:
        for s in suggestions:
            print(s)

    print("=" * 75)


if __name__ == "__main__":
    print("=" * 75)
    print("  Presentation Analyser — INF2009 Edge Computing (SIT)")
    print("=" * 75)
    print(f"  Audio device  : {AUDIO_DEVICE}")
    print(f"  Video source  : {VIDEO_SOURCE}")
    print(f"  RMS threshold : {RMS_THRESHOLD}")
    print(f"  Session limit : {SESSION_SECONDS}s (Ctrl+C to stop early)")
    print("=" * 75)

    # Each module registers its own keys — main.py stays unaware of internals
    shared_results["rms_threshold"] = RMS_THRESHOLD
    shared_results["session_start"] = None
    facial_init(shared_results)

    stop_event = threading.Event()

    threads = [
        threading.Thread(target=_run_audio,  name="Audio",  daemon=True),
        threading.Thread(target=_run_facial, name="Facial", daemon=True),
    ]

    for t in threads:
        t.start()

    try:
        _run_aggregator(stop_event)
    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C received — ending session...")
        stop_event.set()

    for t in threads:
        t.join(timeout=3)

    _print_final_summary()
