"""
Audio Analyser — Orchestrator
==============================
Presentation Analyser — Audio Module (INF2009)

Runs all 4 audio features on a single core from one capture loop.
One audio stream, one RMS computation per chunk, four feature processors.

Core pinning is handled externally by main.py:
    os.sched_setaffinity(0, {1})

Architecture per loop iteration (worst case ~55ms on Pi 5):
  1. Get chunk from queue        O(1)       ~0.01ms
  2. Compute RMS                 O(n)       ~0.1ms
  3. volume.process()            O(1)       ~0.1ms   (reuses RMS)
  4. pause_rate.process()        O(1)       ~0.1ms   (reuses RMS)
  5. pitch.process()             O(n log n) ~4ms     (speech only)
  6. filler_words.process()      O(n)       ~50ms    (speech only)
  7. Print summary line          O(1)       ~0.1ms
  Total                                    ~55ms     (well within 100ms)

No nested loops in the hot path.
"""

import os
import queue
import time

import numpy as np
import sounddevice as sd

# Feature modules
from Audio import filler_words, pause_rate, pitch, volume

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RATE          = 16000
CHANNELS      = 1
DTYPE         = "int16"
CHUNK_MS      = 80
CHUNK_SAMPLES = int(RATE * CHUNK_MS / 1000)   # 1280 samples
DEVICE        = 0                              # C270 webcam mic

# Shared audio queue — lock-free single-producer single-consumer
_audio_q: queue.SimpleQueue = queue.SimpleQueue()


def _audio_callback(indata, frames, time_info, status) -> None:
    """
    Runs on sounddevice audio thread.
    O(1): enqueue bytes only — zero processing here.
    """
    if status:
        print(f"[WARN] {status}")
    _audio_q.put(bytes(indata))


def _compute_rms(chunk_bytes: bytes) -> float:
    """
    Single O(n) pass via numpy BLAS dot product.
    Computed once per chunk, passed to all features that need it.
    """
    s = np.frombuffer(chunk_bytes, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.dot(s, s) / len(s)))


def _format_time(seconds: float) -> str:
    """O(1) MM:SS formatter."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _print_status(state: dict, elapsed: float) -> None:
    """
    Single-line rolling status — O(1).
    Overwrites current line so terminal stays clean.
    """
    print(
        f"\r[{_format_time(elapsed)}] "
        f"Fillers:{state['filler_total']:3d}({state['filler_rate_per_min']:4.1f}/m) | "
        f"Pauses:{state['pause_count']:2d} | "
        f"Rate:{state['speaking_rate_wpm']:5.0f}wpm({state['rate_feedback']}) | "
        f"Pitch:{state['pitch_current_hz']:5.1f}Hz({state['pitch_feedback']}) | "
        f"Vol:{state['volume_current_rms']:5.0f}({state['volume_feedback']})",
        end="", flush=True
    )


class AudioAnalyser:
    """
    Instantiated by main.py.
    Exposes run() which blocks until session ends or KeyboardInterrupt.
    Writes results continuously into self.state for main.py to read.
    """

    def __init__(
        self,
        shared_results: dict = None,
        session_seconds: int = 600,
        rms_threshold: float = 300.0
    ):
        self.session_seconds = session_seconds
        self.rms_threshold   = rms_threshold

        # Shared results dict — written here, read by main.py aggregator
        self.state = shared_results if shared_results is not None else {}

        # Inject config into state so feature modules can read it
        self.state["rms_threshold"] = rms_threshold
        self.state["session_start"] = None   # set at loop start

    def _init_features(self) -> None:
        """
        Initialise all four feature modules.
        Called once before the loop — model loading happens here.
        """
        filler_words.init(self.state)
        pause_rate.init(self.state)
        pitch.init(self.state)
        volume.init(self.state)

    def run(self) -> None:
        """
        Main capture and processing loop.
        Runs entirely on whichever core this thread is pinned to by main.py.
        """
        self._init_features()

        self.state["session_start"] = time.monotonic()
        session_start = self.state["session_start"]

        loop_times = []

        print("\n[Audio] Session started. Press Ctrl+C to stop early.")
        print("-" * 75)

        sd.default.device = (DEVICE, None)

        try:
            with sd.RawInputStream(
                samplerate=RATE,
                channels=CHANNELS,
                dtype=DTYPE,
                blocksize=CHUNK_SAMPLES,
                callback=_audio_callback
            ):
                while (time.monotonic() - session_start) < self.session_seconds:
                    t0 = time.monotonic()

                    # 1. Get chunk — O(1)
                    chunk = _audio_q.get()

                    # 2. RMS — computed once, reused by volume + pause_rate
                    rms = _compute_rms(chunk)

                    # 3. Volume — O(1), always runs (tracks all chunks)
                    volume.process(chunk, self.state, rms)

                    # 4. Pause + rate — O(1), always runs (tracks silence too)
                    pause_rate.process(chunk, self.state, rms)

                    # 5 & 6 — only on speech chunks (skip Vosk + YIN on silence)
                    if rms >= self.rms_threshold:

                        # 5. Pitch — O(n log n), ~4ms
                        pitch.process(chunk, self.state)

                        # 6. Filler words — O(n), ~50ms
                        filler_words.process(chunk, self.state)

                    # 7. Status line — O(1)
                    elapsed = time.monotonic() - session_start
                    _print_status(self.state, elapsed)

                    loop_times.append((time.monotonic() - t0) * 1000)

        except KeyboardInterrupt:
            print("\n[Audio] Stopped by user.")

        self._print_summary(time.monotonic() - session_start, loop_times)

    def _print_summary(self, elapsed: float, loop_times: list) -> None:
        """Session summary — called once after loop ends."""
        print("\n" + "=" * 75)
        print("AUDIO SESSION SUMMARY")
        print("=" * 75)
        print(f"  Duration            : {_format_time(elapsed)}")
        print(f"  Filler words        : {self.state.get('filler_total', 0)} "
              f"({self.state.get('filler_rate_per_min', 0):.1f}/min)")
        print(f"  Pauses detected     : {self.state.get('pause_count', 0)} "
              f"(total {self.state.get('pause_total_sec', 0):.1f}s)")
        print(f"  Speaking rate       : {self.state.get('speaking_rate_wpm', 0):.0f} wpm "
              f"— {self.state.get('rate_feedback', '')}")
        print(f"  Pitch variance      : {self.state.get('pitch_variance', 0):.1f} Hz "
              f"— {self.state.get('pitch_feedback', '')}")
        print(f"  Avg volume (RMS)    : {self.state.get('volume_mean_rms', 0):.0f}")
        if loop_times:
            print(f"  Avg loop latency    : {np.mean(loop_times):.1f} ms")
            print(f"  Max loop latency    : {np.max(loop_times):.1f} ms")
        print("=" * 75)
        self._print_suggestions()

    def _print_suggestions(self) -> None:
        """Generate human-readable suggestions from state — O(1)."""
        print("\nSUGGESTIONS")
        print("-" * 75)
        suggestions = []

        if self.state.get("filler_rate_per_min", 0) > 5:
            suggestions.append(
                f"  - High filler word usage ({self.state['filler_rate_per_min']:.1f}/min). "
                f"Try pausing instead of saying '{self.state.get('filler_last', 'um')}'."
            )
        if self.state.get("rate_feedback") == "too_fast":
            suggestions.append(
                f"  - Speaking too fast ({self.state['speaking_rate_wpm']:.0f} wpm). "
                f"Aim for 120-150 wpm."
            )
        if self.state.get("rate_feedback") == "too_slow":
            suggestions.append(
                f"  - Speaking too slow ({self.state['speaking_rate_wpm']:.0f} wpm). "
                f"Aim for 120-150 wpm."
            )
        if self.state.get("pitch_feedback") == "monotone":
            suggestions.append(
                f"  - Monotone delivery detected (pitch variance: "
                f"{self.state['pitch_variance']:.1f} Hz). "
                f"Vary your tone to maintain audience engagement."
            )
        if self.state.get("volume_feedback") == "too_quiet":
            suggestions.append("  - Volume too low. Project your voice more.")
        if self.state.get("pause_count", 0) == 0:
            suggestions.append(
                "  - No natural pauses detected. Use pauses for emphasis."
            )

        if not suggestions:
            print("  Great delivery! No major issues detected.")
        else:
            for s in suggestions:
                print(s)
        print("-" * 75)


# ---------------------------------------------------------------------------
# Standalone entry point — for testing Audio module independently
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    os.sched_setaffinity(0, {1})          # pin to core 1 when run standalone
    os.environ["OMP_NUM_THREADS"]     = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"]     = "1"

    try:
        AudioAnalyser(session_seconds=600, rms_threshold=300.0).run()
    except KeyboardInterrupt:
        pass
