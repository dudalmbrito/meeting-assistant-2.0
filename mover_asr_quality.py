"""Quality gate for Whisper output and the robust second ASR pass.

Whisper can fall into a repetition loop: one window decodes into a single
token repeated until the token limit, and with condition_on_previous_text the
looped text becomes the prompt of the next window, so the whole meeting
repeats it. The pipeline still reports "success" because text exists. This
module measures the text itself so such a transcript is retried and, if it is
still degenerate, never reaches the minutes.
"""

import collections
import inspect
import re
import zlib

import numpy as np

SCHEMA = "asr-quality-v1"
# Han, kana and hangul are counted per character; other scripts per word.
CJK_RANGES = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
CJK = re.compile(f"[{CJK_RANGES}]")
TOKEN = re.compile(f"[{CJK_RANGES}]|[^\\W_{CJK_RANGES}]+")
REPLACEMENT = "\ufffd"

# Whisper's own fallback threshold. A window above it is a repetition loop.
LOOP_COMPRESSION_RATIO = 2.4
LOOP_MIN_CHARACTERS = 20
MIN_UNITS = 20
DEGENERATE_TOP_SHARE = 0.5
DEGENERATE_LOOPED_SHARE = 0.5
SUSPECT_TOP_SHARE = 0.2

# Second pass: the decoding that Whisper's reference implementation uses
# against loops. The temperature ladder re-decodes a window whose compression
# ratio or log probability is bad, and dropping the previous-text prompt stops
# one bad window from contaminating the rest.
ROBUST_DECODING = {
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "condition_on_previous_text": False,
    "compression_ratio_threshold": LOOP_COMPRESSION_RATIO,
    "log_prob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "hallucination_silence_threshold": 2.0,
}
# Quiet far-field audio (AISHELL-4 is about -43 dBFS) is raised in memory only.
QUIET_RMS_DBFS = -30.0
TARGET_RMS_DBFS = -23.0
PEAK_LIMIT = 0.9
MAX_GAIN = 10.0


def units(text):
    return TOKEN.findall(str(text).lower())


def compression_ratio(text):
    data = str(text).encode("utf-8")
    return len(data) / len(zlib.compress(data)) if data else 0.0


def raw_segments(result):
    return [
        segment
        for call in result.get("decoder_calls") or []
        for segment in call.get("raw_segments") or []
    ]


def assess(result):
    """Return the quality verdict of one ASR result (asr.json shape)."""
    text = str(result.get("transcript_original") or "")
    tokens = units(text)
    counts = collections.Counter(tokens)
    top, top_count = counts.most_common(1)[0] if counts else ("", 0)
    total = len(tokens)
    # Loops are measured per decoder window. Text without windows (a pasted
    # transcript, display rows) is judged by diversity alone, because long
    # natural paragraphs also compress well.
    segments = raw_segments(result)
    looped = characters = 0
    looped_windows = 0
    for segment in segments:
        body = str(segment.get("text") or "").strip()
        characters += len(body)
        if (
            len(body) >= LOOP_MIN_CHARACTERS
            and compression_ratio(body) > LOOP_COMPRESSION_RATIO
        ):
            looped += len(body)
            looped_windows += 1
    metrics = {
        "units": total,
        "distinct_units": len(counts),
        "top_unit": top,
        "top_unit_share": round(top_count / total, 4) if total else 0.0,
        "replacement_characters": text.count(REPLACEMENT),
        "windows": len(segments),
        "looped_windows": looped_windows,
        "looped_character_share": round(looped / characters, 4) if characters else 0.0,
        "cjk_share": round(len(CJK.findall(text)) / total, 4) if total else 0.0,
    }
    reasons = []
    if total >= MIN_UNITS:
        if metrics["top_unit_share"] >= DEGENERATE_TOP_SHARE:
            reasons.append("single_unit_dominates")
        if metrics["looped_character_share"] >= DEGENERATE_LOOPED_SHARE:
            reasons.append("most_windows_looped")
    status = "degenerate" if reasons else "ok"
    if status == "ok" and total >= MIN_UNITS:
        # Even one looped window loses real speech (AISHELL-4 without the
        # temperature ladder: one 30 s window of "雷"; another real meeting: a
        # Q&A stretch of one repeated filler), so it is worth the second pass.
        if looped_windows:
            reasons.append("some_windows_looped")
        if metrics["top_unit_share"] >= SUSPECT_TOP_SHARE:
            reasons.append("low_diversity")
        if reasons:
            status = "suspect"
    return {"schema": SCHEMA, "status": status, "reasons": reasons, **metrics}


def quiet_gain(audio):
    """Gain for quiet audio, limited by the peak; 1.0 for normal levels."""
    samples = np.asarray(audio, dtype=np.float32)
    if not samples.size:
        return 1.0
    frames = samples[: samples.size // 400 * 400].reshape(-1, 400)
    if not frames.size:
        return 1.0
    energy = np.sqrt((frames**2).mean(axis=1))
    # Level of the active part: the loudest half of the 25 ms frames.
    active = np.sort(energy)[energy.size // 2 :]
    rms = float(np.sqrt((active**2).mean())) if active.size else 0.0
    peak = float(np.abs(samples).max())
    if rms <= 0 or peak <= 0:
        return 1.0
    level = 20 * np.log10(rms)
    if level >= QUIET_RMS_DBFS:
        return 1.0
    gain = min(10 ** ((TARGET_RMS_DBFS - level) / 20), PEAK_LIMIT / peak, MAX_GAIN)
    return max(1.0, float(gain))


class RobustDecoding:
    """Backend wrapper for the second pass. It reuses the loaded model and
    replaces only the anti-loop decoder options; language, beam size, VAD and
    word timestamps stay as the pinned profile sends them."""

    def __init__(self, inner):
        self._inner = inner
        self.device = inner.device
        self.compute_type = inner.compute_type
        self.model_initialization_seconds = 0.0
        self._beta_model_load_reported = True
        self.applied = {}
        self.gains = []

    @property
    def runtime_model(self):
        return self._inner.runtime_model

    def transcribe_samples(self, audio, **arguments):
        model = self._inner.runtime_model
        gain = quiet_gain(audio)
        self.gains.append(round(gain, 3))
        if gain != 1.0:
            audio = np.clip(np.asarray(audio, dtype=np.float32) * gain, -1.0, 1.0)
        accepted = inspect.signature(model.transcribe).parameters
        options = {**arguments, **ROBUST_DECODING}
        options = {k: v for k, v in options.items() if k in accepted}
        self.applied = {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in options.items()
            if k in ROBUST_DECODING
        }
        try:
            return model.transcribe(audio, **options)
        except Exception as exc:
            raise RuntimeError(f"faster-whisper robust pass failed: {exc}") from exc


RANK = {"ok": 0, "suspect": 1, "degenerate": 2}


def better(candidate, current):
    """True when the candidate verdict beats the current one."""
    if RANK[candidate["status"]] != RANK[current["status"]]:
        return RANK[candidate["status"]] < RANK[current["status"]]
    return candidate["looped_character_share"] < current["looped_character_share"]
