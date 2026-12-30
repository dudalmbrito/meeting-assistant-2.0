"""Quality gate for degenerate Whisper output. No GPU or inference."""

import unittest
from types import SimpleNamespace

import numpy as np

from mover_asr_quality import (
    ROBUST_DECODING,
    RobustDecoding,
    assess,
    better,
    quiet_gain,
    units,
)
from mover_product_worker import transcribe_with_quality_gate

LOOP = "雷" * 110 + "\ufffd"
CHINESE = (
    "好那我们开始吧大家好我叫林来自测试部门今天很高兴由我来和大家一起讨论一下"
    "这个问题它的主要现象是在新的系统上服务没有响应然后内存占用的数值一直保持在很高的位置"
)
PORTUGUESE = (
    "bom dia a todos vamos começar a reunião de hoje com a pauta do orçamento "
    "e depois falamos sobre o cronograma das entregas do próximo trimestre"
)


def result(texts, joined=None):
    return {
        "transcript_original": "".join(texts) if joined is None else joined,
        "execution_status": "success",
        "warnings": [],
        "timings": {"transcription_seconds": 1.0},
        "decoder_calls": [
            {"effective_arguments": {}, "raw_segments": [{"text": t} for t in texts]}
        ],
    }


class AssessTests(unittest.TestCase):
    def test_single_character_loop_is_degenerate(self):
        verdict = assess(result([LOOP] * 69))
        self.assertEqual(verdict["status"], "degenerate")
        self.assertIn("single_unit_dominates", verdict["reasons"])
        self.assertIn("most_windows_looped", verdict["reasons"])
        self.assertEqual(verdict["top_unit"], "雷")
        self.assertEqual(verdict["replacement_characters"], 69)

    def test_natural_chinese_and_portuguese_pass(self):
        self.assertEqual(assess(result([CHINESE] * 3, CHINESE))["status"], "ok")
        joined = " ".join([PORTUGUESE] * 3)
        self.assertEqual(assess(result([PORTUGUESE] * 3, joined))["status"], "ok")

    def test_minority_of_looped_windows_is_suspect(self):
        windows = [CHINESE[i : i + 30] for i in range(0, 90, 15)] * 3 + [LOOP]
        verdict = assess(result(windows, "".join(windows[:-1]) + "雷" * 20))
        self.assertEqual(verdict["status"], "suspect")
        self.assertIn("some_windows_looped", verdict["reasons"])

    def test_one_looped_window_in_a_long_meeting_is_suspect(self):
        windows = [CHINESE[i : i + 30] for i in range(0, 90, 15)] * 40 + [LOOP]
        verdict = assess(result(windows))
        self.assertLess(verdict["looped_character_share"], 0.15)
        self.assertEqual(verdict["status"], "suspect")

    def test_cjk_and_latin_tokens_do_not_merge(self):
        self.assertEqual(units("GPU64上面 hello_world"), ["gpu64", "上", "面", "hello", "world"])

    def test_short_or_empty_text_is_not_judged(self):
        self.assertEqual(assess(result(["好的好的"]))["status"], "ok")
        self.assertEqual(assess({"transcript_original": ""})["status"], "ok")

    def test_text_without_windows_uses_diversity_only(self):
        long_paragraph = " ".join([PORTUGUESE] * 20)
        self.assertEqual(assess({"transcript_original": long_paragraph})["status"], "ok")
        self.assertEqual(
            assess({"transcript_original": "雷" * 500})["status"], "degenerate"
        )

    def test_better_prefers_status_then_fewer_loops(self):
        ok = {"status": "ok", "looped_character_share": 0.1}
        bad = {"status": "degenerate", "looped_character_share": 0.0}
        self.assertTrue(better(ok, bad))
        self.assertFalse(better(bad, ok))
        self.assertTrue(
            better({**ok, "looped_character_share": 0.0}, ok)
        )


class GainTests(unittest.TestCase):
    def test_quiet_audio_is_raised_and_peak_limited(self):
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(16000 * 5) * 0.007).astype(np.float32)
        audio[100] = 0.18
        gain = quiet_gain(audio)
        self.assertGreater(gain, 1.0)
        self.assertLessEqual(gain * 0.18, 0.9 + 1e-6)

    def test_normal_level_is_untouched(self):
        rng = np.random.default_rng(1)
        audio = (rng.standard_normal(16000 * 5) * 0.1).astype(np.float32)
        self.assertEqual(quiet_gain(audio), 1.0)
        self.assertEqual(quiet_gain(np.zeros(16000, np.float32)), 1.0)


class FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(
        self,
        audio,
        language=None,
        temperature=0.0,
        condition_on_previous_text=True,
        compression_ratio_threshold=2.4,
        beam_size=5,
    ):
        self.calls.append(
            dict(
                peak=float(np.abs(audio).max()),
                language=language,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                beam_size=beam_size,
            )
        )
        return iter(()), SimpleNamespace(language=language)


class RobustDecodingTests(unittest.TestCase):
    def test_overrides_only_anti_loop_options_supported_by_runtime(self):
        model = FakeModel()
        inner = SimpleNamespace(
            device="cuda", compute_type="int8_float16", runtime_model=model
        )
        robust = RobustDecoding(inner)
        audio = np.full(16000, 0.005, np.float32)
        robust.transcribe_samples(
            audio,
            language="zh",
            temperature=0.0,
            condition_on_previous_text=True,
            beam_size=5,
        )
        call = model.calls[0]
        self.assertEqual(call["language"], "zh")
        self.assertEqual(call["beam_size"], 5)
        self.assertEqual(call["temperature"], ROBUST_DECODING["temperature"])
        self.assertFalse(call["condition_on_previous_text"])
        self.assertGreater(call["peak"], 0.005)
        # Options the installed faster-whisper lacks are dropped, not passed.
        self.assertNotIn("hallucination_silence_threshold", robust.applied)
        self.assertEqual(robust.applied["temperature"], list(ROBUST_DECODING["temperature"]))


class FakePipeline:
    outputs = []
    backends = []

    def __init__(self, settings=None, backend=None):
        FakePipeline.backends.append(backend)
        self._backend = backend or SimpleNamespace(
            device="cuda", compute_type="int8_float16", runtime_model=FakeModel()
        )

    def _get_backend(self):
        return self._backend

    def transcribe(self, *args, **kwargs):
        # The real pipeline sends the pinned profile options to the backend.
        if isinstance(self._backend, RobustDecoding):
            self._backend.transcribe_samples(
                np.full(16000, 0.005, np.float32),
                language="zh",
                temperature=0.0,
                condition_on_previous_text=True,
                beam_size=5,
            )
        value = FakePipeline.outputs.pop(0)
        return SimpleNamespace(model_dump=lambda mode: value)


class WorkerGateTests(unittest.TestCase):
    def run_gate(self, *outputs):
        FakePipeline.outputs = list(outputs)
        FakePipeline.backends = []
        return transcribe_with_quality_gate(
            FakePipeline, None, "in.wav", "out.wav", "m1", "zh-CN"
        )

    def test_clean_first_pass_runs_once(self):
        chosen = self.run_gate(result([CHINESE], CHINESE))
        self.assertEqual(len(FakePipeline.backends), 1)
        self.assertEqual(chosen["asr_quality"]["status"], "ok")
        self.assertIsNone(chosen["asr_quality"]["passes"]["second_pass"])
        self.assertEqual(chosen["execution_status"], "success")

    def test_degenerate_first_pass_is_replaced_by_robust_pass(self):
        chosen = self.run_gate(result([LOOP] * 5), result([CHINESE], CHINESE))
        self.assertIsInstance(FakePipeline.backends[1], RobustDecoding)
        self.assertEqual(chosen["asr_quality"]["status"], "ok")
        self.assertEqual(chosen["asr_quality"]["passes"]["selected"], "second")
        self.assertEqual(
            chosen["asr_quality"]["passes"]["first_pass"]["status"], "degenerate"
        )
        self.assertFalse(
            chosen["decoder_calls"][0]["effective_arguments"][
                "condition_on_previous_text"
            ]
        )

    def test_degenerate_after_both_passes_is_partial(self):
        chosen = self.run_gate(result([LOOP] * 5), result([LOOP] * 5))
        self.assertEqual(chosen["asr_quality"]["status"], "degenerate")
        self.assertEqual(chosen["asr_quality"]["passes"]["selected"], "first")
        self.assertEqual(chosen["execution_status"], "partial")
        self.assertIn(
            "degenerate_transcript", [w["code"] for w in chosen["warnings"]]
        )


if __name__ == "__main__":
    unittest.main()
