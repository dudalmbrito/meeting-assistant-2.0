"""The product never writes minutes from a degenerate transcript."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stage11_test_support import isolated_web

from mover_product import meeting_id, read_json

LOOP_ROWS = [
    {
        "segment_id": f"call_0000:seg{i}:word{j}",
        "speaker_id": "speaker_001",
        "speaker_state": "assigned",
        "language_code": "zh",
        "text": "雷",
        "start_seconds": i + j / 10,
        "end_seconds": i + (j + 1) / 10,
    }
    for i in range(10)
    for j in range(5)
]


def asr_source(text, status, rows=LOOP_ROWS):
    words = [
        {
            "word_id": row["segment_id"],
            "text": row["text"],
            "start": row["start_seconds"],
            "end": row["end_seconds"],
        }
        for row in rows
    ]
    return {
        "decoder_calls": [
            {
                "call_id": "call_0000",
                "padded_start_sample": 0,
                "core_start_sample": 0,
                "core_end_sample_exclusive": 16000 * 60,
                "raw_segments": [
                    {
                        "segment_id": "call_0000:segment0",
                        "text": "".join(row["text"] for row in rows),
                        "local_start_seconds": 0,
                        "local_end_seconds": 10,
                        "words": words,
                    }
                ],
            }
        ],
        "segments": rows,
        "unassignable_content": [],
        "transcript_original": text,
        "transcript_normalized": text,
        "audio": {},
        "normalization": {},
        "language_spans": [],
        "text_assembly_complete": True,
        "timestamp_complete": True,
        "execution_status": "success",
        "asr_quality": {"status": status, "reasons": []},
    }


class DegenerateGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.web = isolated_web(self, self.temp.name)

    def test_finish_blocks_minutes_for_degenerate_rows(self):
        runner = self.web.runner
        mid = meeting_id("aishell")
        phases = []
        runner.bus.phase = lambda phase, **extra: phases.append((phase, extra))
        with patch.object(self.web, "product_runtime_status") as runtime, patch.object(
            self.web.mover, "runtime_status"
        ) as legacy:
            runner.finish(mid, LOOP_ROWS, "português", "a.wav", 60, Path(self.temp.name))
        runtime.assert_not_called()
        legacy.assert_not_called()
        self.assertEqual(phases[-1][0], "error")
        self.assertEqual(phases[-1][1]["reason"], "asr_degenerate")
        self.assertIsNone(runner.files(mid).version())

    def test_publish_marks_degenerate_transcript_partial(self):
        runner = self.web.runner
        mid = meeting_id("aishell")
        work = Path(tempfile.mkdtemp(prefix=f"{mid}-", dir=runner.out_dir))
        events = []
        runner.bus.publish = events.append
        runner._publish(mid, LOOP_ROWS, asr_source("雷" * 50, "degenerate"), work)
        saved = read_json(runner.files(mid).file("transcript.json"))
        self.assertFalse(saved["text_assembly_complete"])
        self.assertEqual(saved["asr_quality"]["status"], "degenerate")
        self.assertTrue(events[-1]["partial"])

    def test_publish_computes_quality_for_results_without_gate(self):
        runner = self.web.runner
        mid = meeting_id("clean")
        work = Path(tempfile.mkdtemp(prefix=f"{mid}-", dir=runner.out_dir))
        rows = [dict(LOOP_ROWS[0], text="大家好我们开始开会讨论预算")]
        source = asr_source("大家好我们开始开会讨论预算" * 3, "ok", rows)
        del source["asr_quality"]
        runner.bus.publish = lambda event: None
        runner._publish(mid, rows, source, work)
        saved = read_json(runner.files(mid).file("transcript.json"))
        self.assertEqual(saved["asr_quality"]["status"], "ok")
        self.assertTrue(saved["text_assembly_complete"])


if __name__ == "__main__":
    unittest.main()
