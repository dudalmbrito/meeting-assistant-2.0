import tempfile
import unittest
from pathlib import Path

from mover_audio_v2 import (
    preserve_failed_upload,
    transcription_timeout,
    validate_duration,
)


class IngestionTests(unittest.TestCase):
    def test_compressed_padding_and_container_duration(self):
        info = validate_duration(
            {"codec_name": "aac", "sample_rate": "44100", "duration": "9.99"},
            {"duration": "12.0"},
            10.02,
        )
        self.assertEqual(info["container_duration_seconds"], 12)
        self.assertEqual(info["decoded_audio_duration_seconds"], 10.02)
        self.assertEqual(info["audio_stream_duration_seconds"], 9.99)

    def test_truncation_still_fails(self):
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_duration({"codec_name": "mp3", "duration": "20"}, {}, 18)
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_duration({"codec_name": "mp3"}, {}, 0)

    def test_preserve_upload_and_duration_timeout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "audio.m4a"
            source.write_bytes(b"synthetic complete request")
            key = preserve_failed_upload(source, root, "Cancelled")
            self.assertFalse(source.exists())
            self.assertEqual(
                (root / "_recovery" / (key + ".m4a")).read_bytes(),
                b"synthetic complete request",
            )
        self.assertEqual(transcription_timeout(120), 1800)
        self.assertGreater(transcription_timeout(1800), 1800)

    def test_explicit_modes_leave_legacy_defaults(self):
        from stage11_test_support import isolated_web

        web = isolated_web(self)
        from fastapi import HTTPException

        self.assertIs(web.minutes_policy().verify_claims, False)
        selected = web.minutes_policy(representation="sequence-v1", ledger_only=True)
        self.assertIsInstance(selected, web.CorrectedMode)
        self.assertTrue(selected.ledger_only)
        with self.assertRaises(HTTPException):
            web.minutes_policy(representation="sequence-v1", verify_claims=True)
