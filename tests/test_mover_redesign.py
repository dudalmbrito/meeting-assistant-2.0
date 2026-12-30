"""Model-free regression tests for multilingual review and polished exports."""

import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
from xml.etree import ElementTree

from mover_delivery_documents import document_blocks, docx_bytes, html_document
from mover_delivery_translation import cached, prepare_languages
from mover_product import MeetingFiles, write_json, turn_groups, turn_lines
from stage11_test_support import isolated_web
from test_mover_product import document, ROWS


def fixture(files):
    write_json(
        files.file("transcript.json"), {"segments": ROWS, "timestamp_complete": True}
    )
    files.file("transcricao.txt").write_text("Fixture", encoding="utf-8")
    data = document()
    data.update(
        generation_status="complete",
        resumo="The project is delayed.",
        fatos=["The deadline changed."],
    )
    data["structured_items"][:0] = [
        {
            "category": "summary",
            "text": data["resumo"],
            "owner": None,
            "deadline": None,
            "evidence": [{"segment_id": "word-1", "quote": "I will send it"}],
        },
        {
            "category": "fact",
            "text": data["fatos"][0],
            "owner": None,
            "deadline": None,
            "evidence": [{"segment_id": "word-2", "quote": "tomorrow"}],
        },
    ]
    data["extraction_ledger"] = data["structured_items"][1:]
    return files.publish(data)


class FakeServer:
    def __init__(self, fail_chinese=False):
        self.fail_chinese = fail_chinese
        self.targets = []

    def tokens(self, messages):
        return 80

    def generate(self, messages, schema):
        system = messages[0]["content"]
        self.targets.append(system)
        if self.fail_chinese and "Simplified Chinese" in system:
            raise ValueError("synthetic failure")
        rows = json.loads(messages[1]["content"])
        return json.dumps(
            {
                "items": [
                    {"id": row["id"], "text": "Translated " + row["text"]}
                    for row in rows
                ]
            }
        ), {}


class RedesignTests(unittest.TestCase):
    def test_one_server_lifecycle_and_independent_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            files = MeetingFiles(folder, "fixture")
            revision = fixture(files)
            source = files.original(revision)
            loads = []
            states = []

            @contextmanager
            def factory(*args, **kwargs):
                loads.append(1)
                yield FakeServer(fail_chinese=True)

            with patch(
                "mover_delivery_translation.deployment",
                return_value=("fixture", "fixture", {}),
            ):
                result = prepare_languages(
                    files,
                    revision,
                    Path(folder),
                    threading.Event(),
                    lambda: states.append(1),
                    server_factory=factory,
                )
                self.assertEqual(len(loads), 1)
                self.assertEqual(result["português"]["state"], "ready")
                self.assertEqual(result["中文"]["state"], "failed")
                self.assertEqual(
                    cached(files, revision, "português")["structured_items"][0][
                        "evidence"
                    ],
                    source["structured_items"][0]["evidence"],
                )
                self.assertGreaterEqual(len(states), 3)
                self.assertIsNone(cached(files, revision, "中文"))
                self.assertEqual(files.original(revision), source)

            @contextmanager
            def success(*args, **kwargs):
                loads.append(1)
                yield FakeServer()

            with patch(
                "mover_delivery_translation.deployment",
                return_value=("fixture", "fixture", {}),
            ):
                prepare_languages(
                    files,
                    revision,
                    Path(folder),
                    threading.Event(),
                    server_factory=success,
                )
                self.assertEqual(len(loads), 2)
                prepare_languages(
                    files,
                    revision,
                    Path(folder),
                    threading.Event(),
                    server_factory=success,
                )
                self.assertEqual(len(loads), 2)
            files.update_edits(
                revision, None, {}, {}, claims={"0": "Corrected summary."}
            )
            self.assertIsNone(cached(files, revision, "português"))
            self.assertIsNone(cached(files, revision, "中文"))

    def test_manual_claims_are_projection_only_and_revoke_review(self):
        with tempfile.TemporaryDirectory() as folder:
            files = MeetingFiles(folder, "fixture")
            revision = fixture(files)
            original = files.original(revision)
            files.finalize(revision, None)
            files.update_edits(
                revision,
                None,
                {"S01": "Lina"},
                {},
                claims={
                    "0": "The project is on schedule.",
                    "1": "The deadline is unchanged.",
                },
            )
            displayed = files.display(revision)
            self.assertEqual(displayed["resumo"], "The project is on schedule.")
            self.assertEqual(displayed["fatos"], ["The deadline is unchanged."])
            self.assertEqual(
                displayed["extraction_ledger"][0]["text"], "The deadline is unchanged."
            )
            self.assertEqual(
                displayed["structured_items"][1]["evidence"],
                original["structured_items"][1]["evidence"],
            )
            self.assertEqual(displayed["publication_status"], "draft")
            self.assertEqual(files.original(revision), original)
            self.assertEqual(displayed["speaker_labels"], {"S01": "Lina"})

    def test_grouped_transcript_retains_word_bindings(self):
        turns = turn_groups(ROWS)
        self.assertEqual(turns[0]["source_segment_ids"], ["word-1", "word-2"])
        self.assertEqual(
            len(turn_lines(turns, {"S01": "Lina"}, merge=False)), len(turns)
        )

    def test_narrative_exports_suppress_empty_sections_and_raw_ids(self):
        ata = {
            "meta": {"idioma": "português", "content_kind": "narrative"},
            "titulo": "História",
            "resumo": "Narrador descreve uma história.",
            "fatos": ["Narrador descreve uma história.", "Um novo acontecimento."],
            "acoes": [],
            "decisoes": [],
            "structured_items": [
                {
                    "category": "fact",
                    "text": "Um novo acontecimento.",
                    "evidence": [
                        {
                            "segment_id": "private-technical-id",
                            "quote": "Trecho literal",
                        }
                    ],
                }
            ],
            "evidence_timestamps": {"private-technical-id": [13, 15]},
        }
        blocks = document_blocks(ata)
        self.assertNotIn(
            "Plano de ação", [value for kind, value in blocks if kind == "heading"]
        )
        self.assertEqual(
            sum(value == "Narrador descreve uma história." for kind, value in blocks), 1
        )
        self.assertNotIn("private-technical-id", html_document(ata, True))
        self.assertNotIn("Trecho literal", html_document(ata))
        self.assertIn("Trecho literal", html_document(ata, True))
        with ZipFile(BytesIO(docx_bytes(ata, True))) as archive:
            self.assertIsNone(archive.testzip())
            for filename in archive.namelist():
                ElementTree.fromstring(archive.read(filename))
            self.assertIn("word/footer1.xml", archive.namelist())

    def test_prepare_endpoint_is_explicit_and_cache_switch_is_read_only(self):
        from fastapi.testclient import TestClient

        web = isolated_web(self)
        files = web.runner.files("fixture")
        revision = fixture(files)
        headers = {"host": f"127.0.0.1:{web.PORT}", "x-ma": "1"}
        client = TestClient(web.api)
        with patch.object(web.runner, "start_translations") as start:
            request = {"revision": revision, "edit_token": None, "language": "中文"}
            missing = client.post(
                "/api/meetings/fixture/translate", json=request, headers=headers
            )
            self.assertEqual(missing.status_code, 409)
            start.assert_not_called()
            ready = client.post(
                "/api/meetings/fixture/prepare-languages", json=request, headers=headers
            )
            self.assertEqual(ready.status_code, 200)
            start.assert_called_once_with("fixture", revision)

    def test_whole_recording_plays_and_seeks(self):
        import wave
        from fastapi.testclient import TestClient

        web = isolated_web(self)
        files = web.runner.files("fixture")
        fixture(files)
        headers = {"host": f"127.0.0.1:{web.PORT}"}
        client = TestClient(web.api)
        url = "/api/meetings/fixture"
        self.assertFalse(client.get(url, headers=headers).json()["playback_available"])
        self.assertEqual(client.get(url + "/audio", headers=headers).status_code, 404)
        with wave.open(str(files.file("gravacao.wav")), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(range(200)) * 8)
        # The transcript names a work copy that no longer exists.
        saved_path = files.file("transcript.json")
        saved = json.loads(saved_path.read_text("utf-8")) if saved_path.is_file() else {}
        saved["source_work"] = "fixture-gone"
        saved["audio"] = {"processing_path": "fixture-gone/normalized.wav"}
        saved_path.write_text(json.dumps(saved), "utf-8")
        self.assertTrue(client.get(url, headers=headers).json()["playback_available"])
        whole = client.get(url + "/audio", headers=headers).content
        # Browsers can only jump to a time when the server answers in ranges.
        part = client.get(url + "/audio", headers={**headers, "range": "bytes=100-149"})
        self.assertEqual(part.status_code, 206)
        self.assertEqual(part.content, whole[100:150])

    def test_audio_reprocess_dispatch_requires_existing_playback(self):
        import wave
        from fastapi.testclient import TestClient

        web = isolated_web(self)
        files = web.runner.files("fixture")
        revision = fixture(files)
        with wave.open(str(files.file("gravacao.wav")), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(1600))
        body = {
            "revision": revision,
            "edit_token": None,
            "declared": "pt",
            "lang": "English",
            "content_kind": "auto",
        }
        headers = {"host": f"127.0.0.1:{web.PORT}", "x-ma": "1"}
        client = TestClient(web.api)
        playback = client.get("/api/meetings/fixture/audio", headers=headers)
        self.assertEqual(playback.status_code, 200)
        self.assertEqual(playback.content[:4], b"RIFF")
        with patch.object(web.runner, "start") as start:
            response = client.post(
                "/api/meetings/fixture/reprocess", json=body, headers=headers
            )
            self.assertEqual(response.status_code, 200)
            self.assertNotEqual(response.json()["id"], "fixture")
            start.assert_called_once()
            self.assertTrue(files.file("gravacao.wav").is_file())

    def test_saving_claims_schedules_missing_languages(self):
        from fastapi.testclient import TestClient

        web = isolated_web(self)
        web.runner.auto_translate = True
        files = web.runner.files("fixture")
        revision = fixture(files)
        headers = {"host": f"127.0.0.1:{web.PORT}", "x-ma": "1"}
        body = {
            "revision": revision,
            "edit_token": None,
            "names": {},
            "actions": {},
            "claims": {"0": "Reviewer corrected summary."},
        }
        with patch.object(web.runner, "start_translations") as scheduled:
            response = TestClient(web.api).post(
                "/api/meetings/fixture/edits", json=body, headers=headers
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["ata"]["resumo"], "Reviewer corrected summary."
            )
            scheduled.assert_called_once_with("fixture", revision)
