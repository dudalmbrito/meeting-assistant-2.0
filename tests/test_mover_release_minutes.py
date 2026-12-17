"""Model-free release regressions."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mover_product import MeetingFiles
from mover_minutes import LocalServer
from mover_release_minutes import ARCHITECTURE, LONG, SEED, generate, selected_profile
from stage11_test_support import isolated_web


def evidence(count):
    return [
        {
            "segment_id": f"s{index}",
            "text": f"Evidence {index}",
            "speaker_id": None,
            "speaker_state": "unassigned",
            "source_segment_ids": [f"s{index}"],
            "start_seconds": index,
            "end_seconds": index + 1,
        }
        for index in range(count)
    ]


class ScriptedServer:
    generate = LocalServer.generate
    temperature = 0.1

    def __init__(self, long=False):
        self.long = long
        self.requests = []

    def tokens(self, messages):
        if not self.long:
            return 100
        data = json.loads(messages[-1]["content"])
        if len(data) == 1:
            return 1400
        return 1400 * len(data)

    def call(self, path, body, timeout):
        self.requests.append(body)
        schema = body["response_format"]["json_schema"]["schema"]["properties"]
        data = json.loads(body["messages"][-1]["content"])
        refs = [x["ref"] for x in data]
        if "items" in schema:
            assert schema["items"]["maxItems"] == 6
            result = {
                "items": [
                    {
                        "category": "fact",
                        "text": f"Finding {ref}",
                        "owner": None,
                        "deadline": None,
                        "refs": [ref],
                    }
                    for ref in refs
                ]
            }
        else:
            result = {"title": "Fixture", "summary": "Overview", "refs": [1]}
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        }


class ReleaseTests(unittest.TestCase):
    def test_single_context_keeps_exact_extraction_and_separate_overview(self):
        with tempfile.TemporaryDirectory() as temp:
            server = ScriptedServer()
            items, title, report = generate(
                server, evidence(2), "English", Path(temp), lambda _: None, "auto"
            )
            self.assertEqual(report["minutes_architecture"], ARCHITECTURE)
            self.assertEqual(
                [item["category"] for item in items], ["summary", "fact", "fact"]
            )
            self.assertEqual(title, "Fixture")
            self.assertEqual(len(server.requests), 2)
            self.assertTrue(
                all(
                    r["seed"] == SEED
                    and r["max_tokens"] == 1024
                    and r["temperature"] == 0.1
                    for r in server.requests
                )
            )
            self.assertEqual(report["processed_source_spans"], 2)

    def test_long_context_reports_partial_when_sequential_bound_is_reached(self):
        with tempfile.TemporaryDirectory() as temp:
            server = ScriptedServer(long=True)
            items, title, report = generate(
                server, evidence(25), "English", Path(temp), lambda _: None, "auto"
            )
            self.assertEqual(report["minutes_architecture"], LONG)
            self.assertEqual(len(server.requests), 16)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["processed_source_spans"], 16)
            self.assertEqual(report["overview_status"], "unavailable")
            self.assertEqual(len(items), 16)

    def test_release_defaults_and_explicit_rollback(self):
        web = isolated_web(self)
        with patch.dict(os.environ, {"MOVER_MINUTES_PROFILE": "qwen35-9b"}):
            self.assertTrue(web.minutes_policy(representation=None).release)
        with patch.dict(os.environ, {"MOVER_MINUTES_PROFILE": "qwen35-4b"}):
            self.assertEqual(selected_profile(), "qwen35-4b")
            self.assertTrue(web.minutes_policy(representation=None).release)
        with patch.dict(os.environ, {"MOVER_MINUTES_PROFILE": "legacy-qwen3-4b"}):
            self.assertNotIsInstance(
                web.minutes_policy(representation=None), web.CorrectedMode
            )
        with patch.dict(os.environ, {"MOVER_MINUTES_PROFILE": "missing"}):
            with self.assertRaises(ValueError):
                selected_profile()

    def test_human_review_binds_revision_and_edit_token(self):
        with tempfile.TemporaryDirectory() as temp:
            files = MeetingFiles(temp, "fixture")
            revision = files.publish({"generation_status": "complete"})
            self.assertEqual(files.display(revision)["publication_status"], "draft")
            files.finalize(revision, None)
            self.assertEqual(files.display(revision)["publication_status"], "final")
            files.update_edits(revision, None, {}, {})
            self.assertEqual(files.display(revision)["publication_status"], "draft")
            with self.assertRaises(RuntimeError):
                files.finalize(revision, None)
            partial = files.publish({"generation_status": "partial"})
            with self.assertRaises(ValueError):
                files.finalize(partial, files.edits()["token"])
