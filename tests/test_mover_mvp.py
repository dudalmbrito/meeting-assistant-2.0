import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from mover_minutes import batches, legacy_minutes, literal_fragments, minutes, validated
import mover_mvp
from mover_mvp import Cancelled, Supervisor, annotate, import_rows


class IntegrationTests(unittest.TestCase):
    def test_mover_root_comes_from_env_then_config_then_sibling(self):
        original_target = mover_mvp.TARGET
        original_env = os.environ.pop("MOVER_ROOT", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                app = Path(tmp) / "app"
                app.mkdir()
                mover_mvp.TARGET = app
                self.assertEqual(
                    mover_mvp.source_root(), (Path(tmp) / "MeetingAssistant").resolve()
                )
                (app / "config.json").write_text(
                    json.dumps({"mover_root": "../mover"}), encoding="utf-8"
                )
                self.assertEqual(mover_mvp.source_root(), (Path(tmp) / "mover").resolve())
                os.environ["MOVER_ROOT"] = str(Path(tmp) / "elsewhere")
                self.assertEqual(
                    mover_mvp.source_root(), (Path(tmp) / "elsewhere").resolve()
                )
        finally:
            mover_mvp.TARGET = original_target
            os.environ.pop("MOVER_ROOT", None)
            if original_env is not None:
                os.environ["MOVER_ROOT"] = original_env

    def test_alignment_abstains_on_overlap_transition_and_gap(self):
        unit = {"start_seconds": 1.0, "end_seconds": 2.0}
        a = {"speaker_id": "speaker-01", "start_s": 0.0, "end_s": 2.0}
        b = {"speaker_id": "speaker-02", "start_s": 1.8, "end_s": 3.0}
        self.assertEqual(annotate(unit, [a])["speaker_id"], "speaker-01")
        self.assertEqual(
            annotate(unit, [a, b])["speaker_state"], "overlap_or_transition"
        )
        self.assertIsNone(annotate(unit, [{**a, "end_s": 1.9}])["speaker_id"])
        self.assertIsNone(annotate({}, [a])["speaker_id"])

    def test_grounding_relative_date_null_and_strict_json(self):
        text = "I will send it tomorrow."
        sources = {
            "s1": {
                "text": text,
                "speaker_state": "assigned",
                "speaker_id": "speaker-01",
            }
        }
        action = {
            "category": "action",
            "text": "Send it",
            "owner": "speaker-01",
            "deadline": "tomorrow",
            "evidence": [{"segment_id": "s1", "quote": text}],
        }
        result = validated(json.dumps({"items": [action]}), sources)
        self.assertEqual(legacy_minutes(result)["acoes"][0]["prazo"], "tomorrow")
        self.assertIsNone(
            validated(
                json.dumps({"items": [{**action, "owner": None, "deadline": None}]}),
                sources,
            )[0]["owner"]
        )
        for invalid in (
            {"deadline": "2026-12-16"},
            {"owner": "Someone"},
            {"evidence": [{"segment_id": "fake", "quote": text}]},
        ):
            with self.assertRaises(ValueError):
                validated(json.dumps({"items": [{**action, **invalid}]}), sources)
        for invalid in (
            'garbage {"items":[]}',
            '{"items":[],"items":[]}',
            '{"items": [',
        ):
            with self.assertRaises(ValueError):
                validated(invalid, sources)
        with self.assertRaises(ValueError):
            validated(
                json.dumps({"items": [action]}),
                {
                    key: {**value, "speaker_state": "overlap_or_transition"}
                    for key, value in sources.items()
                },
            )

    def test_cross_boundary_evidence_is_exact_and_anchored(self):
        rows = {
            "a": {"text": "We can continue"},
            "b": {"text": "on Thursday."},
            "c": {"text": "The agenda follows."},
        }
        parts = [
            {"segment_id": "a", "quote": "continue"},
            {"segment_id": "b", "quote": "on Thursday."},
        ]
        self.assertEqual(
            literal_fragments("a", "continue on Thursday.", rows, None), parts
        )
        self.assertEqual(
            literal_fragments("c", "continue on Thursday.", rows, None), []
        )
        self.assertEqual(literal_fragments("a", "continue on Friday.", rows, None), [])
        self.assertEqual(
            literal_fragments("a", "continue on Thursday.", rows, set()), []
        )

    def test_live_coverage_audit_excludes_invalid_evidence(self):
        source = {
            "s": {
                "text": "I will send it tomorrow.",
                "speaker_state": "overlap_or_transition",
            }
        }
        entry = {
            "category": "action",
            "text": "Send it",
            "owner": "someone",
            "deadline": "tomorrow",
            "evidence": [{"segment_id": "s", "quote": "I will send it tomorrow."}],
        }
        audit = []
        result = validated(
            json.dumps(
                {
                    "items": [
                        entry,
                        {
                            **entry,
                            "evidence": [{"segment_id": "s", "quote": "made up"}],
                        },
                    ]
                }
            ),
            source,
            audit=audit,
        )
        self.assertEqual(len(result), 1)
        self.assertIsNone(result[0]["owner"])
        self.assertEqual(result[0]["deadline"], "tomorrow")
        self.assertIn("withheld_nonliteral_evidence", {row["outcome"] for row in audit})

    def test_bounded_slices_keep_inputs_in_order(self):
        self.assertEqual(
            list(batches(list(range(5)), lambda rows, _: len(rows) <= 2)),
            [[0, 1], [2, 3], [4]],
        )
        with self.assertRaises(ValueError):
            list(batches([1], lambda *_: False))

    def test_context_reservation_and_reduce_keep_evidence_ids(self):
        class Fake:
            def tokens(self, messages):
                return (
                    8000
                    if len(json.loads(messages[1]["content"])) > 2
                    and "Consolidate" not in messages[0]["content"]
                    else 150
                )

            def generate(self, messages):
                data = json.loads(messages[1]["content"])
                if "Consolidate" in messages[0]["content"]:
                    notes = [
                        {"text": row["text"], "evidence": row["evidence"]}
                        for row in data
                    ]
                else:
                    notes = [
                        {
                            "text": "A topic",
                            "evidence": [
                                {
                                    "segment_id": data[0]["segment_id"],
                                    "quote": data[0]["text"],
                                }
                            ],
                        }
                    ]
                return json.dumps(
                    {
                        "summary": notes[:1],
                        "topics": notes[1:],
                        "decisions": [],
                        "proposals": [],
                        "actions": [],
                        "questions": [],
                    }
                ), {}

        with tempfile.TemporaryDirectory() as work:
            result = minutes(
                Fake(),
                import_rows(["Olá", "Hello", "你好"]),
                "English",
                Path(work),
                lambda *_: None,
            )
            costs = json.loads((Path(work) / "minutes-cost.json").read_bytes())
        self.assertEqual(
            [i["evidence"][0]["segment_id"] for i in result],
            ["import-000001", "import-000003"],
        )
        self.assertEqual([c["reduction"] for c in costs], [False, False, True])

    def test_grouped_runtime_contract_requires_a_summary(self):
        from mover_minutes import classified_items

        sample = {
            "summary": [{"text": "Reviewed a test", "evidence": []}],
            "topics": [],
            "decisions": [],
            "proposals": [],
            "actions": [],
            "questions": [],
        }
        self.assertEqual(classified_items(json.dumps(sample))[0]["category"], "summary")
        with self.assertRaises(ValueError):
            classified_items(json.dumps({**sample, "summary": []}))

    def test_proposals_stay_out_of_legacy_followup_field(self):
        result = legacy_minutes([{"category": "proposal", "text": "Consider a pilot"}])
        self.assertEqual(result["propostas"], ["Consider a pilot"])
        self.assertEqual(result["proximos_passos"], [])
        self.assertEqual(result["decisoes"], [])

    def test_old_text_import_keeps_literal_lines(self):
        (row,) = import_rows(["[00:00:01] [zh] 原文"])
        self.assertEqual(row["text"], "[00:00:01] [zh] 原文")
        self.assertIsNone(row["speaker_id"])

    def test_legacy_import_history_and_download_routes(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from stage11_test_support import isolated_web

        web = isolated_web(self)

        with tempfile.TemporaryDirectory() as output:
            synthetic = legacy_minutes(
                [{"category": "summary", "text": "Synthetic summary"}]
            )
            with (
                patch.object(web.runner, "out_dir", output),
                patch.object(web.mover, "gpu_slot", return_value=nullcontext()),
                patch.object(web.mover, "runtime_status", return_value=(True, "test")),
                patch.object(web, "generate_minutes", return_value=synthetic),
                TestClient(web.api, base_url=f"http://127.0.0.1:{web.PORT}") as client,
            ):
                response = client.post(
                    "/api/jobs/txt",
                    params={
                        "name": "legacy.txt",
                        "lang": "English",
                        "representation": "legacy",
                    },
                    content="[00:00:05] [en] Synthetic transcript".encode(),
                    headers={"x-ma": "1"},
                )
                self.assertEqual(response.status_code, 200)
                web.runner.worker_thread.join(timeout=5)
                self.assertFalse(web.runner.busy)
                history = client.get("/api/history").json()
                mid = history[0]["id"]
                meeting = client.get(f"/api/meetings/{mid}").json()
                self.assertEqual(meeting["ata"]["resumo"], "Synthetic summary")
                self.assertIn("Synthetic transcript", meeting["lines"][0])
                for extension in ("ata.json", "ata.md", "transcricao.txt"):
                    self.assertEqual(
                        client.get(f"/api/files/{mid}/{extension}").status_code, 200
                    )

    def test_cancel_terminates_child_and_records_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            cancel = threading.Event()
            threading.Timer(0.3, cancel.set).start()
            supervisor = Supervisor(Path(temp), cancel, "")
            with self.assertRaises(Cancelled):
                supervisor.run(
                    "test",
                    [sys.executable, "-c", "import time;time.sleep(20)"],
                    cwd=temp,
                )
            receipt = json.loads((Path(temp) / "telemetry.jsonl").read_bytes())
            self.assertTrue(receipt["root_process_exited"])


if __name__ == "__main__":
    unittest.main()
