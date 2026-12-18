"""Model-free delivery checks using synthetic minutes."""

import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile
from mover_delivery_documents import docx_bytes, html_document, pdf_bytes
from mover_delivery_translation import translate, cached, cache_path
from mover_product import MeetingFiles, write_json
from test_mover_product import document, ROWS


class FakeTranslation:
    def tokens(self, messages):
        return 100

    def generate(self, messages, schema):
        items = json.loads(messages[-1]["content"])
        return json.dumps(
            {"items": [{"id": r["id"], "text": "中文 " + r["text"]} for r in items]}
        ), {}


class DeliveryTests(unittest.TestCase):
    def test_translation_preserves_literal_and_numeric_evidence(self):
        source = document()
        source["titulo"] = "Reunião 42"
        source["publication_status"] = "final"
        result = translate(FakeTranslation(), source, "中文")
        self.assertEqual(result["publication_status"], "draft")
        self.assertEqual(
            result["structured_items"][0]["evidence"],
            source["structured_items"][0]["evidence"],
        )
        self.assertEqual(
            result["acoes"][0]["responsavel"], source["acoes"][0]["responsavel"]
        )
        self.assertIn("42", result["titulo"])
        self.assertEqual(source["publication_status"], "final")

    def test_exports_unicode_and_schema(self):
        source = document()
        source["titulo"] = "Reunião — 中文 — English"
        with ZipFile(BytesIO(docx_bytes(source))) as archive:
            self.assertIsNone(archive.testzip())
            xml = archive.read("word/document.xml")
            ElementTree.fromstring(xml)
            self.assertIn("中文".encode(), xml)
            self.assertIn("Reunião".encode(), xml)
        self.assertIn("中文", html_document(source))

    def test_local_pdf_synthetic(self):
        source = document()
        source["titulo"] = "Reunião — 中文 — English"
        with tempfile.TemporaryDirectory() as folder:
            result = pdf_bytes(source, Path(folder))
        self.assertTrue(result.startswith(b"%PDF-"))
        self.assertGreater(len(result), 1000)

    def test_manual_action_and_partial_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            files = MeetingFiles(Path(folder), "fixture")
            write_json(
                files.file("transcript.json"),
                {"segments": ROWS, "timestamp_complete": False},
            )
            source = document()
            source["generation_status"] = "complete"
            revision = files.publish(source)
            updated = files.update_edits(
                revision,
                files.edits()["token"],
                {},
                {},
                [{"tarefa": "Manual", "source_ids": ["word-1"]}],
                [1],
                [0],
            )
            output = files.display(revision)
            self.assertEqual(len(output["acoes"]), 2)
            self.assertTrue(output["acoes"][0]["manual_review_confirmed"])
            self.assertTrue(output["acoes"][1]["manual_added"])
            with self.assertRaises(ValueError):
                files.finalize(revision, updated["token"])
            target = cache_path(files, revision, "中文")
            write_json(target, {"edit_token": updated["token"], "minutes": output})
            self.assertEqual(cached(files, revision, "中文"), output)
            files.update_edits(revision, updated["token"], {}, {})
            self.assertIsNone(cached(files, revision, "中文"))

    def test_asr_worker_receives_each_explicit_language(self):
        import mover_product_audio as audio

        class StopBeforeInference(Exception):
            pass

        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            binding = {
                "transcription": {
                    "runtime": {},
                    "model": {},
                    "model_support": [],
                    "runtime_artifacts": [],
                }
            }
            for language in ("auto", "pt", "en", "zh"):
                with (
                    patch.object(audio, "source_root", return_value=work),
                    patch.object(audio, "selection", return_value=binding),
                    patch.object(
                        audio,
                        "vulkan",
                        return_value={"gpu_identity": {"uuid": "fixture"}},
                    ),
                    patch.object(audio, "verify", return_value=work / "python.exe"),
                    patch.object(audio, "Supervisor") as supervisor,
                ):
                    supervisor.return_value.run.side_effect = StopBeforeInference
                    with self.assertRaises(StopBeforeInference):
                        audio.transcribe_prepared(
                            work / "fixture.wav",
                            work,
                            "fixture",
                            None,
                            lambda *_: None,
                            lambda *_: None,
                            work,
                            90,
                            language=language,
                        )
                    args = supervisor.return_value.run.call_args.args[1]
                    self.assertEqual(args[-2:], ["--language", language])

    def test_browser_review_and_evidence_navigation(self):
        browser = (
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Google/Chrome/Application/chrome.exe"
        )
        if not browser.is_file():
            self.skipTest("Local Chrome not available")
        ata = document()
        ata.update(
            generation_status="complete",
            publication_status="draft",
            semantic_review_status="unreviewed",
        )
        view = {
            "id": "fixture",
            "ata": ata,
            "lines": ["[00:00:00] [en] [S01] I will send it"],
            "source_turns": [{"segment_id": "word-1"}],
            "files": ["ata.json", "ata.pdf", "ata.docx"],
            "revision": "fixture1",
            "revisions": ["fixture1"],
            "edit_token": "fixture",
            "speakers": ["S01"],
            "speaker_names": {},
            "original_actions": ata["acoes"],
            "manual_actions": {},
            "manual_added": [],
            "manual_removed": [],
            "manual_confirmed": [],
            "content_kind": "auto",
            "meeting_language": "auto",
            "transcript_partial": False,
        }
        page = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(
            encoding="utf-8"
        )
        stub = """<script>
window.EventSource = class {};
window.confirm = () => true;
window.fetch = async path => ({ok: true, json: async () => {
  if(path.includes("/api/meetings/")) return FIXTURE;
  if(path.includes("/api/history/status")) return {damaged:0};
  if(path.includes("/api/history")) return [];
  throw Error("synthetic unavailable endpoint");
}});
</script>""".replace("FIXTURE", json.dumps(view, ensure_ascii=False))
        assertion = """<script>
(async () => {
  await openHist("fixture");
  if(document.querySelector("#finalizeBtn").classList.contains("hidden")) throw Error("final button hidden");
  const speaker = document.querySelector("[data-speaker]");
  speaker.value = "Lina"; speaker.dispatchEvent(new Event("input", {bubbles:true}));
  if(!document.querySelector("#finalizeBtn").disabled) throw Error("publication not blocked");
  document.querySelector("#addAction").click();
  if(!document.querySelector("[data-added]")) throw Error("manual action missing");
  document.querySelector("[data-evidence]").click();
  if(!document.activeElement.classList.contains("ln")) throw Error("evidence navigate failed");
  document.documentElement.dataset.deliveryTest = "pass";
})().catch(error => {document.documentElement.dataset.deliveryTest = error.message;});
</script>"""
        page = page.replace("<script>", stub + "<script>", 1).replace(
            "</body>", assertion + "</body>"
        )
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "fixture.html"
            source.write_text(page, encoding="utf-8")
            result = subprocess.run(
                [
                    str(browser),
                    "--headless",
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--disable-extensions",
                    "--no-first-run",
                    f"--user-data-dir={folder / 'profile'}",
                    "--window-size=800,700",
                    "--virtual-time-budget=3000",
                    "--dump-dom",
                    source.as_uri(),
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
            self.assertIn(
                b'data-delivery-test="pass"', result.stdout, result.stdout[:300]
            )
