"""Stage 11 synthetic regression tests. No microphone, GPU or inference."""

import asyncio
import os
import tempfile
import threading
import unittest
import wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from stage11_test_support import FakeRecorder, isolated_web

from mover_product import (
    MeetingFiles,
    capture_wav,
    meeting_id,
    meeting_storage,
    turn_lines,
    write_json,
)


ROWS = [
    {
        "segment_id": "word-1",
        "speaker_id": "S01",
        "speaker_state": "assigned",
        "language_code": "en",
        "text": "I will send it",
        "start_seconds": 0,
        "end_seconds": 1,
    },
    {
        "segment_id": "word-2",
        "speaker_id": "S01",
        "speaker_state": "assigned",
        "language_code": "en",
        "text": "tomorrow",
        "start_seconds": 1,
        "end_seconds": 2,
    },
    {
        "segment_id": "word-3",
        "speaker_id": "S01",
        "speaker_state": "assigned",
        "language_code": "zh",
        "text": "你好",
        "start_seconds": 2,
        "end_seconds": 3,
    },
]


def document():
    citation = [{"segment_id": "word-1", "quote": "I will send it"}]
    return {
        "meta": {
            "idioma": "English",
            "data": "2026-12-16",
            "fonte": "Fixture",
            "duracao": "00:02:10",
        },
        "titulo": "Minutes",
        "resumo": "",
        "topicos": [],
        "decisoes": [],
        "proximos_passos": [],
        "pendencias": [],
        "structured_items": [
            {
                "text": "Send it",
                "owner": "S01",
                "deadline": None,
                "evidence": citation,
                "category": "action",
            },
            {
                "text": "Review",
                "owner": "Lina",
                "deadline": None,
                "evidence": citation,
                "category": "action",
            },
        ],
        "acoes": [
            {"responsavel": "S01", "tarefa": "Send it", "prazo": None},
            {"responsavel": "Lina", "tarefa": "Review", "prazo": None},
        ],
    }


class ProductTests(unittest.TestCase):
    def test_capture_cancel_and_cleanup(self):
        cancel = threading.Event()
        recorder = FakeRecorder()
        capture_wav(recorder, cancel)
        self.assertTrue(recorder.started)
        self.assertFalse(recorder.thread.is_alive())
        cancel.set()
        recorder = FakeRecorder()
        capture_wav(recorder, cancel)
        self.assertFalse(recorder.started)

    def test_binding_grouping_and_versions(self):
        with tempfile.TemporaryDirectory() as temp:
            files = MeetingFiles(temp, meeting_id("fixture"))
            other = MeetingFiles(temp, meeting_id("fixture"))
            self.assertNotEqual(files.mid, other.mid)
            write_json(files.file("transcript.json"), {"segments": ROWS})
            write_json(files.file("ata.json"), document())
            first = files.publish(document())
            changes = files.update_edits(
                first,
                None,
                {"S01": "Ágata 王"},
                {
                    "1": {
                        "responsavel": "Lina",
                        "tarefa": "Review the notes",
                        "prazo": "amanhã",
                    },
                },
            )
            self.assertEqual(
                files.display(first)["acoes"][0]["responsavel"], "Ágata 王"
            )
            self.assertEqual(files.original(first)["acoes"][0]["responsavel"], "S01")
            self.assertEqual(files.display(first)["acoes"][1]["prazo"], "amanhã")
            self.assertEqual(
                files.display(first)["evidence_participants"]["word-1"], "Ágata 王"
            )
            self.assertEqual(other.edits()["names"], {})
            lines = turn_lines(files.rows(), changes["names"])
            self.assertEqual(len(lines), 2)
            self.assertIn("I will send it tomorrow", lines[0])
            self.assertIn("[Ágata 王]", lines[0])
            self.assertEqual(files.rows(), ROWS)
            second = files.publish(document())
            self.assertEqual(files.revisions(), [second, first, "legacy"])
            self.assertEqual(files.display(second)["acoes"][1]["responsavel"], "Lina")
            self.assertEqual(
                files.display(first)["acoes"][1]["tarefa"], "Review the notes"
            )
            self.assertEqual(
                files.display(second)["acoes"][0]["responsavel"], "Ágata 王"
            )
            with self.assertRaises(RuntimeError):
                files.update_edits(first, changes["token"], {}, {})
            files.update_edits(second, changes["token"], {"S01": ""}, {})
            self.assertNotIn(
                "Ágata 王", turn_lines(files.rows(), files.edits()["names"])[0]
            )

    def test_atomic_pointer_failure_preserves_published_minutes(self):
        import mover_product

        with tempfile.TemporaryDirectory() as temp:
            files = MeetingFiles(temp, "fixture")
            first = files.publish(document())
            original = mover_product.write_json

            def write(path, body):
                if path.name.endswith("_current.json"):
                    raise OSError("simulated publication failure")
                original(path, body)

            with (
                patch.object(mover_product, "write_json", side_effect=write),
                self.assertRaises(OSError),
            ):
                files.publish(document())
            self.assertEqual(files.version(), first)
            self.assertEqual(files.original(first)["titulo"], "Minutes")

    def test_storage_rejects_checkout(self):
        with patch.dict(
            os.environ,
            {"MOVER_MEETING_DIR": str(Path(__file__).resolve().parents[1] / "atas")},
        ):
            with self.assertRaises(ValueError):
                meeting_storage({})


class AuditTests(unittest.TestCase):
    def test_real_external_wav_preparation_for_three_sources(self):
        import json
        import subprocess
        import sys

        checkout = Path(__file__).resolve().parents[1]
        research = Path(os.environ.get("MOVER_ROOT", r"D:\\MeetingAssistant"))
        with tempfile.TemporaryDirectory() as temp:
            scope = Path(temp)
            storage = scope / "private"
            storage.mkdir()
            work = storage / "work"
            work.mkdir()
            for index, name in enumerate(
                ("_uploads/input.wav", "recording.wav", "_recovery/input.wav")
            ):
                source = storage / name
                source.parent.mkdir(exist_ok=True)
                with wave.open(str(source), "wb") as audio:
                    rate = 8000 if index == 2 else 16000
                    audio.setparams((1, 2, rate, 0, "NONE", ""))
                    audio.writeframes(bytes(rate * 2))
                receipt = work / f"prepare-{index}.json"
                command = [
                    sys.executable,
                    "-B",
                    checkout / "mover_product_worker.py",
                    research,
                    storage,
                    "prepare",
                    source,
                    receipt,
                    "fixture",
                ]
                run = subprocess.run(command, capture_output=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stderr.decode(errors="replace"))
                result = json.loads(receipt.read_bytes())
                self.assertEqual(result["processing_duration_seconds"], 1.0)
                self.assertTrue((storage / result["processing_path"]).is_file())
            outside = scope / "escaped.wav"
            outside.write_bytes(source.read_bytes())
            rejected = subprocess.run(
                [*command[:6], outside, work / "reject.json", "fixture"],
                capture_output=True,
                timeout=30,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn(b"authorized storage root", rejected.stderr)
            self.assertFalse((work / "reject.json").exists())

    def test_product_normalization_calls_real_preparer_under_private_root(self):
        import json
        import subprocess
        import sys
        import mover_product_audio as product

        class CPUOnly:
            def __init__(self, work, cancel, device):
                self.work = work

            def run(self, stage, args, **options):
                reply = subprocess.run(
                    args, check=True, capture_output=True, timeout=20
                )
                (self.work / f"{stage}.log").write_bytes(reply.stdout)

        def model_free(source, work, mid, cancel, stage, publish, storage, timeout):
            receipt = work / "worker-prepare.json"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    product.TARGET / "mover_product_worker.py",
                    Path(os.environ.get("MOVER_ROOT", r"D:\MeetingAssistant")),
                    storage,
                    "prepare",
                    source,
                    receipt,
                    mid,
                ],
                check=True,
                capture_output=True,
                timeout=20,
            )
            return json.loads(receipt.read_bytes())

        with tempfile.TemporaryDirectory() as temp:
            storage = Path(temp).resolve()
            source = storage / "recording.wav"
            work = storage / "work"
            work.mkdir()
            with wave.open(str(source), "wb") as audio:
                audio.setparams((1, 2, 8000, 0, "NONE", ""))
                audio.writeframes(bytes(16000))
            with (
                patch.object(product.normalization.legacy, "Supervisor", CPUOnly),
                patch.object(
                    product.normalization.legacy,
                    "vulkan",
                    return_value={"gpu_identity": {"uuid": "unused"}},
                ),
                patch.object(product, "transcribe_prepared", side_effect=model_free),
                patch.object(
                    product.normalization.legacy,
                    "source_root",
                    return_value=Path(r"D:\\MeetingAssistant"),
                ),
            ):
                prepared = product.run_audio(
                    source,
                    work,
                    "fixture",
                    threading.Event(),
                    lambda *_: None,
                    lambda *_: None,
                    storage=storage,
                )
            self.assertEqual(prepared["processing_duration_seconds"], 1.0)
            self.assertEqual(prepared["processing_path"], "work/normalized-input.wav")
            self.assertTrue(source.exists())
            self.assertTrue((work / "ingestion-v2.json").exists())
            self.assertFalse((work / "normalized-input.wav").exists())

    def test_owner_mapping_edits_and_negation(self):
        with tempfile.TemporaryDirectory() as temp:
            files = MeetingFiles(temp, "review")
            write_json(files.file("transcript.json"), {"segments": ROWS})
            data = document()
            for quote in (
                "I will not send it",
                "Eu não vou enviar",
                "我不会提交",
                "I might send it",
            ):
                claim = {
                    "text": "Suggestion",
                    "owner": None,
                    "deadline": None,
                    "category": "action",
                    "evidence": [{"segment_id": "word-1", "quote": quote}],
                }
                data["structured_items"].append(claim)
                data["acoes"].append(
                    {"responsavel": None, "tarefa": "Suggestion", "prazo": None}
                )
            first = files.publish(data)
            edits = files.update_edits(
                first, None, {"S01": "Ágata 王"}, {"0": {"prazo": "tomorrow"}}
            )
            visible = files.display(first)
            self.assertEqual(visible["acoes"][0]["responsavel"], "Ágata 王")
            self.assertEqual(visible["structured_items"][0]["owner"], "Ágata 王")
            self.assertEqual(visible["structured_items"][0]["deadline"], "tomorrow")
            self.assertEqual(visible["acoes"][0]["manual_fields"], ["prazo"])
            self.assertEqual(visible["acoes"][1]["responsavel"], "Lina")
            self.assertTrue(all(a["responsavel"] is None for a in visible["acoes"][2:]))
            changed = files.update_edits(
                first, edits["token"], {"S01": "Jordan"}, edits["actions"][first]
            )
            self.assertEqual(files.display(first)["acoes"][0]["responsavel"], "Jordan")
            second = files.publish(document())
            files.restore(first, second, changed["token"])
            self.assertEqual(files.version(), first)
            self.assertIn(second, files.revisions())
            files.update_edits(
                first, changed["token"], {}, {"0": {"prazo": "tomorrow"}}
            )
            self.assertEqual(
                files.display(first)["acoes"][0]["responsavel"], "Speaker 1"
            )

    def test_language_preference_survives_periodic_status_refresh(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is unavailable.")
        page = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(
            encoding="utf-8"
        )
        begin = page.index("async function loadInfo()")
        finish = page.index("function renderLangSeg()", begin)
        script = (
            """
const assert = require("node:assert/strict");
const nodes = new Map();
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, {dataset: {}, classList: {toggle(){}}});
  return nodes.get(id);
};
const store = {get(_key, fallback) { return fallback; }};
const t = key => key;
const req = async () => ({llama_cpp:{ok:true}, whisper_model:"W04", llm_model:"fixture",
  languages:["English"], ata_language:"English", meeting_language:"pt", mics:[]});
let info, lang;
function renderLangSeg(){}
function loadRecovery(){}
function renderOutputs(){}
"""
            + page[begin:finish]
            + """
(async () => {
  await loadInfo();
  assert.equal($("#meetingLang").value, "pt");
  $("#meetingLang").value = "zh";
  await loadInfo();
  assert.equal($("#meetingLang").value, "zh");
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        )
        checked = subprocess.run(
            [node, "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=10
        )
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_frontend_resets_new_meeting_and_cancels_local_upload(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("Node is unavailable.")
        page = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(
            encoding="utf-8"
        )
        snippets = [
            page[page.index("let activeUpload") : page.index("function toast(")],
            page[
                page.index("function showStart()") : page.index("function showWork()")
            ],
            page[
                page.index('$("#cancelBtn").addEventListener') : page.index(
                    "async function sendFile"
                )
            ],
        ]
        script = (
            """
const assert = require("node:assert/strict");
const nodes = new Map();
const $ = id => {
  if (!nodes.has(id)) nodes.set(id, {value:"narrative", classList:{add(){},remove(){},toggle(){}},
    addEventListener(_event, fn){this.click=fn}});
  return nodes.get(id);
};
let view, info, posts = 0, stopped = 0;
const stopPlayback = () => {stopped++};
let live = {phase:"uploading"};
const isBusy = () => false, renderHistory = () => {}, confirm = () => true;
const store = {get(_k,v){return v}};
const t = key => key;
const post = () => {posts++; return Promise.resolve();};
class XMLHttpRequest {
  constructor(){this.upload={};}
  open() {}
  setRequestHeader() {}
  send() {}
  abort() {this.onabort(); this.onloadend();}
}
"""
            + "\n".join(snippets)
            + """
showStart();
assert.equal($("#contentKind").value,"auto");
assert.equal(stopped,1);
const pending = upload("/fake", {}, () => {});
$("#cancelBtn").click();
pending.then(() => {throw Error("expected abort")}, error => {
  assert.equal(error.name,"AbortError");
  assert.equal(posts,0);
  assert.equal(activeUpload,null);
}).catch(error => {console.error(error); process.exitCode=1;});
"""
        )
        completed = subprocess.run(
            [node, "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=10
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_numeric_spacing_and_untimed_words(self):
        rows = [
            {**ROWS[0], "text": word, "start_seconds": n, "end_seconds": n + 1}
            for n, word in enumerate(["USD", "$", "1", ",", "234", ".", "56", "!"])
        ]
        rows += [
            {
                **ROWS[2],
                "text": "你好，世界",
                "start_seconds": None,
                "end_seconds": None,
            }
        ]
        lines = turn_lines(rows)
        self.assertTrue(lines[0].endswith("USD $1,234.56!"))
        self.assertTrue(lines[1].startswith("[--:--:--]"))
        self.assertTrue(lines[1].endswith("你好，世界"))


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.web = isolated_web(self, self.temp.name)

    def test_gpu_failure_occurs_after_capture_and_leaves_retryable_wav(self):
        web = self.web
        runner = web.runner
        runner.cancel.clear()

        @contextmanager
        def unavailable(*_):
            mid = runner.bus.state["id"]
            with wave.open(runner.path_for(mid, "gravacao.wav"), "rb") as audio:
                self.assertEqual(audio.getnframes(), 8000)
            raise RuntimeError("GPU unavailable")
            yield

        with (
            patch.object(web, "RecordingOnly", FakeRecorder),
            patch.object(web.mover, "gpu_slot", unavailable),
        ):
            with self.assertRaisesRegex(RuntimeError, "GPU unavailable"):
                runner.job_mic(0, "English", declared="zh")
        mid = runner.bus.state["id"]
        self.assertEqual(runner.files(mid).preferences()["meeting_language"], "zh")
        self.assertEqual(runner.files(mid).preferences()["duration_seconds"], 1)
        self.assertIn(mid, {row["id"] for row in web.recovery_list()})
        self.assertIsNone(runner.rec)

    def test_upload_disconnect_cleans_only_temporary_file(self):
        class Upload:
            async def stream(self):
                yield b"bytes"
                raise ConnectionError("disconnected")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kept = root / "old.wav"
            kept.write_bytes(b"old")
            with self.assertRaises(ConnectionError):
                asyncio.run(self.web.save_body(Upload(), root / "incoming.wav", 100))
            self.assertEqual(list(root.iterdir()), [kept])

    def test_upload_cancel_timeout_and_disk_space(self):
        web = self.web

        class DelayedUpload:
            async def stream(self):
                await asyncio.sleep(60)
                yield b"late"

        async def cancel_upload(path):
            signal = threading.Event()
            asyncio.get_running_loop().call_later(0.01, signal.set)
            await web.save_body(DelayedUpload(), path, 64, cancel=signal)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "upload.wav"
            with self.assertRaises(HTTPException) as cancelled:
                asyncio.run(cancel_upload(path))
            self.assertEqual(cancelled.exception.status_code, 409)
            with (
                patch.object(web, "UPLOAD_IDLE_SECONDS", 0.01),
                self.assertRaises(HTTPException) as timeout,
            ):
                asyncio.run(web.save_body(DelayedUpload(), path, 64))
            self.assertEqual(timeout.exception.status_code, 408)
            with patch.object(
                web.shutil, "disk_usage", return_value=type("Disk", (), {"free": 1})()
            ):
                with self.assertRaises(HTTPException) as full:
                    asyncio.run(web.save_body(DelayedUpload(), path, 64))
                self.assertEqual(full.exception.status_code, 507)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_silence_startup_and_device_failures(self):
        web = self.web
        level, silence = web.capture_level(web.core.np.zeros(8000), 32000)
        self.assertEqual((level, silence), (0, 40000))
        level, silence = web.capture_level(web.core.np.ones(8000) / 2, silence)
        self.assertEqual((level, silence), (0.5, 0))

        class BrokenRecorder(FakeRecorder):
            def start(self):
                raise OSError("device startup")

        recorder = BrokenRecorder()
        with self.assertRaises(OSError):
            capture_wav(recorder, threading.Event())
        self.assertTrue(recorder.stop_ev.is_set())
        recorder = FakeRecorder()
        recorder.error = OSError("device lost")
        with self.assertRaisesRegex(RuntimeError, "captura falhou"):
            capture_wav(recorder, threading.Event())
        self.assertFalse(recorder.thread.is_alive())

    def test_history_skips_corrupt_and_future_but_keeps_legacy(self):
        runner = self.web.runner
        prefix = meeting_id("history")
        legacy = runner.files(prefix + "-legacy")
        legacy.file("transcricao.txt").write_text("Legacy", encoding="utf-8")
        write_json(legacy.file("ata.json"), document())
        corrupt = runner.files(prefix + "-corrupt")
        corrupt.file("transcricao.txt").write_text("Corrupt", encoding="utf-8")
        corrupt.file("ata.json").write_bytes(b"{bad")
        future = runner.files(prefix + "-future")
        future.file("transcricao.txt").write_text("Future", encoding="utf-8")
        write_json(
            future.file("transcript.json"), {"schema_version": 99, "segments": []}
        )
        selected = {
            row["id"] for row in runner.history() if row["id"].startswith(prefix)
        }
        self.assertEqual(selected, {legacy.mid})
        self.assertGreaterEqual(runner.damaged_meetings, 2)

    def test_upload_reservation_and_existing_audio_recovery(self):
        web = self.web
        runner = web.runner
        with patch.object(
            runner, "job_file", side_effect=RuntimeError("prestart failure")
        ):
            runner.reserve()
            try:
                with self.assertRaises(HTTPException):
                    runner.reserve()
            finally:
                runner.release()
        from mover_recovery import preserve_failed_upload

        raw = Path(self.temp.name) / (meeting_id("input") + ".wav")
        raw.write_bytes(b"fixture")
        key = preserve_failed_upload(raw, self.temp.name, "Test")
        response = web.recovery_download(key)
        self.assertEqual(Path(response.path).read_bytes(), b"fixture")
        web.recovery_dismiss(key)
        self.assertTrue(Path(response.path).exists())
        self.assertNotIn(key, {item["id"] for item in web.recovery_list()})

    def test_regeneration_requires_current_revision_and_edit_acknowledgement(self):
        web = self.web
        runner = web.runner
        mid = meeting_id("fixture")
        files = runner.files(mid)
        files.file("transcricao.txt").write_text("Fixture", encoding="utf-8")
        files.set_preferences(content_kind="narrative", duration_seconds=130.25)
        revision = files.publish(document())
        edits = files.update_edits(
            revision,
            None,
            {},
            {
                "0": {"responsavel": "", "tarefa": "Edited instruction", "prazo": ""},
            },
        )

        class Regenerate:
            body = {
                "id": mid,
                "lang": "English",
                "revision": revision,
                "edit_token": edits["token"],
            }

            async def json(self):
                return self.body

        with self.assertRaises(HTTPException) as blocked:
            asyncio.run(web.job_regen(Regenerate()))
        self.assertEqual(blocked.exception.status_code, 409)
        self.assertFalse(runner.busy)
        request = Regenerate()
        request.body = {**request.body, "acknowledge_edits": True}

        def finish(mid, rows, lang, source, duration, work, policy):
            self.assertEqual(duration, 130.25)
            self.assertEqual(web.policy_kind(policy), "narrative")
            files.publish(document())

        with (
            patch.object(web.mover, "gpu_slot"),
            patch.object(runner, "finish", side_effect=finish) as call,
        ):
            asyncio.run(web.job_regen(request))
            runner.worker_thread.join(5)
            call.assert_called_once()
        self.assertNotEqual(files.version(), revision)
        self.assertEqual(
            files.display(revision)["acoes"][0]["tarefa"], "Edited instruction"
        )

    def test_corrected_regeneration_loads_beta_schema_and_bound_evidence(self):
        from contextlib import nullcontext

        web = self.web
        runner = web.runner
        mid = meeting_id("beta")
        files = runner.files(mid)
        origin = runner._work(mid)
        row = {**ROWS[0], "end_seconds": 1, "text": " R$ 2,400.50"}
        asr = {
            "schema_version": "beta-transcription-result-v1",
            "transcription_id": "registered-capture",
            "execution_status": "success",
            "segments": [row],
            "unassignable_content": [],
            "decoder_calls": [
                {
                    "call_id": "call_0000",
                    "padded_start_sample": 0,
                    "core_start_sample": 0,
                    "core_end_sample_exclusive": 16000,
                    "raw_segments": [
                        {
                            "words": [
                                {
                                    "word_id": "word-1",
                                    "text": row["text"],
                                    "start": 0,
                                    "end": 1,
                                }
                            ]
                        }
                    ],
                }
            ],
        }
        write_json(origin / "asr.json", asr)
        write_json(
            origin / "diarization.json",
            {
                "activities": [
                    {"start_s": 0, "end_s": 1, "speaker_id": "S01"},
                ]
            },
        )
        files.file("transcricao.txt").write_text(row["text"], encoding="utf-8")
        write_json(
            files.file("transcript.json"),
            {
                "schema_version": 2,
                "source_work": origin.name,
                "segments": [row],
            },
        )
        revision = files.publish(
            {
                **document(),
                "representation": "sequence-v1",
                "overview_status": "disabled",
            }
        )

        class Request:
            async def json(self):
                return {
                    "id": mid,
                    "lang": "English",
                    "revision": revision,
                    "edit_token": None,
                }

        def extract(server, evidence, language, work, status, policy, *, ledger_only):
            self.assertTrue(ledger_only)
            self.assertEqual(evidence[0]["text"], "R$ 2,400.50")
            self.assertEqual(evidence[0]["source_segment_ids"], ["word-1"])
            return (
                [],
                "Regenerated",
                {"status": "complete", "overview_status": "disabled"},
            )

        with (
            patch.object(web.mover, "gpu_slot", return_value=nullcontext()),
            patch.object(web.mover, "runtime_status", return_value=(True, "")),
            patch("mover_minutes.minutes_server", return_value=nullcontext(object())),
            patch("mover_minutes_v3.seeded_sampling", return_value=42),
            patch(
                "mover_minutes_v3.detailed_corrected", side_effect=extract
            ) as extraction,
        ):
            asyncio.run(web.job_regen(Request()))
            runner.worker_thread.join(5)
            extraction.assert_called_once()
        self.assertNotEqual(files.version(), revision)
        self.assertEqual(
            files.original(files.version())["representation"], "sequence-v1"
        )

    def test_null_metadata_and_malformed_recovery_are_isolated(self):
        web = self.web
        mid = meeting_id("null")
        files = web.runner.files(mid)
        files.file("transcricao.txt").write_text("Transcript", encoding="utf-8")
        write_json(files.file("ata.json"), {**document(), "meta": None})
        self.assertIn(mid, {row["id"] for row in web.runner.history()})
        self.assertIn("Minutes", web.runner.meeting(mid)["md"])
        broken = web.runner.files(meeting_id("damaged"))
        broken.file("meeting.json").write_text("null", encoding="utf-8")
        recovery = Path(self.temp.name) / "_recovery"
        recovery.mkdir()
        write_json(recovery / ("a" * 32 + ".json"), {"file": None})
        write_json(
            recovery / ("b" * 32 + ".json"),
            {"file": "b" * 32 + ".wav", "original_upload_name": None},
        )
        (recovery / ("b" * 32 + ".wav")).write_bytes(b"fixture")
        self.assertEqual(
            [row["label"] for row in web.recovery_list()], ["Arquivo recuperado"]
        )

    def test_interrupted_upload_journal_and_incomplete_download_only(self):
        web = self.web
        root = Path(self.temp.name)
        complete_name = meeting_id("input") + ".wav"
        complete = web.upload_journal(
            root, complete_name, "audio", original_upload_name="test.wav"
        )
        partial = web.upload_journal(
            root,
            meeting_id("input") + ".wav",
            "audio",
            original_upload_name="unfinished.wav",
        )
        (complete.parent / complete_name).write_bytes(b"complete fixture")
        partial.with_suffix(".part").write_bytes(b"partial fixture")
        # New Runner represents a process restart, independent of the upload request.
        restarted = web.Runner({**web.cfg, "meeting_storage": str(root)}, web.Bus())
        with patch.object(web, "runner", restarted):
            states = {row["id"]: row["retryable"] for row in web.recovery_list()}
            self.assertEqual(states, {complete.stem: True, partial.stem: False})
            self.assertTrue(
                web.recovery_download(partial.stem).filename.endswith(".partial")
            )
            with self.assertRaises(HTTPException) as rejected:
                asyncio.run(web.recovery_retry(partial.stem, None))
            self.assertEqual(rejected.exception.status_code, 409)
            web.recovery_dismiss(partial.stem)
            self.assertTrue(partial.with_suffix(".part").is_file())
            self.assertNotIn(partial.stem, web.retained_audio())

    def test_meter_aggregates_peaks_without_dropping_pcm(self):
        import wave

        web = self.web
        output = Path(self.temp.name) / "meter.wav"
        recorder = web.RecordingOnly(0, lambda _: None, web.cfg, str(output))
        recorder.in_sr = 8000
        frames = [web.core.np.ones(5) * level for level in (0.1, 0.9, 0.2)]
        for block in frames:
            recorder.q.put(block)
        recorder.stop_ev.set()
        peaks = []
        recorder.meter = lambda peak, silent: peaks.append(peak)
        with patch.object(web.time, "monotonic", side_effect=[1.0, 1.0, 1.2, 1.6]):
            with wave.open(str(output), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                recorder._drain(wav)
        self.assertEqual(peaks, [0.1, 0.9])
        with wave.open(str(output), "rb") as wav:
            self.assertEqual(wav.getnframes(), 15)
            self.assertEqual(wav.getframerate(), 8000)

    def test_meter_display_failure_does_not_interrupt_pcm(self):
        web = self.web
        output = Path(self.temp.name) / "meter-error.wav"
        recorder = web.RecordingOnly(0, lambda _: None, web.cfg, str(output))
        for _ in range(2):
            recorder.q.put(web.core.np.ones(20))
        recorder.stop_ev.set()

        def failing_meter(*_):
            raise RuntimeError("display failed")

        recorder.meter = failing_meter
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            recorder._drain(wav)
        self.assertIsNone(recorder.meter)
        with wave.open(str(output), "rb") as wav:
            self.assertEqual(wav.getnframes(), 40)

    def test_explicit_speaker_projection_uncertainty_and_localized_exports(self):
        web = self.web
        files = web.runner.files(meeting_id("display"))
        row = {**ROWS[0], "text": "R$ 2,400.50"}
        uncertain = {**ROWS[1], "speaker_state": "partial_coverage"}
        write_json(files.file("transcript.json"), {"segments": [row, uncertain]})
        data = document()
        data["resumo"] = "S01 informou R$ 2,400.50. S010 não foi identificado."
        data["structured_items"][0]["text"] = "S01 informou R$ 2,400.50"
        data["structured_items"][0]["evidence"] = [
            {"segment_id": uncertain["segment_id"], "quote": "S01 disse 2,400.50"}
        ]
        revision = files.publish(data)
        files.update_edits(
            revision, None, {"S01": "Ágata 王"}, {"0": {"prazo": "amanhã"}}
        )
        projected = files.display(revision)
        self.assertIn("Ágata 王 informou R$ 2,400.50", projected["resumo"])
        self.assertIn("S010", projected["resumo"])
        self.assertEqual(projected["acoes"][0]["responsavel"], "Ágata 王")
        self.assertEqual(
            projected["structured_items"][0]["evidence"][0]["quote"],
            "S01 disse 2,400.50",
        )
        self.assertIn(uncertain["segment_id"], projected["uncertain_evidence"])
        self.assertIn("[? · S01]", turn_lines([uncertain], files.edits()["names"])[0])
        for lang, heading in (
            ("português", "Campos editados manualmente"),
            ("English", "Manually edited fields"),
            ("中文", "手动编辑的字段"),
        ):
            projected["meta"]["idioma"] = lang
            self.assertIn(heading, web.render_minutes(projected))
        self.assertTrue(files.original(revision)["resumo"].startswith("S01"))

    def test_imported_speakers_are_listed_in_the_meeting_view(self):
        web = self.web
        mid = meeting_id("imported")
        files = web.runner.files(mid)
        files.file("transcricao.txt").write_text(
            "[00:00:00] Ana: Bom dia\n[00:00:05] Bruno: Obrigado\n", encoding="utf-8"
        )
        rows = [
            {"segment_id": "import-000001", "speaker_id": "Ana", "text": "Bom dia"},
            {"segment_id": "import-000002", "speaker_id": "Bruno", "text": "Obrigado"},
        ]
        write_json(files.file("imported-rows.json"), {"schema_version": 1, "segments": rows})
        view = web.runner.meeting(mid)
        self.assertEqual(view["speakers"], ["Ana", "Bruno"])
        self.assertEqual(view["speaker_labels"], {"Ana": "Ana", "Bruno": "Bruno"})
        self.assertEqual(len(view["lines"]), 2)

    def test_download_projects_edits_and_preserves_original_evidence(self):
        web = self.web
        mid = meeting_id("fixture")
        files = web.runner.files(mid)
        files.file("transcricao.txt").write_text("I will send it", encoding="utf-8")
        write_json(
            files.file("transcript.json"), {"schema_version": 2, "segments": ROWS}
        )
        revision = files.publish(document())
        files.update_edits(revision, None, {"S01": "王"}, {})
        meetings = web.runner.meeting(mid)
        self.assertIn("ata.md", meetings["files"])
        self.assertNotIn("gravacao.wav", meetings["files"])
        for kind in ("ata.md", "ata.json", "transcricao.txt", "transcript.json"):
            self.assertIn("王", web.download(mid, kind, revision).body.decode())
        self.assertEqual(
            files.original(revision)["structured_items"], document()["structured_items"]
        )

    def test_speaker_suggestions_are_shown_but_never_rename(self):
        web = self.web
        mid = meeting_id("hints")
        files = web.runner.files(mid)
        files.file("transcricao.txt").write_text("[00:00:01] [en] [S01] I'm Laura", encoding="utf-8")
        turn = {
            "segment_id": "sv1-0001",
            "speaker_id": "S01",
            "speaker_state": "assigned",
            "attribution_uncertain": False,
            "text": "Hi, I'm Laura, and I'm the project manager.",
            "start_seconds": 1.0,
            "end_seconds": 3.0,
            "language_code": "en",
        }
        write_json(
            files.file("transcript.json"),
            {"schema_version": 2, "segments": ROWS, "display_turns": [turn]},
        )
        revision = files.publish(document())
        view = web.runner.meeting(mid)
        (hint,) = view["speaker_suggestions"]["S01"]
        self.assertEqual((hint["name"], hint["role"]), ("Laura", "Gerente de projeto"))
        self.assertEqual(view["speaker_suggestion_conflicts"], [])
        self.assertEqual(view["speaker_names"], {})
        self.assertEqual(files.edits()["names"], {})
        self.assertNotIn("Laura", view["ata"]["acoes"][0]["responsavel"])
        self.assertNotIn("Laura", web.render_minutes(files.display(revision)))

    def test_pasted_transcript_gets_no_speaker_suggestions(self):
        web = self.web
        mid = meeting_id("pasted-hints")
        files = web.runner.files(mid)
        files.file("transcricao.txt").write_text(
            "Ana: Bom dia, eu sou a Renata, relatora.\nBruno: Obrigado\n", encoding="utf-8"
        )
        rows = [
            {"segment_id": "import-000001", "speaker_id": "Ana", "speaker_state": "assigned",
             "text": "Bom dia, eu sou a Renata, relatora."},
            {"segment_id": "import-000002", "speaker_id": "Bruno", "speaker_state": "assigned",
             "text": "Obrigado"},
        ]
        write_json(files.file("imported-rows.json"), {"schema_version": 1, "segments": rows})
        view = web.runner.meeting(mid)
        self.assertEqual(len(view["source_turns"]), 2)
        self.assertEqual(view["speaker_suggestions"], {})
        self.assertEqual(view["speaker_suggestion_conflicts"], [])


if __name__ == "__main__":
    unittest.main()
