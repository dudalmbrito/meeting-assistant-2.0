"""Meeting Assistant — interface web local.

Reaproveita o núcleo do app.py (Whisper, VAD, microfone, ata via llama.cpp Vulkan) e serve
uma página em http://127.0.0.1:8765. Só aceita conexões locais.

    python web.py            (ou run_web.bat)
"""

import asyncio
import datetime
import hashlib
import json
import os
import queue
import shutil
import time
import wave
import re
from urllib.parse import quote
import threading
import tempfile
from pathlib import Path
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

import app as core
import mover_gpu
import mover_mvp as mover
from mover_asr_quality import assess
from mover_call_audio import DEFAULT_OUTPUT, CallMixer, SystemAudio, list_outputs
from mover_minutes import DEFAULT_POLICY, DETAIL_LEVELS, generate_minutes
from app import LABELS, hms, log
from mover_representation import corrected_rows
from mover_speaker_hints import speaker_suggestions
from mover_product import (
    LANGUAGES as MEETING_LANGUAGES,
    REVISION,
    MeetingFiles,
    atomic_bytes,
    capture_wav,
    meeting_id,
    metadata,
    meeting_storage,
    read_json,
    storage_warning,
    turn_lines,
    turn_groups,
    participant_labels,
    write_json,
)

WEB_DIR = os.path.join(core.APP_DIR, "web")
LINE_RE = re.compile(r"^\[(\d+):(\d+):(\d+)\]")
FILE_KINDS = {
    "transcricao.txt",
    "ata.md",
    "ata.json",
    "gravacao.wav",
    "transcript.json",
}


@dataclass(frozen=True)
class CorrectedMode:
    policy: object
    ledger_only: bool
    release: bool = False


def minutes_policy(
    content_kind="auto",
    detail="detailed",
    verify_claims=False,
    representation="legacy",
    ledger_only=False,
):
    if (
        content_kind not in ("auto", "narrative")
        or not isinstance(detail, str)
        or detail not in DETAIL_LEVELS
    ):
        raise HTTPException(400, "Configuração de ata inválida.")
    if type(verify_claims) is not bool:
        raise HTTPException(400, "Verificação de afirmações inválida.")
    policy = replace(
        DEFAULT_POLICY,
        content_kind=content_kind,
        detail=detail,
        verify_claims=verify_claims,
    )
    if representation is None:
        from mover_release_minutes import ROLLBACK, selected_profile

        try:
            profile = selected_profile()
        except ValueError as exc:
            raise HTTPException(
                400, "Perfil inválido. Use qwen35-9b, qwen35-4b ou legacy-qwen3-4b."
            ) from exc
        if profile != ROLLBACK:
            if ledger_only or verify_claims:
                raise HTTPException(
                    400, "O perfil selecionado usa extração e visão geral E11-D."
                )
            return CorrectedMode(policy, False, release=True)
        representation = "legacy"
    if representation == "legacy" and ledger_only is False:
        return policy
    if (
        representation != "sequence-v1"
        or type(ledger_only) is not bool
        or verify_claims
    ):
        raise HTTPException(400, "Modo de representação incompatível.")
    return CorrectedMode(policy, ledger_only)


Cancelled = mover.Cancelled


# --------------------------------------------------------------------------- Event bus (threads -> SSE)
class Bus:
    """Guarda o estado do job atual e o transmite para todos os navegadores conectados."""

    def __init__(self):
        self.lock = threading.Lock()
        self.subs = set()
        self.state = self._idle()

    @staticmethod
    def _idle():
        return {
            "phase": "idle",
            "status": "Pronto.",
            "progress": None,
            "lines": [],
            "ata": None,
            "md": None,
            "id": None,
            "kind": None,
            "fonte": None,
            "started_at": None,
        }

    def _apply(self, ev):
        st, t = self.state, ev["type"]
        if t == "reset":
            self.state = self._idle()
            self.state.update(ev.get("job", {}))
        elif t == "status":
            st["status"], st["progress"] = ev["msg"], ev.get("progress")
        elif t == "phase":
            st["phase"] = ev["phase"]
            st.update(ev.get("extra", {}))
        elif t == "line":
            st["lines"].append(ev["line"])
        elif t == "transcript":
            st["lines"] = ev["lines"]
            st["transcript_partial"] = ev["partial"]
        elif t == "meter":
            st["meter"] = ev
        elif t == "ata":
            st["ata"], st["md"], st["id"] = ev["ata"], ev["md"], ev["id"]
            st["files"] = ev["files"]

    def publish(self, ev):
        with self.lock:
            self._apply(ev)
            subs = list(self.subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except RuntimeError:  # loop fechado
                pass

    def subscribe(self, loop):
        q = asyncio.Queue()
        with self.lock:
            self.subs.add((loop, q))
            snap = json.loads(json.dumps(self.state))
        return q, snap

    def unsubscribe(self, loop, q):
        with self.lock:
            self.subs.discard((loop, q))

    # atalhos
    def status(self, msg, progress=None):
        log.info(msg)
        if progress is None:  # mensagens do generate_ata: "trecho i/n"
            m = re.search(r"trecho (\d+)/(\d+)", msg)
            if m and msg.startswith("Ata"):
                progress = (int(m[1]) - 1) / int(m[2])
        self.publish({"type": "status", "msg": msg, "progress": progress})

    def phase(self, phase, **extra):
        self.publish({"type": "phase", "phase": phase, "extra": extra})


class RecordingOnly(core.MicRecorder):
    """Store native mono PCM without waiting on VAD, resampling or a decoder."""

    def emit_meter(self, level, silent):
        callback = getattr(self, "meter", None)
        if callback:
            try:
                callback(level, silent)
            except Exception:
                self.meter = None
                log.warning("Microphone level display unavailable.")

    def _drain(self, wav):
        wav.setframerate(self.in_sr)
        last_report = 0.0
        last_audio = time.monotonic()
        silent_frames = 0
        interval_peak = 0.0
        while not (self.stop_ev.is_set() and self.q.empty()):
            try:
                block = self.q.get(timeout=0.15)
            except queue.Empty:
                now = time.monotonic()
                if now - last_report >= 0.5:
                    last_report = now
                    self.emit_meter(
                        interval_peak,
                        now - last_audio >= 5 or silent_frames >= 5 * self.in_sr,
                    )
                    interval_peak = 0.0
                continue
            last_audio = time.monotonic()
            wav.writeframes(
                (core.np.clip(block, -1, 1) * 32767).astype("<i2").tobytes()
            )

            level, silent_frames = capture_level(block, silent_frames)
            interval_peak = max(interval_peak, level)
            if last_audio - last_report >= 0.5:
                last_report = last_audio
                self.emit_meter(interval_peak, silent_frames >= 5 * self.in_sr)
                interval_peak = 0.0


class CallRecorder(RecordingOnly):
    """Microphone plus the computer sound, mixed into the same mono WAV."""

    survives_mic_loss = True  # an unplugged headset must not end the call capture
    SYSTEM_SILENCE = 20  # the others may listen for a while before it is a warning

    def __init__(self, device, on_chunk, cfg, wav_path, output=DEFAULT_OUTPUT):
        super().__init__(device, on_chunk, cfg, wav_path)
        self.output = output
        self.system = None
        self.system_state = {"level": 0.0, "silent": False, "connected": True}

    def _cb(self, indata, frames, t, status):
        if status:
            log.info("mic status: %s", status)
        self.q.put(("mic", time.perf_counter(), indata[:, 0].copy()))

    def start(self):
        import sounddevice as sd

        # Both sources use the microphone's rate, so nothing is resampled here.
        rate = core.input_sample_rate(sd, self.device)
        self.system = SystemAudio(
            self.output, rate, lambda start, block: self.q.put(("system", start, block))
        )
        self.system.start()
        super().start()

    def stop(self):
        try:
            if self.system:
                self.system.stop()
        finally:
            super().stop()

    def _drain(self, wav):
        wav.setframerate(self.in_sr)
        mixer = CallMixer(self.in_sr)
        last_report = last_sound = last_voice = time.monotonic()
        peaks = [0.0, 0.0]

        def write(final=False):
            nonlocal last_sound, last_voice
            mic, system = mixer.take(final)
            if not len(mic):
                return
            mixed = core.np.clip(mic + system, -1, 1)
            wav.writeframes((mixed * 32767).astype("<i2").tobytes())
            now = time.monotonic()
            for index, samples in enumerate((mic, system)):
                level, quiet = capture_level(samples, 0)
                peaks[index] = max(peaks[index], level)
                if not quiet and index:
                    last_sound = now
                elif not quiet:
                    last_voice = now

        while not (self.stop_ev.is_set() and self.q.empty()):
            try:
                source, at, block = self.q.get(timeout=0.15)
            except queue.Empty:
                source = None
            if source == "mic":
                mixer.mic(at, block)
            elif source == "system":
                mixer.system(at, block)
            if not self.stop_ev.is_set():
                mixer.keep_time(time.perf_counter())
            write()
            now = time.monotonic()
            if now - last_report >= 0.5:
                last_report = now
                self.system_state = {
                    "level": peaks[1],
                    "silent": now - last_sound >= self.SYSTEM_SILENCE,
                    "connected": bool(self.system and self.system.connected),
                }
                self.emit_meter(peaks[0], now - last_voice >= 5)
                peaks[:] = [0.0, 0.0]
        write(final=True)


def capture_level(block, silent_frames):
    level = float(core.np.max(core.np.abs(block))) if len(block) else 0.0
    return min(level, 1.0), silent_frames + len(block) if level < 0.005 else 0


def meeting_language(value):
    if value not in MEETING_LANGUAGES:
        raise HTTPException(400, "Idioma da reunião inválido.")
    return value


# --------------------------------------------------------------------------- Jobs
CALL_SOURCE = "chamada (computador e microfone)"
DEGENERATE_STATUS = (
    "A transcrição saiu degenerada (o mesmo trecho repetido) mesmo após a "
    "segunda tentativa. A ata não foi gerada."
)


def rows_quality(rows):
    """Quality verdict of transcript rows: audio rows, a saved transcript or a
    pasted .txt. Rows have no decoder windows, so only diversity counts."""
    return assess(
        {"transcript_original": " ".join(str(row.get("text") or "") for row in rows)}
    )


def asr_quality(source):
    """The worker's verdict when present, else one computed from the text."""
    quality = source.get("asr_quality")
    return quality if isinstance(quality, dict) and "status" in quality else assess(source)


def assembly_complete(source, display_rows):
    """Whisper often repeats a short phrase such as "Thank you" in trailing
    silence, and one of those copies can come back without a timestamp. That
    loop alone does not make the transcript partial: every untimed word must be
    part of a flagged repetition for the flag to be cleared."""
    if source["text_assembly_complete"]:
        return True
    if source.get("execution_status", "success") != "success":
        return False
    untimed = [
        word
        for row in display_rows
        for word in row.get("words", [])
        if word["source_segment_id"].startswith("unassignable-")
    ]
    return bool(untimed) and all(
        "suspected_repetition" in word.get("flags", []) for word in untimed
    )


def timestamps_complete(source):
    """Short words with a zero-length timestamp still have a known position.
    Only words whose time is really unknown make the transcript partial."""
    if source.get("timestamp_complete", True):
        return True
    untimed = source.get("unassignable_content") or []
    return bool(untimed) and all(
        item.get("reason") == "zero_duration_timestamp"
        and isinstance(item.get("raw_start"), (int, float))
        and len(str(item.get("text", "")).split()) <= 2
        for item in untimed
    )


def imported_turns(rows):
    """One turn per run of a pasted transcript's rows with the same speaker."""
    turns = []
    for row in rows:
        speaker = row.get("speaker_id")
        if turns and turns[-1]["speaker_id"] == speaker and speaker:
            turns[-1]["text"] += " " + row["text"]
            turns[-1]["source_segment_ids"].append(row["segment_id"])
            continue
        turns.append(
            {
                "segment_id": row["segment_id"],
                "source_segment_ids": [row["segment_id"]],
                "text": row["text"],
                "speaker_id": speaker,
                "speaker_state": row.get("speaker_state") or "unassigned",
                "start_seconds": None,
                "end_seconds": None,
                # A pasted text has no detected language; "?" keeps the
                # transcript line format the page parses.
                "language_code": row.get("language_code") or "?",
            }
        )
    return turns


class Runner:
    def __init__(self, cfg, bus):
        self.cfg = cfg
        self.bus = bus
        self.out_dir = str(meeting_storage(cfg))
        self.storage_warning = storage_warning(self.out_dir)
        if self.storage_warning:
            log.warning(self.storage_warning)
        self.lock = threading.Lock()
        self.busy = False
        self.rec = None
        self.cancel = threading.Event()
        self.worker_thread = None
        self.translation_job = None
        self.translation_pending = {}
        self.auto_translate = True
        self.card = None

    # ---- infra
    def reserve(self):
        with self.lock:
            if self.busy:
                raise HTTPException(409, "Já existe um processamento em andamento.")
            self.busy = True
            self.cancel.clear()

    def release(self):
        with self.lock:
            self.busy = False

    def start(self, kind, fonte, fn, *args, reserved=False):
        if not reserved:
            self.reserve()
        self.bus.publish(
            {
                "type": "reset",
                "job": {
                    "kind": kind,
                    "fonte": fonte,
                    "phase": "starting",
                    "status": "Iniciando…",
                    "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                },
            }
        )

        def wrapper():
            try:
                fn(*args)
            except Cancelled:
                self.bus.status(
                    "Cancelado. Consulte o histórico e os áudios recuperáveis."
                )
                self._terminal("cancelled")
            except Exception as e:
                log.error("Meeting job failed. Exception type: %s", type(e).__name__)
                if isinstance(e, mover_gpu.ResourceError):
                    self.bus.status(str(e))
                    self._terminal("error", reason="resource", error=str(e))
                else:
                    self.bus.status(
                        "Falha no processamento. Consulte os arquivos e a recuperação."
                    )
                    self._terminal("error", error=type(e).__name__)
            finally:
                self.rec = None
                self.release()

        self.worker_thread = threading.Thread(target=wrapper, name="mover-meeting-job")
        try:
            self.worker_thread.start()
        except BaseException:
            self.release()
            raise

    def translation_view(self, mid, revision):
        from mover_delivery_translation import LANG, cached, translation_status

        if not revision:
            return {"translation_status": {}, "translations": {}}
        files = self.files(mid)
        states = translation_status(files, revision)
        if not self.translation_job and not self.busy:
            for value in states.values():
                if value["state"] in ("queued", "generating"):
                    value.update(state="failed", reason="interrupted")
        return {
            "translation_status": states,
            "translations": {
                target: output
                for target in LANG
                if (output := cached(files, revision, target)) is not None
            },
        }

    def _translation_notice(self, mid, revision):
        self.bus.publish(
            {
                "type": "translation",
                "id": mid,
                "revision": revision,
                "translation_status": self.translation_view(mid, revision)[
                    "translation_status"
                ],
            }
        )

    def _translations_in_slot(self, mid, revision):
        from mover_delivery_translation import prepare_languages

        with self.lock:
            self.translation_job = (mid, revision)
        try:
            while True:
                try:
                    prepare_languages(
                        self.files(mid),
                        revision,
                        self._work(mid),
                        self.cancel,
                        lambda: self._translation_notice(mid, revision),
                    )
                except Exception as exc:
                    log.warning(
                        "Translation preparation failed: %s", type(exc).__name__
                    )
                finally:
                    self._translation_notice(mid, revision)
                with self.lock:
                    if not self.translation_pending or self.cancel.is_set():
                        self.translation_pending.clear()
                        self.translation_job = None
                        break
                    mid, revision = self.translation_pending.popitem()
                    self.translation_job = (mid, revision)
        finally:
            with self.lock:
                self.translation_job = None

    def start_translations(self, mid, revision):
        from mover_delivery_translation import (
            translation_status,
            save_translation_state,
        )

        files = self.files(mid)
        states = translation_status(files, revision)
        if not any(
            value["state"] not in ("ready", "canonical") for value in states.values()
        ):
            return
        with self.lock:
            if self.translation_job:
                self.translation_pending[mid] = revision
                save_translation_state(
                    files,
                    revision,
                    {
                        key: value
                        if value["state"] in ("canonical", "ready")
                        else {"state": "queued"}
                        for key, value in states.items()
                    },
                    files.edits()["token"],
                )
                return
            if self.busy:
                raise HTTPException(
                    409, "Aguarde o processamento atual antes de preparar os idiomas."
                )
            save_translation_state(
                files,
                revision,
                {
                    key: value
                    if value["state"] in ("canonical", "ready")
                    else {"state": "queued"}
                    for key, value in states.items()
                },
                files.edits()["token"],
            )
            self.busy = True
            self.cancel.clear()
            self.translation_job = (mid, revision)

        def worker():
            try:
                with mover.gpu_slot(mover.source_root()):
                    self._translations_in_slot(mid, revision)
            except Exception as exc:
                from mover_delivery_translation import (
                    failure_reason,
                    save_translation_state,
                )

                reason = failure_reason(exc)
                if reason["reason"] == "runtime":
                    reason["reason"] = "gpu_slot"
                log.warning(
                    "Translation slot unavailable: %s %s",
                    reason["reason"],
                    reason.get("detail", ""),
                )
                failed = {
                    key: value
                    if value["state"] in ("ready", "canonical")
                    else {"state": "failed", **reason}
                    for key, value in states.items()
                }
                files = self.files(mid)
                save_translation_state(files, revision, failed, files.edits()["token"])
            finally:
                with self.lock:
                    self.translation_job = None
                    self.translation_pending.clear()
                self.release()
                self._translation_notice(mid, revision)

        self.worker_thread = threading.Thread(
            target=worker, name="mover-translation-job"
        )
        try:
            self.worker_thread.start()
        except BaseException:
            with self.lock:
                self.translation_job = None
            self.release()
            raise

    def _terminal(self, phase, **extra):
        mid = self.bus.state.get("id")
        if mid:
            files = self.files(mid)
            extra["files"] = available_files(files, files.version())
        self.bus.phase(phase, **extra)

    def shutdown(self):
        self.cancel.set()
        rec = self.rec
        if rec:
            rec.stop()
        if self.worker_thread:
            self.worker_thread.join()

    def files(self, mid):
        try:
            return MeetingFiles(self.out_dir, mid)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def path_for(self, mid, kind):
        if kind not in FILE_KINDS:
            raise HTTPException(400, "Identificador inválido.")
        return str(self.files(mid).file(kind))

    def _work(self, mid):
        return Path(tempfile.mkdtemp(prefix=f"{mid}-", dir=self.out_dir))

    def _stage(self, phase, text):
        self.bus.phase(phase)
        self.bus.status(text)

    def _publish(self, mid, rows, source, work):
        turns = read_json(work / "diarization.json", {}).get("activities")
        display_rows = corrected_rows(rows, source, turns)
        lines = turn_lines(display_rows, merge=False)
        quality = asr_quality(source)
        complete = assembly_complete(source, display_rows) and quality["status"] == "ok"
        timed = timestamps_complete(source)
        export = ("\n".join(lines) + "\n").encode("utf-8")
        transcript = self.files(mid).file("transcricao.txt")
        sidecar = self.files(mid).file("transcript.json")
        write_json(
            sidecar,
            {
                "schema_version": 2,
                "source_work": work.name,
                "segments": rows,
                "display_turns": display_rows,
                "original_text": source["transcript_original"],
                "normalized_text": source["transcript_normalized"],
                "audio": source["audio"],
                "normalization": source["normalization"],
                "language_spans": source["language_spans"],
                "text_assembly_complete": complete,
                "asr_text_assembly_complete": source["text_assembly_complete"],
                "timestamp_complete": timed,
                "asr_timestamp_complete": source.get("timestamp_complete", True),
                "text_export_sha256": hashlib.sha256(export).hexdigest(),
                "asr_quality": quality,
            },
        )
        atomic_bytes(transcript, export)
        self.bus.publish(
            {
                "type": "transcript",
                "lines": lines,
                "partial": not complete or not timed,
            }
        )

    def process_audio(self, path, mid, display, lang, work, policy=DEFAULT_POLICY):
        from mover_product_audio import run_audio

        rows, duration = run_audio(
            Path(path),
            work,
            mid,
            self.cancel,
            self._stage,
            lambda rows, source: self._publish(mid, rows, source, work),
            storage=Path(self.out_dir),
            language=self.files(mid).preferences().get("meeting_language", "auto"),
        )
        self.files(mid).set_preferences(
            duration_seconds=duration, recovery_pending=False
        )
        self.finish(mid, rows, lang, display, duration, work, policy)

    def job_file(self, path, display, lang, policy=DEFAULT_POLICY, declared="auto"):
        mid = meeting_id(Path(display).stem)
        self.files(mid).set_preferences(
            meeting_language=declared, content_kind=policy_kind(policy), source=display
        )
        self.bus.phase("decoding", id=mid)
        try:
            with mover.gpu_slot(mover.source_root()):
                self.process_audio(path, mid, display, lang, self._work(mid), policy)
        except BaseException as error:
            from mover_recovery import preserve_failed_upload

            recovery = preserve_failed_upload(path, self.out_dir, type(error).__name__)
            if recovery:
                log.warning("Upload recuperável: %s", recovery)
                receipt = Path(self.out_dir) / "_recovery" / f"{recovery}.json"
                write_json(
                    receipt,
                    {
                        **read_json(receipt),
                        "content_kind": policy_kind(policy),
                        "meeting_language": declared,
                        "original_upload_name": display,
                    },
                )
                self.bus.publish({"type": "upload_recovery", "recovery_id": recovery})
            raise
        else:
            Path(path).unlink(missing_ok=True)

    def job_mic(
        self, device, lang, policy=DEFAULT_POLICY, declared="auto", output=None
    ):
        """Record the microphone and, with `output`, the call heard on it."""
        source = CALL_SOURCE if output else "microfone"
        mid = meeting_id("chamada" if output else "reuniao")
        files = self.files(mid)
        files.set_preferences(
            meeting_language=declared,
            content_kind=policy_kind(policy),
            source=source,
            recovery_pending=True,
        )
        recording = files.file("gravacao.wav")
        if output:
            recorder = CallRecorder(
                device, lambda _: None, self.cfg, str(recording), output
            )
        else:
            recorder = RecordingOnly(device, lambda _: None, self.cfg, str(recording))
        if isinstance(recorder, core.MicRecorder):
            recorder.meter = lambda level, silent: self.bus.publish(
                {
                    "type": "meter",
                    "level": level,
                    "silent": silent,
                    "system": getattr(recorder, "system_state", None),
                }
            )
        self.rec = recorder
        self.bus.phase(
            "recording",
            id=mid,
            device="audio",
            call=bool(output),
            rec_started=datetime.datetime.now().isoformat(timespec="seconds"),
        )
        self.bus.status(
            "Capturando a chamada e o microfone. A transcrição começa depois de parar."
            if output
            else "Gravando áudio. A transcrição começa depois de parar."
        )
        try:
            capture_wav(recorder, self.cancel)
        finally:
            self.rec = None
        if recording.is_file():
            with wave.open(str(recording), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
            files.set_preferences(duration_seconds=duration)
        if self.cancel.is_set():
            raise Cancelled()
        with mover.gpu_slot(mover.source_root()):
            self.process_audio(
                recording, mid, source, lang, self._work(mid), policy
            )

    def stop_mic(self):
        rec = self.rec
        if not rec:
            raise HTTPException(409, "Nenhuma gravação em andamento.")
        self.bus.phase("stopping")
        self.bus.status("Parando e salvando o áudio…")
        rec.stop()

    # ---- transcrição existente (.txt enviado ou do histórico)
    def job_txt(self, mid, lang, fonte, policy=DEFAULT_POLICY):
        transcript = Path(self.path_for(mid, "transcricao.txt")).read_bytes()
        lines = [
            line for line in transcript.decode("utf-8-sig").splitlines() if line.strip()
        ]
        files = self.files(mid)
        self.bus.phase("loaded", id=mid)
        m = LINE_RE.match(lines[-1]) if lines else None
        fallback = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0
        previous = files.original(files.version()) or {}
        old_duration = metadata(previous).get("duracao")
        match = LINE_RE.match(f"[{old_duration}]") if old_duration else None
        if match:
            fallback = int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3])
        dur = files.preferences().get("duration_seconds", fallback)
        saved = read_json(files.file("transcript.json"))
        if saved and saved.get("text_export_sha256") in (
            None,
            hashlib.sha256(transcript).hexdigest(),
        ):
            rows = saved["segments"]
            lines = turn_lines(
                saved.get("display_turns", rows),
                files.edits()["names"],
                merge="display_turns" not in saved,
            )
            partial = not saved.get("text_assembly_complete", True) or not saved.get(
                "timestamp_complete", True
            )
        else:
            rows = mover.import_rows(lines)
            partial = False
            write_json(
                files.file("imported-rows.json"),
                {
                    "schema_version": 1,
                    "segments": rows,
                    "text_export_sha256": hashlib.sha256(transcript).hexdigest(),
                },
            )
        self.bus.publish({"type": "transcript", "lines": lines, "partial": partial})
        with mover.gpu_slot(mover.source_root()):
            self.finish(mid, rows, lang, fonte, dur, self._work(mid), policy)

    # ---- ata
    def finish(self, mid, rows, lang, fonte, dur, work, policy=DEFAULT_POLICY):
        if not rows:
            self.bus.status("Nenhuma fala reconhecida.")
            self.bus.phase("empty")
            return
        saved = read_json(self.files(mid).file("transcript.json")) or {}
        if (
            saved.get("segments") == rows
            and (saved.get("asr_quality") or {}).get("status") == "degenerate"
        ) or rows_quality(rows)["status"] == "degenerate":
            log.warning("Transcrição degenerada: ata bloqueada para %s", mid)
            self.bus.status(DEGENERATE_STATUS)
            self._terminal("error", reason="asr_degenerate", error=DEGENERATE_STATUS)
            return
        ok, msg = (
            product_runtime_status()
            if isinstance(policy, CorrectedMode) and policy.release
            else mover.runtime_status()
        )
        if not ok:
            raise core.LLMError(f"Transcrição salva, mas a ata não foi gerada: {msg}")
        self.bus.phase("ata")
        self.bus.status("O modelo local está lendo a transcrição…", progress=None)
        if isinstance(policy, CorrectedMode):
            from mover_minutes import LANGUAGES, minutes_server
            from mover_minutes_v3 import detailed_corrected, seeded_sampling, serialize
            from mover_representation import CORRECTED, build_evidence, sidecar_paths

            asr = work / "asr.json"
            turns = work / "diarization.json"
            saved_sidecars = False
            if not asr.is_file() and self.files(mid).file("transcript.json").is_file():
                saved_sidecars = True
                saved_path = self.files(mid).file("transcript.json")
                saved = read_json(saved_path)
                if saved["segments"] != rows:
                    raise ValueError(
                        "Os dados salvos não correspondem à transcrição ativa."
                    )
                relative = saved.get("source_work")
                if relative is None:
                    asr, turns = sidecar_paths(saved_path)
                else:
                    if (
                        not isinstance(relative, str)
                        or Path(relative).name != relative
                        or not relative.startswith(mid + "-")
                    ):
                        raise ValueError("Artefato de origem inválido.")
                    original_dir = saved_path.parent / relative
                    asr, turns = (
                        original_dir / "asr.json",
                        original_dir / "diarization.json",
                    )
            original, attribution = None, None
            if saved_sidecars or asr.exists() or turns.exists():
                if asr.parent.is_symlink() or asr.parent.is_junction():
                    raise ValueError("Artefato de origem inválido.")
                original = read_json(
                    asr, schema_versions=(1, "beta-transcription-result-v1")
                )
                diarization = read_json(turns)
                if (
                    not original
                    or not diarization
                    or not isinstance(diarization.get("activities"), list)
                ):
                    raise ValueError("Artefatos de origem incompletos.")
                attribution = diarization["activities"]
            evidence = build_evidence(rows, CORRECTED, asr=original, turns=attribution)
            if policy.release:
                from mover_release_minutes import run

                items, title, report = run(
                    evidence,
                    LANGUAGES.get(lang, lang),
                    work,
                    self.cancel,
                    self.bus.status,
                    policy_kind(policy),
                )
            else:
                with minutes_server(
                    work, self.cancel, policy.policy.temperature
                ) as server:
                    seed = seeded_sampling(server, work)
                    items, title, report = detailed_corrected(
                        server,
                        evidence,
                        LANGUAGES.get(lang, lang),
                        work,
                        self.bus.status,
                        policy.policy,
                        ledger_only=policy.ledger_only,
                    )
                report["sampling_seed"] = seed
            ata = serialize(items, title, report, evidence)
            if policy.release:
                ata.update(
                    minutes_architecture=report["minutes_architecture"],
                    model_runtime=report["model"],
                    coverage={
                        key: report.get(key)
                        for key in (
                            "source_spans",
                            "processed_source_spans",
                            "extraction_status",
                            "overview_status",
                        )
                    },
                    generated_overview=next(
                        (item for item in items if item["category"] == "summary"), None
                    ),
                )
            ata["representation"] = CORRECTED
        else:
            ata = generate_minutes(
                rows, lang, work, self.cancel, self.bus.status, policy
            )
        files = self.files(mid)
        prefs = files.preferences()
        meta = {
            "data": datetime.datetime.now().strftime("%d/%m/%Y %H:%M"),
            "fonte": fonte,
            "duracao": hms(dur),
            "duration_seconds": dur,
            "idioma": lang,
            "content_kind": policy_kind(policy),
            "meeting_language": prefs.get("meeting_language", "auto"),
        }
        revision = files.publish({"meta": meta, **ata})
        files.set_preferences(content_kind=policy_kind(policy), duration_seconds=dur)
        displayed = files.display(revision)
        self.bus.publish(
            {
                "type": "ata",
                "ata": displayed,
                "md": render_minutes(displayed),
                "id": mid,
                "files": available_files(files, revision),
            }
        )
        partial = ata.get("generation_status") == "partial" or displayed.get(
            "transcript_partial"
        )
        self.bus.status(
            "Ata parcial salva. Revise os trechos e as evidências."
            if partial
            else "Arquivos salvos na pasta das atas.",
            progress=1.0,
        )
        self.bus.phase("partial" if partial else "done")
        # Publish the canonical minutes before preparing translations. The caller
        # already owns the GPU slot and each target shares one translation server.
        if self.auto_translate and isinstance(policy, CorrectedMode) and policy.release:
            self._translations_in_slot(mid, revision)

    # ---- histórico
    def history(self):
        result = []
        damaged = 0
        for path in Path(self.out_dir).glob("*_transcricao.txt"):
            if path.is_symlink():
                continue
            mid = path.name.removesuffix("_transcricao.txt")
            try:
                files = self.files(mid)
                revision = files.version()
                data = files.original(revision) or {}
                rows = files.rows()
                if not isinstance(rows, list) or any(
                    not isinstance(row, dict) for row in rows
                ):
                    raise ValueError("Invalid transcript rows.")
                files.edits()
                files.preferences()
                if revision and not data:
                    raise ValueError("Missing minutes revision.")
                meta = metadata(data)
                stat = path.stat()
            except (HTTPException, OSError, ValueError, TypeError, KeyError):
                damaged += 1
                continue
            result.append(
                {
                    "id": mid,
                    "titulo": data.get("titulo"),
                    "data": meta.get("data"),
                    "duracao": meta.get("duracao"),
                    "fonte": meta.get("fonte"),
                    "has_ata": bool(data),
                    "mtime": stat.st_mtime,
                }
            )
        self.damaged_meetings = damaged
        return sorted(result, key=lambda item: item["mtime"], reverse=True)

    def playback_path(self, mid):
        from mover_product_audio import authorized_path

        files = self.files(mid)
        root = Path(self.out_dir).resolve()
        try:
            saved = read_json(files.file("transcript.json"), {})
            relative = Path((saved.get("audio") or {}).get("processing_path") or "")
            work = saved.get("source_work")
            if (
                isinstance(work, str)
                and work.startswith(mid + "-")
                and len(relative.parts) == 2
                and relative.parts[0] == work
                and relative.name == "normalized.wav"
            ):
                try:
                    return authorized_path(root, root / relative, existing=True)
                except (OSError, ValueError):
                    pass  # The work folder is gone; the recording may remain.
            recording = files.file("gravacao.wav")
            if recording.is_file():
                return authorized_path(root, recording, existing=True)
        except (OSError, ValueError):
            return None
        return None

    def meeting(self, mid, revision=None):
        files = self.files(mid)
        transcript = files.file("transcricao.txt")
        if not transcript.is_file():
            raise HTTPException(404, "Reunião não encontrada.")
        revisions = files.revisions()
        if revision and revision not in revisions:
            raise HTTPException(404, "Versão não encontrada.")
        revision = revision or files.version()
        edits = files.edits()
        saved = read_json(files.file("transcript.json"), {})
        rows = saved.get("segments", [])
        # A pasted .txt keeps its speakers in imported-rows.json. Its turns are
        # built from those rows, so each cited excerpt has a line to point at.
        speaker_rows = rows or files.rows()
        labels = participant_labels(speaker_rows, edits["names"])
        if rows:
            turns = turn_groups(
                saved.get("display_turns", rows), merge="display_turns" not in saved
            )
        else:
            turns = imported_turns(speaker_rows)
        lines = (
            turn_lines(turns, labels, merge=False)
            if turns
            else transcript.read_text(encoding="utf-8-sig").splitlines()
        )
        ata = files.display(revision)
        return {
            "id": mid,
            "lines": lines,
            "ata": ata,
            "md": render_minutes(ata) if ata else None,
            "files": available_files(files, revision),
            "revision": revision,
            "revisions": revisions,
            "edit_token": edits["token"],
            "speaker_names": edits["names"],
            "speaker_labels": labels,
            "manual_claims": edits.get("claims", {}).get(revision, {}),
            "original_claims": (files.original(revision) or {}).get(
                "structured_items", []
            ),
            "original_summary": (files.original(revision) or {}).get("resumo", ""),
            "original_title": (files.original(revision) or {}).get("titulo", ""),
            "speakers": sorted(
                {row.get("speaker_id") for row in speaker_rows if row.get("speaker_id")}
            ),
            "manual_actions": edits["actions"].get(revision, {}),
            "manual_added": edits.get("added", {}).get(revision, []),
            "manual_removed": edits.get("removed", {}).get(revision, []),
            "manual_confirmed": edits.get("confirmed", {}).get(revision, []),
            "original_actions": (files.original(revision) or {}).get("acoes", []),
            "content_kind": files.preferences().get(
                "content_kind", metadata(ata or {}).get("content_kind", "auto")
            ),
            "meeting_language": files.preferences().get("meeting_language", "auto"),
            "transcript_partial": not saved.get("text_assembly_complete", True)
            or not saved.get("timestamp_complete", True),
            "source_turns": turns,
            "playback_available": self.playback_path(mid) is not None,
            **self.translation_view(mid, revision),
            **speaker_hints_view(saved),
        }


def policy_kind(policy):
    return (policy.policy if isinstance(policy, CorrectedMode) else policy).content_kind


def available_files(files, revision):
    kinds = [
        kind
        for kind in FILE_KINDS - {"ata.json", "ata.md"}
        if files.file(kind).is_file()
    ]
    if revision and files.original(revision):
        kinds += ["ata.json", "ata.md", "ata.pdf", "ata.docx"]
    return sorted(kinds)


EXPORT_LABELS = {
    "português": (
        "Falantes nas evidências",
        "Campos editados manualmente",
        "Ação",
        "Atribuição incerta",
        {"prazo": "prazo", "tarefa": "tarefa", "responsavel": "responsável"},
    ),
    "English": (
        "Speakers in evidence",
        "Manually edited fields",
        "Action",
        "Uncertain attribution",
        {"prazo": "deadline", "tarefa": "task", "responsavel": "owner"},
    ),
    "中文": (
        "证据中的发言人",
        "手动编辑的字段",
        "行动项",
        "发言人未确认",
        {"prazo": "截止日期", "tarefa": "任务", "responsavel": "负责人"},
    ),
}


def speaker_hints_view(saved):
    """Name suggestions for diarized speakers. They are shown, never saved as names.

    A pasted .txt has no transcript.json: its speakers are already named."""
    hints = speaker_suggestions(saved.get("display_turns") or [])
    return {
        "speaker_suggestions": hints["suggestions"],
        "speaker_suggestion_conflicts": hints["conflicts"],
    }


def render_minutes(ata):
    meta = {"data": "", "fonte": "", "duracao": "", **metadata(ata)}
    lang = meta.get("idioma") or "português"
    evidence_title, edit_title, action_label, uncertain_label, field_labels = (
        EXPORT_LABELS.get(lang, EXPORT_LABELS["português"])
    )
    fallback_title = {"English": "Meeting minutes", "中文": "会议纪要"}.get(
        lang, "Ata de reunião"
    )
    md = core.render_md(
        {**ata, "titulo": ata.get("titulo") or fallback_title}, lang, meta
    )
    if ata.get("publication_status") == "final":
        reviewed = {
            "English": "Final · human reviewed",
            "中文": "定稿 · 已人工审核",
        }.get(lang, "Final · revisada por uma pessoa")
        md = f"**{reviewed}**\n\n" + md
    if ata.get("minutes_architecture") == "mover-e11-d-sequential-unvalidated-v1":
        extension = {
            "English": "Long meeting · unvalidated sequential extraction",
            "中文": "长会议 · 顺序提取尚未验证",
        }.get(lang, "Reunião longa · extração sequencial ainda não validada")
        md = f"**{extension}**\n\n" + md
    entries = {
        **dict.fromkeys(ata.get("uncertain_evidence", []), uncertain_label),
        **ata.get("evidence_participants", {}),
    }
    if entries:
        md += f"\n## {evidence_title}\n" + "".join(
            f"- {identifier} — {name}\n" for identifier, name in entries.items()
        )
    manual_fields = [
        f"- {action_label} {index}: {', '.join(field_labels.get(key, key) for key in action['manual_fields'])}\n"
        for index, action in enumerate(ata.get("acoes", []), 1)
        if action.get("manual_fields")
    ]
    if manual_fields:
        md += f"\n## {edit_title}\n" + "".join(manual_fields)
    return md


# --------------------------------------------------------------------------- API
cfg = core.load_config()
PORT = int(cfg.get("web_port", 8765))
bus = Bus()
runner = Runner(cfg, bus)


@asynccontextmanager
async def lifespan(_api):
    try:
        yield
    finally:
        await asyncio.to_thread(runner.shutdown)


api = FastAPI(
    title="Meeting Assistant", docs_url=None, redoc_url=None, lifespan=lifespan
)
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}


@api.middleware("http")
async def local_only(request: Request, call_next):
    # Host fixo evita DNS rebinding; header próprio em POST força preflight CORS (bloqueia outros sites).
    if request.headers.get("host") not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Host não permitido."}, status_code=403)
    if request.method == "POST" and request.headers.get("x-ma") != "1":
        return JSONResponse({"detail": "Requisição recusada."}, status_code=403)
    return await call_next(request)


def lang_ok(lang):
    if lang not in LABELS:
        raise HTTPException(400, "Idioma da ata inválido.")
    return lang


@api.get("/")
def index():
    return FileResponse(
        os.path.join(WEB_DIR, "index.html"), headers={"Cache-Control": "no-store"}
    )


def product_runtime_status():
    from mover_release_minutes import deployment

    try:
        _, label, record = deployment()
        return (
            (True, f"{label} · llama.cpp b12464 Vulkan")
            if record
            else mover.runtime_status()
        )
    except (OSError, ValueError, KeyError):
        return (
            False,
            "Verifique MOVER_MINUTES_PROFILE (qwen35-9b, qwen35-4b ou legacy-qwen3-4b) e execute o preflight de artefatos.",
        )


@api.get("/api/info")
def info():
    from mover_release_minutes import deployment

    ok, msg = product_runtime_status()
    try:
        profile, model, _ = deployment()
    except (OSError, ValueError, KeyError):
        model = "LLM indisponível"
    else:
        # While a job runs, the model itself fills the card: keep the last answer.
        if not runner.busy or runner.card is None:
            runner.card = mover_gpu.describe(profile)
        usable, card = runner.card
        ok, msg = ok and usable, f"{msg} · {card}" if usable else card
    try:
        devs, default = core.list_input_devices()
        mics = [{"id": i, "name": n} for i, n in devs]
    except Exception as e:
        log.warning("microfones: %s", e)
        mics, default = [], None
    try:
        speakers, default_speaker = list_outputs()
        outputs = [{"id": i, "name": n} for i, n in speakers]
    except Exception as e:
        log.warning("saídas de áudio: %s", e)
        outputs, default_speaker = [], None
    return {
        "llama_cpp": {"ok": ok, "msg": msg},
        "mics": mics,
        "default_mic": default,
        "outputs": outputs,
        "default_output": default_speaker,
        "languages": list(LABELS),
        "ata_language": cfg["ata_language"],
        "llm_model": model,
        "whisper_model": "M02 Large-v3-Turbo",
        "out_dir": runner.out_dir,
        "busy": runner.busy,
        "storage_warning": runner.storage_warning,
        "meeting_language": meeting_language(cfg.get("meeting_language", "auto")),
    }


@api.get("/api/events")
async def events(request: Request):
    loop = asyncio.get_running_loop()
    q, snap = bus.subscribe(loop)

    async def gen():
        try:
            yield f"data: {json.dumps({'type': 'snapshot', 'state': snap}, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            bus.unsubscribe(loop, q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


UPLOAD_IDLE_SECONDS = 30
DISK_RESERVE = 64 * 1024**2


def check_disk_space(path, needed):
    if shutil.disk_usage(path).free < needed + DISK_RESERVE:
        raise HTTPException(507, "Espaço insuficiente para salvar o arquivo.")


async def next_upload_chunk(chunks, cancel):
    task = asyncio.create_task(chunks.__anext__())
    deadline = asyncio.get_running_loop().time() + UPLOAD_IDLE_SECONDS
    try:
        while True:
            if cancel and cancel.is_set():
                raise HTTPException(409, "Upload cancelado.")
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise HTTPException(408, "Upload interrompido por inatividade.")
            done, _ = await asyncio.wait({task}, timeout=min(remaining, 0.25))
            if done:
                return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def upload_directory(root):
    folder = Path(root) / "_uploads"
    if folder.is_symlink() or folder.is_junction():
        raise ValueError("Pasta de upload inválida.")
    return folder


def upload_journal(root, filename, kind, **preferences):
    folder = upload_directory(root)
    folder.mkdir(exist_ok=True)
    identifier = meeting_id("upload")
    receipt = folder / f"{identifier}.json"
    write_json(
        receipt, {"schema_version": 1, "kind": kind, "file": filename, **preferences}
    )
    return receipt


async def save_body(request, dest, limit, *, cancel=None, journal=None):
    dest = Path(dest)
    size = 0
    declared = getattr(request, "headers", {}).get("content-length")
    if declared and (not declared.isdecimal() or int(declared) > limit):
        raise HTTPException(413, "Tamanho de upload inválido.")
    check_disk_space(dest.parent, int(declared or 0))
    if journal:
        temporary = journal.with_suffix(".part")
        stream = temporary.open("xb")
    else:
        fd, temporary = tempfile.mkstemp(
            prefix=".upload-", suffix=".part", dir=dest.parent
        )
        temporary = Path(temporary)
        stream = os.fdopen(fd, "wb")
    try:
        with stream:
            chunks = request.stream().__aiter__()
            while True:
                if cancel and cancel.is_set():
                    raise HTTPException(409, "Upload cancelado.")
                try:
                    chunk = await next_upload_chunk(chunks, cancel)
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    raise HTTPException(
                        408, "Upload interrompido por inatividade."
                    ) from exc
                if cancel and cancel.is_set():
                    raise HTTPException(409, "Upload cancelado.")
                check_disk_space(dest.parent, len(chunk))
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, "Arquivo grande demais.")
                stream.write(chunk)
            if size == 0:
                raise HTTPException(400, "Arquivo vazio.")
            if declared is not None and size != int(declared):
                raise HTTPException(400, "Upload incompleto.")
            stream.flush()
            os.fsync(stream.fileno())
        # Windows rename refuses to replace an existing destination.
        temporary.rename(dest)
    finally:
        temporary.unlink(missing_ok=True)


@api.post("/api/jobs/audio")
async def job_audio(
    request: Request,
    name: str,
    lang: str,
    content_kind: str = "auto",
    representation: str | None = None,
    ledger_only: bool = False,
    declared: str = "auto",
):
    lang_ok(lang)
    meeting_language(declared)
    policy = minutes_policy(
        content_kind,
        detail="detailed",
        representation=representation,
        ledger_only=ledger_only,
    )
    up_dir = upload_directory(runner.out_dir)
    display = os.path.basename(name) or "audio"
    suffix = Path(display).suffix
    if not re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix):
        suffix = ".audio"
    dest = up_dir / (meeting_id("input") + suffix)
    runner.reserve()
    journal = None

    def process():
        try:
            runner.job_file(dest, display, lang, policy, declared)
        finally:
            if not dest.exists():
                journal.unlink(missing_ok=True)

    try:
        journal = upload_journal(
            runner.out_dir,
            dest.name,
            "audio",
            original_upload_name=display,
            content_kind=content_kind,
            meeting_language=declared,
        )
        await save_body(
            request, dest, 4 * 1024**3, cancel=runner.cancel, journal=journal
        )
        runner.start("file", display, process, reserved=True)
    except BaseException:
        if journal and not dest.is_file():
            journal.unlink(missing_ok=True)
        runner.release()
        raise
    return {"ok": True}


@api.post("/api/jobs/txt")
async def job_txt(
    request: Request,
    name: str,
    lang: str,
    content_kind: str = "auto",
    detail: str = "detailed",
    representation: str | None = None,
    ledger_only: bool = False,
    declared: str = "auto",
):
    lang_ok(lang)
    meeting_language(declared)
    policy = minutes_policy(
        content_kind, detail, representation=representation, ledger_only=ledger_only
    )
    display = os.path.basename(name) or "transcricao.txt"
    mid = meeting_id(Path(display).stem)
    runner.reserve()
    journal = None
    try:
        dest = Path(runner.path_for(mid, "transcricao.txt"))
        journal = upload_journal(
            runner.out_dir, dest.name, "text", original_upload_name=display
        )
        await save_body(
            request, dest, 50 * 1024**2, cancel=runner.cancel, journal=journal
        )
        runner.files(mid).set_preferences(
            content_kind=content_kind, meeting_language=declared, source=display
        )
        journal.unlink()
        runner.start(
            "txt", display, runner.job_txt, mid, lang, display, policy, reserved=True
        )
    except BaseException:
        if journal:
            journal.unlink(missing_ok=True)
        runner.release()
        raise
    return {"ok": True}


@api.post("/api/jobs/mic")
async def job_mic(request: Request):
    body = await request.json()
    lang = lang_ok(body.get("lang", cfg["ata_language"]))
    device = body.get("device")
    if type(device) is not int:
        raise HTTPException(400, "Selecione um microfone.")
    try:
        devices, _ = core.list_input_devices()
    except (OSError, ImportError) as exc:
        raise HTTPException(503, "Microfone indisponível neste ambiente.") from exc
    if device not in {identifier for identifier, _ in devices}:
        raise HTTPException(400, "O dispositivo selecionado não está disponível.")
    output = body.get("output")
    if output is not None:
        try:
            speakers, _ = list_outputs()
        except OSError as exc:
            raise HTTPException(503, "Som do computador indisponível.") from exc
        if not speakers or output not in {DEFAULT_OUTPUT, *(key for key, _ in speakers)}:
            raise HTTPException(400, "A saída de áudio selecionada não está disponível.")
    policy = minutes_policy(
        body.get("content_kind", "auto"),
        body.get("detail", "detailed"),
        representation=body.get("representation"),
        ledger_only=body.get("ledger_only", False),
    )
    runner.start(
        "mic",
        CALL_SOURCE if output else "microfone",
        runner.job_mic,
        device,
        lang,
        policy,
        meeting_language(body.get("declared", "auto")),
        output,
    )
    return {"ok": True}


@api.post("/api/jobs/stop")
def job_stop():
    runner.stop_mic()
    return {"ok": True}


@api.post("/api/jobs/cancel")
def job_cancel():
    if not runner.busy:
        raise HTTPException(409, "Nada em andamento.")
    runner.cancel.set()
    bus.status("Cancelando após o trecho atual…")
    return {"ok": True}


@api.post("/api/jobs/regen")
async def job_regen(request: Request):
    body = await request.json()
    mid, lang = body.get("id", ""), lang_ok(body.get("lang", cfg["ata_language"]))
    if not os.path.exists(runner.path_for(mid, "transcricao.txt")):
        raise HTTPException(404, "Transcrição não encontrada.")
    fonte = mid
    try:
        files = runner.files(mid)
        fonte = metadata(files.original(files.version()) or {}).get("fonte") or mid
    except (OSError, ValueError):
        pass
    runner.reserve()
    try:
        files = runner.files(mid)
        edits = files.edits()
        revision = files.version()
        if body.get("revision") != revision or body.get("edit_token") != edits["token"]:
            raise HTTPException(409, "Reabra a reunião antes de regerar.")
        if (
            any(
                edits.get(key, {}).get(revision)
                for key in ("actions", "claims", "added", "removed", "confirmed")
            )
            and body.get("acknowledge_edits") is not True
        ):
            raise HTTPException(
                409,
                "Confirme a nova versão. As correções anteriores serão preservadas.",
            )
        previous = files.original(revision) or {}
        policy = minutes_policy(
            body.get("content_kind", files.preferences().get("content_kind", "auto")),
            body.get("detail", "detailed"),
            body.get("verify_claims", False),
            body.get(
                "representation",
                None
                if previous.get("minutes_architecture") or not previous
                else previous.get("representation"),
            ),
            body.get(
                "ledger_only",
                not previous.get("minutes_architecture")
                and previous.get("overview_status") == "disabled",
            ),
        )
        runner.start(
            "regen", fonte, runner.job_txt, mid, lang, fonte, policy, reserved=True
        )
    except BaseException:
        runner.release()
        raise
    return {"ok": True}


@api.get("/api/history")
def history():
    return runner.history()


@api.get("/api/history/status")
def history_status():
    runner.history()
    return {"damaged": runner.damaged_meetings}


@api.post("/api/meetings/{mid}/restore")
async def restore_revision(mid: str, request: Request):
    body = await request.json()
    with runner.lock:
        if runner.busy:
            raise HTTPException(409, "Aguarde o trabalho em andamento.")
        try:
            runner.files(mid).restore(
                body.get("revision"), body.get("current"), body.get("edit_token")
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
    return runner.meeting(mid)


@api.get("/api/meetings/{mid}")
def meeting(mid: str, revision: str | None = None):
    return runner.meeting(mid, revision)


@api.post("/api/meetings/{mid}/edits")
async def update_edits(mid: str, request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Correções inválidas.")
    with runner.lock:
        if runner.busy and not runner.translation_job:
            raise HTTPException(409, "Aguarde o trabalho em andamento.")
        files = runner.files(mid)
        if not files.file("transcricao.txt").is_file():
            raise HTTPException(404, "Reunião não encontrada.")
        try:
            files.update_edits(
                body.get("revision"),
                body.get("edit_token"),
                body.get("names"),
                body.get("actions"),
                body.get("additions"),
                body.get("removed"),
                body.get("confirmed"),
                body.get("claims"),
            )
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    if runner.auto_translate and files.version():
        try:
            runner.start_translations(mid, files.version())
        except HTTPException:
            # The edit is already durably saved; a later prepare request can fill the cache.
            pass
    return runner.meeting(mid)


@api.post("/api/meetings/{mid}/finalize")
async def finalize_minutes(mid: str, request: Request):
    body = await request.json()
    if (
        not isinstance(body, dict)
        or body.get("confirm_review") is not True
        or body.get("unsaved_changes") is not False
    ):
        raise HTTPException(400, "Confirme a revisão humana da ata.")
    with runner.lock:
        if runner.busy and not runner.translation_job:
            raise HTTPException(409, "Aguarde o trabalho em andamento.")
        try:
            runner.files(mid).finalize(body.get("revision"), body.get("edit_token"))
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
    return runner.meeting(mid)


@api.get("/api/meetings/{mid}/audio")
def meeting_audio(mid: str):
    path = runner.playback_path(mid)
    if path is None:
        raise HTTPException(404, "Áudio salvo indisponível.")
    return FileResponse(path, media_type="audio/wav")


@api.post("/api/meetings/{mid}/reprocess")
async def reprocess_meeting(mid: str, request: Request):
    body = await request.json()
    source = runner.playback_path(mid)
    if source is None:
        raise HTTPException(404, "Áudio salvo indisponível.")
    files = runner.files(mid)
    if (
        body.get("revision") != files.version()
        or body.get("edit_token") != files.edits()["token"]
    ):
        raise HTTPException(409, "Reabra a reunião antes de processar.")
    declared = meeting_language(body.get("declared", "auto"))
    lang = lang_ok(body.get("lang"))
    policy = minutes_policy(body.get("content_kind", "auto"), representation=None)
    label = (
        metadata(files.original(files.version()) or {}).get("fonte") or "Audio salvo"
    )
    new_id = meeting_id("reprocess")

    def run():
        new_files = runner.files(new_id)
        new_files.set_preferences(
            source=label,
            content_kind=policy_kind(policy),
            meeting_language=declared,
            reprocessed_from=mid,
        )
        runner.bus.phase("decoding", id=new_id)
        with mover.gpu_slot(mover.source_root()):
            runner.process_audio(
                source, new_id, label, lang, runner._work(new_id), policy
            )

    runner.start("reprocess", label, run)
    return {"ok": True, "id": new_id}


@api.get("/api/meetings/{mid}/translations")
def translations(mid: str, revision: str):
    if revision not in runner.files(mid).revisions():
        raise HTTPException(404, "Versão não encontrada.")
    return runner.translation_view(mid, revision)


@api.post("/api/meetings/{mid}/prepare-languages")
async def prepare_meeting_languages(mid: str, request: Request):
    body = await request.json()
    files = runner.files(mid)
    revision = body.get("revision")
    if (
        revision not in files.revisions()
        or body.get("edit_token") != files.edits()["token"]
    ):
        raise HTTPException(409, "Reabra a revisão antes de traduzir.")
    runner.start_translations(mid, revision)
    return runner.translation_view(mid, revision)


@api.post("/api/meetings/{mid}/translate")
async def translate_minutes(mid: str, request: Request):
    from mover_delivery_translation import cached

    body = await request.json()
    files = runner.files(mid)
    revision, target = body.get("revision"), lang_ok(body.get("language"))
    if (
        revision not in files.revisions()
        or body.get("edit_token") != files.edits()["token"]
    ):
        raise HTTPException(409, "Reabra a revisão antes de traduzir.")
    if metadata(files.original(revision)).get("idioma") == target:
        return {"ata": files.display(revision), "cached": True}
    output = cached(files, revision, target)
    if output is None:
        raise HTTPException(409, "Idioma ainda não preparado. Use Preparar idiomas.")
    return {"ata": output, "cached": True}


def export_filename(ata, kind):
    meta = metadata(ata)
    title = re.sub(r"[^\w\s.-]+", "", ata.get("titulo") or "Meeting").strip(" .")[:100]
    date = re.sub(r"[^0-9]+", "-", str(meta.get("data") or "")[:10]).strip("-")
    lang = {"português": "pt", "English": "en", "中文": "zh"}.get(
        meta.get("idioma"), "und"
    )
    name = (
        "-".join(part for part in (title, date, lang) if part)
        + "."
        + kind.rsplit(".", 1)[-1]
    )
    return f"attachment; filename*=UTF-8''{quote(name, safe='')}"


@api.get("/api/files/{mid}/{kind}")
def download(
    mid: str,
    kind: str,
    revision: str | None = None,
    translation: str | None = None,
    evidence_appendix: bool = False,
):
    if kind not in FILE_KINDS | {"ata.pdf", "ata.docx"}:
        raise HTTPException(400, "Arquivo inválido.")
    if kind in {"ata.json", "ata.md", "ata.pdf", "ata.docx", "transcricao.txt"}:
        item = runner.meeting(mid, revision)
        if kind in item["files"]:
            if translation and kind.startswith("ata."):
                from mover_delivery_translation import cached

                try:
                    translated = cached(
                        runner.files(mid), item["revision"], translation
                    )
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
                if translated is None:
                    raise HTTPException(409, "Tradução ausente ou desatualizada.")
                item.update(ata=translated, md=render_minutes(translated))
            if kind in {"ata.pdf", "ata.docx"}:
                from mover_delivery_documents import docx_bytes, pdf_bytes

                try:
                    data = (
                        docx_bytes(item["ata"], evidence_appendix)
                        if kind == "ata.docx"
                        else pdf_bytes(item["ata"], runner.out_dir, evidence_appendix)
                    )
                except Exception as exc:
                    raise HTTPException(
                        503, "Exportação indisponível. Verifique o conversor PDF local."
                    ) from exc
                return Response(
                    data,
                    media_type="application/pdf"
                    if kind == "ata.pdf"
                    else "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": export_filename(item["ata"], kind)},
                )
            data = {
                "ata.json": lambda: json.dumps(
                    item["ata"], ensure_ascii=False, indent=2
                ),
                "ata.md": lambda: item["md"],
                "transcricao.txt": lambda: "\n".join(item["lines"]) + "\n",
            }[kind]()
            return Response(
                data,
                media_type="application/json" if kind == "ata.json" else "text/plain",
                headers={
                    "Content-Disposition": export_filename(item["ata"], kind)
                    if kind.startswith("ata.") and item["ata"]
                    else f'attachment; filename="{kind}"'
                },
            )
    elif kind == "transcript.json":
        files = runner.files(mid)
        document = read_json(files.file(kind))
        if document is not None:
            return Response(
                json.dumps(
                    {**document, "speaker_names": files.edits()["names"]},
                    ensure_ascii=False,
                    indent=2,
                ),
                media_type="application/json",
                headers={
                    "Content-Disposition": 'attachment; filename="transcript.json"'
                },
            )
    else:
        path = runner.path_for(mid, kind)
        if os.path.isfile(path):
            return FileResponse(path, filename=kind)
    raise HTTPException(404, "Arquivo não encontrado.")


def recovery_label(value):
    return value if isinstance(value, str) and value.strip() else "Arquivo recuperado"


def retained_audio():
    root = Path(runner.out_dir)
    recovery = root / "_recovery"
    items = {}
    if not recovery.is_symlink() and not recovery.is_junction():
        for receipt in recovery.glob("*.json"):
            if not REVISION.fullmatch(receipt.stem):
                continue
            try:
                doc = read_json(receipt, {})
                filename = doc.get("file")
                if (
                    not isinstance(filename, str)
                    or not filename
                    or Path(filename).name != filename
                ):
                    continue
                path = recovery / filename
                if (
                    path.stem == receipt.stem
                    and path.is_file()
                    and not path.is_symlink()
                    and not path.is_junction()
                    and not doc.get("dismissed")
                ):
                    items[receipt.stem] = (
                        path,
                        recovery_label(doc.get("original_upload_name")),
                        None,
                        doc,
                    )
            except (OSError, ValueError, TypeError):
                continue
    for path in root.glob("*_meeting.json"):
        if path.is_symlink() or path.is_junction():
            continue
        mid = path.name.removesuffix("_meeting.json")
        try:
            files = runner.files(mid)
            recording = files.file("gravacao.wav")
            prefs = files.preferences()
            if (
                prefs.get("recovery_pending")
                and not prefs.get("recovery_dismissed")
                and recording.is_file()
            ):
                label = "Chamada" if prefs.get("source") == CALL_SOURCE else "Microfone"
                items[mid] = (recording, label, mid, prefs)
        except (OSError, ValueError, HTTPException):
            continue
    if not runner.busy:
        items.update(interrupted_uploads(root))
    return items


def interrupted_uploads(root):
    try:
        folder = upload_directory(root)
    except ValueError:
        return {}
    items = {}
    for receipt in folder.glob("upload_*.json"):
        key = receipt.stem
        if not re.fullmatch(r"upload_[a-f0-9]{32}", key):
            continue
        try:
            doc = read_json(receipt, {})
            if doc.get("dismissed") or doc.get("kind") not in ("audio", "text"):
                continue
            name = doc.get("file")
            if not isinstance(name, str) or not name or Path(name).name != name:
                continue
            complete = folder / name
            partial = receipt.with_suffix(".part")
            if (
                doc["kind"] == "audio"
                and re.fullmatch(r"input_[a-f0-9]{32}\.[A-Za-z0-9]{1,10}", name)
                and complete.is_file()
                and not complete.is_symlink()
                and not complete.is_junction()
            ):
                path, resumable = complete, True
            elif (
                partial.is_file()
                and not partial.is_symlink()
                and not partial.is_junction()
            ):
                path, resumable = partial, False
            else:
                continue
            items[key] = (
                path,
                recovery_label(doc.get("original_upload_name")),
                None,
                {**doc, "interrupted": True, "retryable": resumable},
            )
        except (OSError, ValueError, TypeError):
            continue
    return items


def recovery_receipt(root, identifier, preferences):
    folder = (
        upload_directory(root)
        if preferences.get("interrupted")
        else Path(root) / "_recovery"
    )
    return folder / f"{identifier}.json"


@api.get("/api/recovery")
def recovery_list():
    return [
        {
            "id": key,
            "label": label,
            "reprocessed": bool(prefs.get("reprocessed_meetings")),
            "retryable": prefs.get("retryable", True),
        }
        for key, (_, label, _, prefs) in retained_audio().items()
    ]


@api.get("/api/recovery/{identifier}")
def recovery_download(identifier: str):
    item = retained_audio().get(identifier)
    if not item:
        raise HTTPException(404, "Áudio não encontrado.")
    path, label, _, preferences = item
    name = label if preferences.get("interrupted") else "audio-recuperado" + path.suffix
    if not preferences.get("retryable", True):
        name += ".partial"
    return FileResponse(path, filename=name)


@api.post("/api/recovery/{identifier}/dismiss")
def recovery_dismiss(identifier: str):
    with runner.lock:
        if runner.busy:
            raise HTTPException(409, "Aguarde o trabalho em andamento.")
        item = retained_audio().get(identifier)
        if not item:
            raise HTTPException(404, "Áudio não encontrado.")
        _, _, existing, preferences = item
        if existing:
            runner.files(existing).set_preferences(recovery_dismissed=True)
        else:
            receipt = recovery_receipt(runner.out_dir, identifier, preferences)
            write_json(receipt, {**preferences, "dismissed": True})
    return {"ok": True}


@api.post("/api/recovery/{identifier}")
async def recovery_retry(identifier: str, request: Request):
    item = retained_audio().get(identifier)
    if not item:
        raise HTTPException(404, "Áudio não encontrado.")
    path, label, existing, preferences = item
    if not preferences.get("retryable", True):
        raise HTTPException(409, "Upload incompleto. Apenas download está disponível.")
    body = await request.json()
    lang = lang_ok(body.get("lang", cfg["ata_language"]))
    mid = existing or meeting_id("recuperacao")
    files = runner.files(mid)
    prefs = {**preferences, **files.preferences()}
    policy = minutes_policy(
        prefs.get("content_kind", body.get("content_kind", "auto")), representation=None
    )
    declared = meeting_language(
        prefs.get("meeting_language", body.get("declared", "auto"))
    )

    def retry():
        files.set_preferences(
            source=label, content_kind=policy_kind(policy), meeting_language=declared
        )
        bus.phase("decoding", id=mid)
        with mover.gpu_slot(mover.source_root()):
            runner.process_audio(path, mid, label, lang, runner._work(mid), policy)
        files.set_preferences(recovered_from=identifier)
        if not existing:
            receipt = recovery_receipt(runner.out_dir, identifier, preferences)
            write_json(
                receipt,
                {
                    **preferences,
                    "reprocessed_meetings": [
                        *preferences.get("reprocessed_meetings", []),
                        mid,
                    ],
                },
            )

    runner.start("recovery", label, retry)
    return {"ok": True}


@api.post("/api/open-folder")
def open_folder():
    if os.name != "nt":
        raise HTTPException(501, "Só no Windows.")
    os.startfile(runner.out_dir)
    return {"ok": True}


def main():
    url = f"http://127.0.0.1:{PORT}"
    print(f"Meeting Assistant em {url}  (Ctrl+C para sair)")
    if not os.environ.get("MA_NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(api, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
