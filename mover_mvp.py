"""Local MVP bridge to the selected MOVER artifacts. No model acquisition or fallback."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import mover_gpu
from mover_process import windows_worker_job

TARGET = Path(__file__).resolve().parent
SELECTION = "docs/coordination/STAGE03_L04B_SELECTED_CONFIGURATION.json"
VULKAN = "data/temp/stage04/p11/vulkan-manifest.json"
LOCK = "data/temp/stage03/batch/resource-slot.lock"
ASSISTANT = "meeting-minutes-local"
CONTEXT = 8192
RESERVED = 1024
HEADROOM = 64
MAP_TARGET = 2500
MAX_CALLS = 48
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Cancelled(RuntimeError):
    pass


def source_root():
    """MOVER checkout: MOVER_ROOT, then config.json "mover_root", then ../MeetingAssistant.

    A relative path in config.json is resolved from this folder, so the pair of
    checkouts can live on any drive without editing code.
    """
    root = os.environ.get("MOVER_ROOT")
    if not root:
        try:
            config = json.loads((TARGET / "config.json").read_bytes())
        except (OSError, ValueError):
            config = {}
        root = config.get("mover_root") if isinstance(config, dict) else None
    return (TARGET / (root or TARGET.parent / "MeetingAssistant")).resolve()


@lru_cache(maxsize=128)
def file_hash(path, size, mtime):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, item):
    path = (root / item["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path leaves the MOVER repository.")
    info = path.stat()
    if ("bytes" in item and info.st_size != item["bytes"]) or file_hash(
        path, info.st_size, info.st_mtime_ns
    ) != item["sha256"]:
        raise ValueError(f"Artifact integrity mismatch: {item['path']}")
    return path


def selection(root):
    path = verify(
        root,
        {
            "path": SELECTION,
            "sha256": "5fbfdcf9a814530b19956778fd91a388d936b810416e2104617bf8660ab848df",
        },
    )
    return json.loads(path.read_bytes())


def vulkan(root):
    path = verify(
        root,
        {
            "path": VULKAN,
            "sha256": "87817477e6ef45fd9de37f30bf9e57289f051fa30e082d95884085ef45194a49",
        },
    )
    return json.loads(path.read_bytes())


def gpu_uuid(root):
    """The card to use in this computer; the tested one when it is present."""
    tested = vulkan(root)["gpu_identity"]["uuid"]
    card = mover_gpu.select(tested)
    return card.uuid if card else tested


def runtime_status():
    try:
        root = source_root()
        manifest = vulkan(root)
        if (
            not (root / manifest["server"]).is_file()
            or not (root / manifest["model"]["path"]).is_file()
        ):
            return False, "O binário Vulkan ou o GGUF fixado está ausente."
        return True, "llama.cpp b9000 Vulkan configurado; inicializa ao gerar ata."
    except (OSError, ValueError) as error:
        return False, f"Configuração local indisponível: {error}"


@contextmanager
def gpu_slot(root):
    path = root / LOCK
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError("O slot compartilhado de GPU está ocupado.") from exc
    try:
        with stream:
            stream.write(f"Leonardo MVP PID {os.getpid()}\n")
        yield
    finally:
        path.unlink()


def gpu_snapshot(uuid):
    try:
        row = subprocess.check_output(
            [
                "nvidia-smi",
                "--id",
                uuid,
                "--query-gpu=memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=5,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=HIDDEN,
        ).strip()
        used, free = (int(value.strip()) for value in row.split(","))
        return {"used_mib": used, "free_mib": free}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def host_free():
    if os.name != "nt":
        return None
    import ctypes

    data = (ctypes.c_ulonglong * 8)()
    data[0] = ctypes.sizeof(data)
    return (
        data[2]
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data))
        else None
    )


class Supervisor:
    def __init__(self, work, cancel, gpu_uuid):
        self.work = work
        self.cancel = cancel
        self.gpu_uuid = gpu_uuid

    @contextmanager
    def process(
        self,
        stage,
        args,
        *,
        cwd,
        minimum_free=0,
        interactive=False,
        monitor_resources=False,
    ):
        if self.cancel.is_set():
            raise Cancelled()
        monitor = bool(minimum_free or monitor_resources)
        before = gpu_snapshot(self.gpu_uuid) if monitor else None
        available = host_free() if monitor else None
        if minimum_free:
            problem = None
            if before is None:
                problem = mover_gpu.NO_CARD
            elif before["free_mib"] * 2**20 < minimum_free:
                problem = (
                    f"A placa tem {before['free_mib']} MiB livres e precisa de "
                    f"{minimum_free // 2**20} MiB. Feche outros programas."
                )
            elif available is None or available < 8 * 2**30:
                problem = (
                    "É preciso ter 8 GB de memória RAM livre. Feche outros programas."
                )
            elif shutil.disk_usage(self.work).free < 5 * 2**30:
                problem = "É preciso ter 5 GB livres no disco."
            if problem:
                raise mover_gpu.ResourceError(problem)
        started = time.monotonic()
        flag = threading.Event()
        samples = [before] if before else []
        host_samples = [available] if available is not None else []
        log = self.work / f"{stage}.log"
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "PYTHONUTF8": "1",
        }
        outcome = "failed"
        cleanup = False
        with windows_worker_job() as attach, log.open("xb") as stream:
            proc = subprocess.Popen(
                list(map(str, args)),
                cwd=cwd,
                env=env,
                stdin=subprocess.PIPE if interactive else subprocess.DEVNULL,
                stdout=subprocess.PIPE if interactive else stream,
                stderr=subprocess.STDOUT,
                creationflags=HIDDEN,
            )

            try:
                if attach is not None:
                    attach(proc)
            except OSError:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=10)
                raise

            def sample():
                while not flag.wait(1):
                    if monitor:
                        gpu = gpu_snapshot(self.gpu_uuid)
                        if gpu is not None:
                            samples.append(gpu)
                        ram = host_free()
                        if ram is not None:
                            host_samples.append(ram)

            thread = threading.Thread(target=sample, daemon=True)
            thread.start()
            try:
                yield proc, log
                outcome = "completed"
            finally:
                try:
                    if proc.poll() is None:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=10,
                                creationflags=HIDDEN,
                                check=False,
                            )
                        if proc.poll() is None:
                            proc.kill()
                        proc.wait(timeout=10)
                    cleanup = proc.poll() is not None
                finally:
                    flag.set()
                    thread.join(timeout=7)
                    after = gpu_snapshot(self.gpu_uuid) if monitor else None
                    metric = {
                        "stage": stage,
                        "outcome": outcome,
                        "wall_seconds": time.monotonic() - started,
                        "exit_code": proc.poll(),
                        "root_process_exited": cleanup,
                        "gpu_before": before,
                        "gpu_after": after,
                        "sampled_peak_device_used_mib": max(
                            (s["used_mib"] for s in samples), default=None
                        ),
                        "min_sampled_host_available_bytes": min(
                            host_samples, default=None
                        ),
                        "gpu_scope": "device-wide; process VRAM unavailable",
                    }
                    with (self.work / "telemetry.jsonl").open(
                        "a", encoding="utf-8"
                    ) as out:
                        out.write(json.dumps(metric) + "\n")

    def run(
        self, stage, args, *, cwd, minimum_free=0, timeout=1800, monitor_resources=False
    ):
        with self.process(
            stage,
            args,
            cwd=cwd,
            minimum_free=minimum_free,
            monitor_resources=monitor_resources,
        ) as (
            proc,
            log,
        ):
            deadline = time.monotonic() + timeout
            while proc.poll() is None:
                if self.cancel.wait(0.15):
                    raise Cancelled()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{stage}: tempo limite excedido.")
            if proc.returncode:
                raise RuntimeError(
                    f"{stage} falhou (código {proc.returncode}). Consulte {log.name}."
                )


def annotate(unit, turns):
    start, end = unit.get("start_seconds"), unit.get("end_seconds")
    if (
        not isinstance(start, (int, float))
        or not isinstance(end, (int, float))
        or not (0 <= start < end < math.inf)
    ):
        return {**unit, "speaker_id": None, "speaker_state": "no_timestamp"}
    overlapping = [t for t in turns if t["start_s"] < end and t["end_s"] > start]
    names = {t["speaker_id"] for t in overlapping}
    if len(names) != 1:
        return {
            **unit,
            "speaker_id": None,
            "speaker_state": "overlap_or_transition" if names else "unassigned",
        }
    cursor = start
    for turn in sorted(overlapping, key=lambda t: t["start_s"]):
        if turn["start_s"] > cursor:
            break
        cursor = max(cursor, turn["end_s"])
        if cursor >= end:
            return {
                **unit,
                "speaker_id": overlapping[0]["speaker_id"],
                "speaker_state": "assigned",
            }
    return {**unit, "speaker_id": None, "speaker_state": "partial_coverage"}


def transcript_rows(result, turns=()):
    rows = []
    for segment in result["segments"]:
        row = annotate(segment, turns)
        row["words"] = [annotate(word, turns) for word in segment["words"]]
        rows.append(row)
    rows.extend(
        {
            "segment_id": f"unassignable-{i:04d}",
            "text": item["text"],
            "start_seconds": None,
            "end_seconds": None,
            "language_code": None,
            "speaker_id": None,
            "speaker_state": "no_timestamp",
            "words": [],
        }
        for i, item in enumerate(result["unassignable_content"], 1)
    )
    return rows


def run_audio(source, work, mid, cancel, stage, publish):
    root = source_root()
    binding = selection(root)
    device = gpu_uuid(root)
    supervisor = Supervisor(work, cancel, device)
    tx = binding["transcription"]
    worker_python = verify(root, tx["runtime"])
    asr = work / "asr.json"
    pcm = work / "normalized.wav"
    worker = TARGET / "mover_worker.py"

    def worker_args(kind, incoming, outgoing, extra):
        return [
            worker_python,
            "-B",
            worker,
            root,
            TARGET,
            kind,
            incoming,
            outgoing,
            extra,
        ]

    for item in [tx["model"], *tx["model_support"], *tx["runtime_artifacts"]]:
        verify(root, item)
    stage("transcribing", "M02 CUDA · W04 trilingue experimental")
    supervisor.run(
        "whisper",
        worker_args("transcribe", source, asr, mid),
        cwd=TARGET,
        minimum_free=2 * 2**30,
    )
    result = json.loads(asr.read_bytes())
    processing = TARGET / result["audio"]["processing_path"]
    if processing != pcm:
        shutil.copyfile(processing, pcm)
    if (
        file_hash(pcm, pcm.stat().st_size, pcm.stat().st_mtime_ns)
        != result["audio"]["processing_sha256"]
    ):
        raise ValueError("A trilha PCM mudou entre os estágios.")
    result["audio"]["processing_path"] = pcm.relative_to(TARGET).as_posix()
    publish(transcript_rows(result), result)

    stage("diarizing", "Nemotron Vulkan · identificando falantes anônimos")
    for item in [
        *binding["diarization"]["runtime_artifacts"],
        *binding["diarization"]["model_artifacts"],
    ]:
        verify(root, item)
    raw = work / "speakers.rttm"
    command = [arg.format(pcm=pcm, rttm=raw) for arg in binding["runtime"]["arguments"]]
    command[0] = root / command[0]
    command[4] = root / command[4]
    supervisor.run("nemotron", command, cwd=command[0].parent, minimum_free=2 * 2**30)
    parsed = work / "diarization.json"
    supervisor.run(
        "parse-rttm",
        worker_args(
            "parse", raw, parsed, str(result["audio"]["processing_duration_seconds"])
        ),
        cwd=TARGET,
        timeout=45,
    )
    turns = json.loads(parsed.read_bytes())["activities"]
    rows = transcript_rows(result, turns)
    publish(rows, result)
    return rows, result["audio"]["processing_duration_seconds"]


# Speaker labels in an imported transcript. A pattern counts only when it starts
# at least half of the lines, so an occasional "Nota: ..." is never a speaker.
LABELS = (
    # This app's own export: "[00:01:02] [pt] [Ana] text".
    re.compile(
        r"^\[(?:\d+:\d{2}:\d{2}|--:--:--)\]\s*\[[^\]]*\]\s*\[(?P<name>[^\]]*)\]\s*(?P<text>.*)$"
    ),
    # Brazilian parliamentary notes: "O SR. NOME (Partido - UF) - text".
    re.compile(
        r"^(?:O|A)\s+SRA?\.\s+(?P<name>[^\-–—(]+?)\s*(?:\((?P<extra>[^)]*)\))?\s*[-–—]\s*(?P<text>\S.*)$"
    ),
    # "Name: text", with a short name and no sentence punctuation.
    re.compile(
        r"^(?:\[\d+:\d{2}:\d{2}\]\s*)?(?P<name>[^\W\d_][^:.!?\[\]]{0,39}?)\s*:\s+(?P<text>\S.*)$"
    ),
)
LOWER_PARTICLES = {"da", "das", "de", "do", "dos", "e", "von", "van", "del"}
ABBREVIATIONS = {
    "sr", "sra", "srta", "dr", "dra", "prof", "profa", "dep", "sen", "exmo",
    "exma", "mr", "mrs", "ms", "st", "art", "nº", "n", "p", "pág", "etc", "vs",
}
SPLIT_ABOVE = 400


def speaker_name(match):
    name = " ".join(match["name"].split())
    if not name or name.startswith("?"):
        return None
    if name.isupper():
        name = " ".join(
            word.lower() if word.lower() in LOWER_PARTICLES and index else word.capitalize()
            for index, word in enumerate(name.split())
        )
    extra = (match.groupdict().get("extra") or "").split(".")[0].strip()
    if extra and not any(char.isdigit() for char in extra):
        name = f"{name} ({extra})"
    if len(name.split()) > 8:
        return None
    return name


def sentences(text):
    """Split a long paragraph after sentence punctuation, keeping abbreviations."""
    if len(text) <= SPLIT_ABOVE:
        return [text]
    pieces, start = [], 0
    for match in re.finditer(r"[.!?…]+[\"”')]*\s+", text):
        head = text[start : match.start()].split()
        word = head[-1].lower().rstrip(".") if head else ""
        following = text[match.end() : match.end() + 1]
        if word in ABBREVIATIONS or len(word) == 1 or not following:
            continue
        if not (following.isupper() or following.isdigit() or following in "\"“'(¿¡"):
            continue
        pieces.append(text[start : match.end()].strip())
        start = match.end()
    pieces.append(text[start:].strip())
    return [piece for piece in pieces if piece]


def import_rows(lines):
    """Rows for a pasted transcript, with speakers when the text names them."""
    lines = [line for line in lines if line.strip()]
    pattern = next(
        (
            label
            for label in LABELS
            if len(lines) >= 2
            and 2 * sum(bool(label.match(line.strip())) for line in lines) >= len(lines)
        ),
        None,
    )
    rows, speaker = [], None
    for line in lines:
        line = line.strip()
        match = pattern.match(line) if pattern else None
        prefix, body = "", line
        if match:
            speaker = speaker_name(match)
            prefix, body = line[: match.start("text")], match["text"]
        pieces = sentences(body)
        pieces[0] = prefix + pieces[0]
        for piece in pieces:
            rows.append(
                {
                    "segment_id": f"import-{len(rows) + 1:06d}",
                    "text": piece,
                    "speaker_id": speaker,
                    "speaker_state": "assigned" if speaker else "no_timestamp",
                }
            )
    return rows


@contextmanager
def provisional_transcriber(work, cancel, configuration):
    from base64 import b64encode

    root = source_root()
    binding = selection(root)["transcription"]
    for item in [
        binding["model"],
        *binding["model_support"],
        *binding["runtime_artifacts"],
    ]:
        verify(root, item)
    setup = {
        **configuration,
        "whisper_model": str(root / "models/whisper-large-v3-turbo"),
        "device": "cuda",
        "compute_type_gpu": "int8_float16",
        "languages": ["pt", "en", "zh"],
    }
    config_path = work / "live-config.json"
    config_path.write_text(json.dumps(setup), encoding="utf-8")
    supervisor = Supervisor(work, cancel, gpu_uuid(root))
    args = [
        verify(root, binding["runtime"]),
        "-B",
        TARGET / "mover_worker.py",
        root,
        TARGET,
        "live",
        config_path,
        work / "unused.json",
        "-",
    ]
    with supervisor.process(
        "provisional-whisper",
        args,
        cwd=TARGET,
        minimum_free=2 * 2**30,
        interactive=True,
    ) as (process, _):

        def readline():
            ready = threading.Event()
            result = []

            def read():
                try:
                    result.append(process.stdout.readline())
                finally:
                    ready.set()

            threading.Thread(target=read, daemon=True).start()
            deadline = time.monotonic() + 90
            while not ready.wait(0.15):
                if cancel.is_set():
                    raise Cancelled()
                if time.monotonic() >= deadline:
                    raise TimeoutError("Whisper provisório excedeu o prazo.")
            if not result or not result[0]:
                raise RuntimeError(
                    "Whisper provisório falhou. Consulte provisional-whisper.log."
                )
            return json.loads(result[0])

        if readline() != {"ready": True}:
            raise RuntimeError("Whisper provisório não confirmou a inicialização.")

        def decode(audio, offset):
            payload = {
                "samples": b64encode(audio.astype("<f4").tobytes()).decode(),
                "offset": offset,
            }
            process.stdin.write((json.dumps(payload) + "\n").encode())
            process.stdin.flush()
            return readline()

        yield decode
