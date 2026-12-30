"""Product-only audio runner with a private storage boundary."""

import json
import shutil
from pathlib import Path
from types import FunctionType, SimpleNamespace

import mover_audio_v2 as normalization
from mover_mvp import (
    TARGET,
    Supervisor,
    file_hash,
    selection,
    source_root,
    transcript_rows,
    verify,
    vulkan,
)


def authorized_path(root, path, *, existing=False):
    root, path = Path(root), Path(path)
    resolved_root = root.resolve(strict=True)
    if not path.is_absolute() or ".." in path.parts or not path.is_relative_to(root):
        raise ValueError("Audio path must stay inside its authorized storage root.")
    for node in (path, *path.parents):
        if node.is_symlink() or node.is_junction():
            raise ValueError("Audio path traverses a reparse point.")
    resolved = path.resolve(strict=existing)
    if not resolved.is_relative_to(resolved_root) or resolved == resolved_root:
        raise ValueError("Audio path resolved outside its authorized storage root.")
    if existing and not resolved.is_file():
        raise ValueError("Audio input is not a regular file.")
    return resolved


def run_audio(source, work, mid, cancel, stage, publish, *, storage, language="auto"):
    storage = Path(storage)
    source = authorized_path(storage, source, existing=True)
    work = authorized_path(storage, work)
    if not work.is_dir():
        raise ValueError("Audio work directory must already exist.")
    for name in (
        "normalized-input.wav",
        "normalized.wav",
        "asr.json",
        "diarization.json",
        "speakers.rttm",
        "audio-probe.log",
        "audio-decode.log",
        "ingestion-v2.json",
    ):
        if authorized_path(work, work / name).exists():
            raise ValueError(
                "Audio work directory already contains processing artifacts."
            )

    legacy = SimpleNamespace(
        **{
            **globals(),
            **vars(normalization.legacy),
            "_storage": storage,
            "_language": language,
            "run_audio": _downstream,
        }
    )
    scope = {**vars(normalization), "legacy": legacy}
    return FunctionType(normalization.run_audio.__code__, scope)(
        source, work, mid, cancel, stage, publish
    )


def _downstream(source, work, mid, cancel, stage, publish):
    contract = json.loads((work / "ingestion-v2.json").read_bytes())
    return transcribe_prepared(
        source,
        work,
        mid,
        cancel,
        stage,
        publish,
        globals()["_storage"],
        contract["transcription_timeout_seconds"],
        **(
            {"language": globals()["_language"]}
            if globals()["_language"] != "auto"
            else {}
        ),
    )


def transcribe_prepared(
    source, work, mid, cancel, stage, publish, storage, timeout, *, language="auto"
):
    root = source_root()
    binding = selection(root)
    device = vulkan(root)["gpu_identity"]["uuid"]
    supervisor = Supervisor(work, cancel, device)
    tx = binding["transcription"]
    worker_python = verify(root, tx["runtime"])
    asr = work / "asr.json"
    pcm = work / "normalized.wav"
    worker = TARGET / "mover_worker.py"
    product_worker = TARGET / "mover_product_worker.py"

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
    stage(
        "transcribing",
        "M02 CUDA · W04 multilíngue"
        if language == "auto"
        else f"M02 CUDA · idioma explícito {language}",
    )
    supervisor.run(
        "whisper",
        [
            worker_python,
            "-B",
            product_worker,
            root,
            storage,
            "transcribe",
            source,
            asr,
            mid,
            "--language",
            language,
        ],
        timeout=timeout,
        cwd=TARGET,
        minimum_free=2 * 2**30,
    )
    result = json.loads(asr.read_bytes())
    processing = authorized_path(
        work, storage / result["audio"]["processing_path"], existing=True
    )
    if processing != pcm:
        shutil.copyfile(processing, pcm)
    if (
        file_hash(pcm, pcm.stat().st_size, pcm.stat().st_mtime_ns)
        != result["audio"]["processing_sha256"]
    ):
        raise ValueError("A trilha PCM mudou entre os estágios.")
    result["audio"]["processing_path"] = pcm.relative_to(storage).as_posix()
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
