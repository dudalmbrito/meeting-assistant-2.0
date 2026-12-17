"""Application-only audio normalization, duration checks and recovery."""

import json
import math
import uuid
import wave
from pathlib import Path
from types import FunctionType

import mover_mvp as legacy

FFMPEG = "tools/ffmpeg/ffmpeg-9.0.2-essentials_build/bin"


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def validate_duration(stream, container, decoded):
    codec = stream.get("codec_name", "")
    raw_rate = number(stream.get("sample_rate")) or 16000
    declared = number(stream.get("duration"))
    media_duration = number(container.get("duration"))
    slack = (
        max(0.25, 4096 / raw_rate)
        if codec in {"mp3", "aac", "opus", "vorbis"}
        else 0.05
    )
    if not number(decoded):
        raise ValueError("Decoded audio is empty.")
    if declared is not None and abs(declared - decoded) > slack:
        raise ValueError(
            "Decoded duration differs from declared audio stream duration."
        )
    # A container can include other streams. Its duration is recorded separately.
    return {
        "codec": codec,
        "audio_stream_duration_seconds": declared,
        "container_duration_seconds": media_duration,
        "decoded_audio_duration_seconds": decoded,
        "duration_tolerance_seconds": slack,
        "duration_basis": "audio_stream_and_strict_decode"
        if declared
        else "strict_decode_only",
    }


def transcription_timeout(seconds):
    if not number(seconds):
        raise ValueError("Audio duration is unavailable.")
    # The observed full AMI ASR pass was about 0.38x audio duration.
    return max(1800, math.ceil(180 + 1.5 * seconds))


def preserve_failed_upload(path, output, outcome):
    source = Path(path)
    if not source.exists():
        return None
    root = Path(output) / "_recovery"
    if (
        root.is_symlink()
        or root.is_junction()
        or source.is_symlink()
        or source.is_junction()
    ):
        raise ValueError("Cannot retain an upload through a reparse point.")
    root.mkdir(exist_ok=True)
    name = uuid.uuid4().hex
    target = root / f"{name}{source.suffix.lower()}"
    source.replace(target)
    (root / f"{name}.json").write_text(
        json.dumps(
            {
                "file": target.name,
                "original_upload_name": source.name,
                "outcome": outcome,
            }
        ),
        encoding="utf-8",
    )
    return name


def run_audio(source, work, mid, cancel, stage, publish):
    root = legacy.source_root()
    supervisor = legacy.Supervisor(
        work, cancel, legacy.vulkan(root)["gpu_identity"]["uuid"]
    )
    commands = root / FFMPEG
    stage("decoding", "Validando e normalizando áudio")
    supervisor.run(
        "audio-probe",
        [
            commands / "ffprobe.exe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            source,
        ],
        cwd=legacy.TARGET,
        timeout=120,
    )
    probe = json.loads((work / "audio-probe.log").read_bytes())
    if len(probe.get("streams", [])) != 1:
        raise ValueError("Exactly one selected audio stream is required.")
    stream = probe["streams"][0]
    metadata = probe.get("format", {})
    predicted = number(stream.get("duration")) or number(metadata.get("duration"))
    prepared = work / "normalized-input.wav"
    timeout = transcription_timeout(predicted) if predicted else 3600
    supervisor.run(
        "audio-decode",
        [
            commands / "ffmpeg.exe",
            "-nostdin",
            "-n",
            "-v",
            "error",
            "-xerror",
            "-err_detect",
            "explode",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            prepared,
        ],
        cwd=legacy.TARGET,
        timeout=timeout,
    )
    with wave.open(str(prepared), "rb") as pcm:
        frames = pcm.getnframes()
        if (
            pcm.getnchannels() != 1
            or pcm.getframerate() != 16000
            or pcm.getsampwidth() != 2
        ):
            raise ValueError("Normalized PCM format differs from the frozen input.")
        if prepared.stat().st_size < frames * 2:
            raise ValueError("Normalized PCM is truncated.")
    decoded = frames / 16000
    provenance = validate_duration(stream, metadata, decoded)
    source_stat = source.stat()
    source_digest = legacy.file_hash(
        source, source_stat.st_size, source_stat.st_mtime_ns
    )
    provenance.update(
        source_filename=source.name,
        source_sha256=source_digest,
        frames=frames,
        transcription_timeout_seconds=transcription_timeout(decoded),
    )
    (work / "ingestion-v2.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    class DurationSupervisor(legacy.Supervisor):
        def run(self, stage_name, args, **options):
            if stage_name == "whisper":
                options["timeout"] = transcription_timeout(decoded)
            return super().run(stage_name, args, **options)

    scope = {**vars(legacy), "Supervisor": DurationSupervisor}
    execute = FunctionType(legacy.run_audio.__code__, scope)

    def publish_with_provenance(rows, result):
        result["audio"].update(
            source_filename=source.name,
            source_sha256=source_digest,
            ingestion_v2=provenance,
        )
        publish(rows, result)

    try:
        return execute(prepared, work, mid, cancel, stage, publish_with_provenance)
    finally:
        if prepared.is_file():
            prepared.unlink()
