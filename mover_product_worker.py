"""Stage 11 worker with explicit private audio roots and a model-free preparation mode."""

import argparse
import json
import os
import sys
from pathlib import Path

from mover_product_audio import authorized_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research_root", type=Path)
    parser.add_argument("storage_root", type=Path)
    parser.add_argument("stage", choices=("prepare", "transcribe"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("meeting_id")
    parser.add_argument(
        "--language", choices=("auto", "pt", "en", "zh"), default="auto"
    )
    args = parser.parse_args()
    storage = args.storage_root
    source = authorized_path(storage, args.source, existing=True)
    output = authorized_path(storage, args.output)
    storage = storage.resolve(strict=True)
    work = output.parent
    if output.exists() or source == output:
        raise ValueError("Worker output must be a new file.")
    prepared_path = authorized_path(work, work / "normalized.wav")
    ffmpeg = args.research_root / "tools/ffmpeg/ffmpeg-9.0.2-essentials_build/bin"
    sys.path.insert(0, str(args.research_root))
    os.environ["PATH"] = str(ffmpeg) + os.pathsep + os.environ.get("PATH", "")
    from app.config.settings import Settings
    from app.services.audio.preparation import AudioPreparationService

    settings = Settings(
        _env_file=None,
        root_dir=storage,
        data_dir=work,
        device="cuda",
        whisper_revision="0c94664816ec82be77b20e824c8e8675995b0029",
        whisper_model_dir=args.research_root / "models/whisper-large-v3-turbo",
        whisper_compute_type="int8_float16",
        transcription_profile="trilingual_w04_experimental"
        if args.language == "auto"
        else "monolingual",
        ffmpeg_dir=args.research_root
        / "tools/ffmpeg/ffmpeg-9.0.2-essentials_build/bin",
    )

    if args.stage == "prepare":
        prepared = AudioPreparationService(settings).prepare(source, prepared_path)
        result = {
            "processing_path": prepared.processing_path.relative_to(storage).as_posix(),
            "processing_sha256": prepared.processing_sha256,
            "processing_duration_seconds": prepared.duration_seconds,
        }
    else:
        dlls = args.research_root / ".venv/Lib/site-packages/torch/lib"
        os.environ["PATH"] = str(dlls) + os.pathsep + os.environ.get("PATH", "")
        with os.add_dll_directory(dlls):
            from app.services.transcription.pipeline import BetaTranscriptionPipeline

            result = (
                BetaTranscriptionPipeline(settings=settings)
                .transcribe(
                    source,
                    prepared_path=prepared_path,
                    meeting_id=args.meeting_id,
                    language={"auto": None, "pt": "pt-BR", "en": "en", "zh": "zh-CN"}[
                        args.language
                    ],
                )
                .model_dump(mode="json")
            )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False)


if __name__ == "__main__":
    main()
