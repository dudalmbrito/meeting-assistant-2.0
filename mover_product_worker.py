"""Stage 11 worker with explicit private audio roots and a model-free preparation mode."""

import argparse
import json
import os
import sys
from pathlib import Path

from mover_asr_quality import RobustDecoding, assess, better
from mover_product_audio import authorized_path


def transcribe_with_quality_gate(
    pipeline_class, settings, source, prepared_path, meeting_id, language
):
    """Run the pinned profile; if its text is degenerate, decode again with the
    anti-loop options on the same loaded model and keep the better result."""
    pipeline = pipeline_class(settings=settings)

    def run(engine):
        return engine.transcribe(
            source,
            prepared_path=prepared_path,
            meeting_id=meeting_id,
            language=language,
        ).model_dump(mode="json")

    first = run(pipeline)
    first_quality = assess(first)
    record = {"first_pass": first_quality, "second_pass": None, "selected": "first"}
    chosen, quality = first, first_quality
    if first_quality["status"] != "ok":
        robust = RobustDecoding(pipeline._get_backend())
        second = run(pipeline_class(settings=settings, backend=robust))
        for call in second.get("decoder_calls") or []:
            call.setdefault("effective_arguments", {}).update(
                robust.applied, input_gain=robust.gains
            )
        second_quality = assess(second)
        record["second_pass"] = {
            **second_quality,
            "decoder_overrides": robust.applied,
            "input_gain": robust.gains,
        }
        if better(second_quality, first_quality):
            chosen, quality = second, second_quality
            record["selected"] = "second"
            second["asr_seconds_first_pass"] = (first.get("timings") or {}).get(
                "transcription_seconds"
            )
    chosen["asr_quality"] = {**quality, "passes": record}
    if quality["status"] == "degenerate":
        chosen["execution_status"] = "partial"
        chosen.setdefault("warnings", []).append(
            {
                "code": "degenerate_transcript",
                "message": "Whisper output is a repetition loop even after the "
                "robust second pass; minutes must not be generated.",
            }
        )
    elif quality["status"] == "suspect":
        chosen.setdefault("warnings", []).append(
            {
                "code": "suspected_repetition_windows",
                "message": "Part of the Whisper output repeats one phrase.",
            }
        )
    return chosen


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

            result = transcribe_with_quality_gate(
                BetaTranscriptionPipeline,
                settings,
                source,
                prepared_path,
                args.meeting_id,
                {"auto": None, "pt": "pt-BR", "en": "en", "zh": "zh-CN"}[
                    args.language
                ],
            )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False)


if __name__ == "__main__":
    main()
