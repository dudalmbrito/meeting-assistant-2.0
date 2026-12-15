"""Isolated worker for the existing MOVER ASR and RTTM parser."""

import argparse
from dataclasses import asdict
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("target_root", type=Path)
    parser.add_argument("stage", choices=("transcribe", "parse", "live"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("extra")
    args = parser.parse_args()
    if args.stage == "live":
        from base64 import b64decode

        import numpy as np
        import app as leonardo

        dlls = args.source_root / ".venv/Lib/site-packages/torch/lib"
        os.environ["PATH"] = str(dlls) + os.pathsep + os.environ.get("PATH", "")
        with os.add_dll_directory(dlls):
            decoder = leonardo.Transcriber(
                json.loads(args.source.read_bytes()), lambda *_: None
            )
            print(json.dumps({"ready": True}), flush=True)
            for line in sys.stdin:
                item = json.loads(line)
                audio = np.frombuffer(b64decode(item["samples"]), dtype="<f4")
                print(
                    json.dumps(
                        [
                            seg.line()
                            for seg in decoder.transcribe_chunk(audio, item["offset"])
                        ]
                    ),
                    flush=True,
                )
        return
    sys.path.insert(0, str(args.source_root))
    if args.stage == "transcribe":
        dlls = args.source_root / ".venv/Lib/site-packages/torch/lib"
        os.environ["PATH"] = str(dlls) + os.pathsep + os.environ.get("PATH", "")
        with os.add_dll_directory(dlls):
            from app.config.settings import Settings
            from app.services.transcription.pipeline import BetaTranscriptionPipeline

            settings = Settings(
                _env_file=None,
                root_dir=args.target_root,
                data_dir=args.output.parent,
                device="cuda",
                whisper_revision="0c94664816ec82be77b20e824c8e8675995b0029",
                whisper_model_dir=args.source_root / "models/whisper-large-v3-turbo",
                whisper_compute_type="int8_float16",
                transcription_profile="trilingual_w04_experimental",
                ffmpeg_dir=args.source_root
                / "tools/ffmpeg/ffmpeg-9.0.2-essentials_build/bin",
            )
            from app.services.audio.ingestion import SUPPORTED_SUFFIXES
            from app.services.audio.preparation import sha256_file
            from app.services.audio.processing import normalize_audio

            source = args.source
            converted = source.suffix.lower() not in SUPPORTED_SUFFIXES
            if converted:
                source = normalize_audio(source, args.output.parent / "normalized.wav")
            result = (
                BetaTranscriptionPipeline(settings=settings)
                .transcribe(
                    source,
                    prepared_path=args.output.parent / "normalized.wav",
                    meeting_id=args.extra,
                )
                .model_dump(mode="json")
            )
            if converted:
                result["audio"].update(
                    source_filename=args.source.name,
                    source_sha256=sha256_file(args.source),
                    source_sample_rate_hz=None,
                    source_channels=None,
                )
                result["audio"]["source_container_normalized_before_validation"] = True
    else:
        from experiments.speaker_clustering.nemotron_adapter import (
            parse_rttm_with_eof_frame_correction,
        )

        activities, _, corrections = parse_rttm_with_eof_frame_correction(
            args.source.read_text(encoding="utf-8"),
            audio_duration_s=float(args.extra),
            native_frame_seconds=0.01,
        )
        result = {
            "activities": [asdict(a) for a in activities],
            "corrections": corrections,
        }
    args.output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
