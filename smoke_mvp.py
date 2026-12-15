"""Run one bounded development smoke through Leonardo's FastAPI upload endpoint."""

import argparse
import hashlib
import io
import json
import shutil
import time
import wave

from fastapi.testclient import TestClient

import mover_mvp
import web

PRESETS = {
    "short": ("ES2002a", 885.59, 897.51, "English"),
    "multi": ("ES2002a", 0, 120, "English"),
    "pt": ("bpubmn05", 0, 60, "português"),
    "zh": ("20200706_L_R001S01C01", 0, 60, "中文"),
    "long": ("ES2002a", 0, None, "English"),
}


def capture(preset, directory):
    session, start, stop, language = PRESETS[preset]
    root = mover_mvp.source_root()
    rows = json.loads(
        (
            root / "data/temp/stage03/multilingual-development-v1/sessions.json"
        ).read_bytes()
    )["sessions"]
    (row,) = [item for item in rows if item["id"] == session]
    if row["split"] != "development":
        raise ValueError("Only the registered development partition is eligible.")
    audio = mover_mvp.verify(root, row["audio"])
    with wave.open(str(audio), "rb") as source:
        assert (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
        ) == (1, 2, 16000)
        begin = round(start * 16000)
        end = round(stop * 16000) if stop is not None else source.getnframes()
        assert 0 <= begin < end <= source.getnframes()
        source.setpos(begin)
        samples = source.readframes(end - begin)
    captured = io.BytesIO()
    with wave.open(captured, "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(samples)
    body = captured.getvalue()
    binding = {
        "session": session,
        "start_frame": begin,
        "end_frame": end,
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "registered_pcm_sha256": row["audio"]["sha256"],
    }
    (directory / "input.json").write_text(json.dumps(binding), encoding="utf-8")
    return body, language, binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=PRESETS)
    parser.add_argument(
        "--revision",
        choices=(
            "compact-evidence-v2",
            "typed-actions-v3",
            "literal-spans-v4",
            "grouped-v5",
        ),
    )
    parser.add_argument("--minutes-only", action="store_true")
    args = parser.parse_args()
    directory = (
        mover_mvp.TARGET
        / "atas"
        / "_mvp_smoke"
        / (args.condition + ("-" + args.revision if args.revision else ""))
    )
    if args.minutes_only:
        label = {
            "short": "short-typed-actions-v3",
            "multi": "multi-literal-spans-v4",
            "pt": "pt-literal-spans-v4",
            "zh": "zh",
            "long": "long",
        }[args.condition]
        source_directory = directory.parent / label
        directory = directory.with_name(f"{args.condition}-minutes-v5")
        directory.mkdir(parents=True)
        binding = json.loads((source_directory / "input.json").read_bytes())
        (sidecar,) = source_directory.glob("*_transcript.json")
        mid = sidecar.name.removesuffix("_transcript.json")
        shutil.copyfile(sidecar, directory / sidecar.name)
        transcript = f"{mid}_transcricao.txt"
        shutil.copyfile(source_directory / transcript, directory / transcript)
        language = PRESETS[args.condition][3]
    else:
        directory.mkdir(parents=True)
        body, language, binding = capture(args.condition, directory)
    web.runner.out_dir = str(directory)
    started = time.monotonic()
    with TestClient(web.api, base_url=f"http://127.0.0.1:{web.PORT}") as client:
        assert client.get("/").status_code == 200
        info = client.get("/api/info").json()
        assert info["llama_cpp"]["ok"], info["llama_cpp"]["msg"]
        if args.minutes_only:
            response = client.post(
                "/api/jobs/regen",
                headers={"x-ma": "1"},
                json={"id": mid, "lang": language},
            )
        else:
            response = client.post(
                "/api/jobs/audio",
                params={"name": f"{args.condition}.wav", "lang": language},
                headers={"x-ma": "1"},
                content=body,
            )
        response.raise_for_status()
        limit = started + (1800 if args.condition == "long" else 420)
        while web.runner.busy and time.monotonic() < limit:
            time.sleep(0.25)
        if web.runner.busy:
            client.post("/api/jobs/cancel", headers={"x-ma": "1"})
            raise TimeoutError("Smoke timeout")
        state = web.bus.state
        receipt = {
            **binding,
            "condition": args.condition,
            "minutes_only": args.minutes_only,
            "phase": state["phase"],
            "wall_seconds": time.monotonic() - started,
            "error": state.get("error"),
        }
        sidecars = list(directory.glob("*_transcript.json"))
        if sidecars:
            ast = json.loads(sidecars[0].read_bytes())
            receipt.update(
                segments=len(ast["segments"]),
                speakers=sorted(
                    {row["speaker_id"] for row in ast["segments"] if row["speaker_id"]}
                ),
                unassigned_segments=sum(
                    not row["speaker_id"] for row in ast["segments"]
                ),
                overlap_or_transition=sum(
                    row["speaker_state"] == "overlap_or_transition"
                    for row in ast["segments"]
                ),
                languages=sorted(
                    {
                        row["language_code"]
                        for row in ast["segments"]
                        if row["language_code"]
                    }
                ),
                original_available=bool(ast["original_text"]),
                text_assembly_complete=ast["text_assembly_complete"],
            )
        if state["phase"] == "done":
            meeting = client.get(f"/api/meetings/{state['id']}")
            if meeting.status_code == 404:
                meeting = client.get(f"/api/meeting/{state['id']}")
            meeting.raise_for_status()
            minutes = meeting.json()["ata"]["structured_items"]
            receipt.update(
                grounding_adjustments=meeting.json()["ata"].get(
                    "grounding_adjustments", []
                ),
                items=len(minutes),
                actions=sum(i["category"] == "action" for i in minutes),
                action_owners=sum(
                    i["category"] == "action" and i["owner"] is not None
                    for i in minutes
                ),
                action_deadlines=sum(
                    i["category"] == "action" and i["deadline"] is not None
                    for i in minutes
                ),
            )
        (directory / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8"
        )
        print(json.dumps(receipt))
        return 0 if state["phase"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
