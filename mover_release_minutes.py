"""Provisional E11-D minutes with explicit model selection and context limits."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mover_mvp as mover
from mover_release_runtime import (
    load_ready,
    model_binding,
    BudgetServer,
    overview_from_ledger,
    ConditionServer,
    request_digest,
)
from mover_minutes import DEFAULT_POLICY, OutputLimit, minutes_server
from mover_minutes_v3 import detailed_corrected, write
from mover_topic_labels import topic_labels

ARCHITECTURE = "mover-e11-d-v1"
LONG = "mover-e11-d-sequential-unvalidated-v1"
GROUPED = "mover-e11-d-grouped-v1"
# Each extraction call still returns at most six findings. A long transcript
# that fits one context is split into a few contiguous groups instead, so a
# 20-minute meeting gets several calls of six findings, not six in total.
GROUP_CHARS = 3000
MAX_GROUPS = 6
ROLE_ACTIONS = (
    "An instruction that assigns future work to a participant by name or role, "
    "such as 'you will', 'you are going to' or 'as the designer, you', is an action. "
    "List it in actions with that name or role, copied from the evidence, as owner, "
    "even when a related decision is also listed. "
    "Something that already happened, such as an invitation, an opening or a "
    "speaker handing over the floor, is a fact, never an action or a decision. "
    "A decision is a choice the participants agree on in this meeting. "
    "The owner of an action is the person or role who receives the task, never "
    "the speaker who hands it out. Never write a speaker ID such as Speaker_001 "
    "in an item's text or owner."
)
SEED = 42
TEMPERATURE = 0.1
LIMIT = 16
WINDOW = mover.CONTEXT - mover.RESERVED - mover.HEADROOM
PREFLIGHT_SHA = "011194dedb2ae130f5a4798a57a0d852d43765aa5fc54fcfc1faf71eafcd378d"
PROFILES = {
    "qwen35-9b": (
        "E08-B",
        "Qwen3.5-9B Q4_K_M",
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
    ),
    "qwen35-4b": (
        "E08-A",
        "Qwen3.5-4B Q4_K_M",
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    ),
}
ROLLBACK = "legacy-qwen3-4b"


def selected_profile():
    profile = os.environ.get("MOVER_MINUTES_PROFILE", "qwen35-9b")
    if profile not in (*PROFILES, ROLLBACK):
        raise ValueError("MOVER_MINUTES_PROFILE inválido.")
    return profile


def deployment(*, verify_bytes=False):
    profile = selected_profile()
    if profile == ROLLBACK:
        if verify_bytes:
            root = mover.source_root()
            manifest = mover.vulkan(root)
            for item in [manifest["model"], *manifest["gpu_runtime"]["files"]]:
                mover.verify(root, item)
        return profile, "Qwen3-4B Q4_K_M", None
    gate, label, weight = PROFILES[profile]
    root = mover.source_root()
    receipt = root / "data/temp/stage04/mvp-release" / "batch02-preflight.json"
    if not receipt.is_file():
        default = (
            root.parent
            / "MeetingAssistant-2.0/atas/_mvp_smoke/batch02-preflight-v1/batch02-preflight.json"
        )
        receipt = Path(os.environ.get("MOVER_MINUTES_PREFLIGHT", str(default)))
    stat = receipt.stat()
    if mover.file_hash(receipt, stat.st_size, stat.st_mtime_ns) != PREFLIGHT_SHA:
        raise ValueError("Recibo fixado de runtime/modelo não corresponde.")
    record = load_ready(receipt, gate)
    binding = model_binding(record)
    if (
        binding["weight_sha256"] != weight
        or binding["runtime"] != "llama.cpp b12464 Vulkan"
        or binding["runtime_revision"] != "d3c3e242c16b8cbf51400fad410cd69b22d64f35"
        or binding["runtime_files_sha256"]
        != "a1a802085ee6fe776cad70a8ec18f0105899c57dfbd1c90cb53fbb94824ed0af"
        or binding["native_template_sha256"]
        != "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67"
    ):
        raise ValueError("Runtime ou GGUF difere da configuração testada.")
    if verify_bytes:
        for folder, files in (
            (
                Path(record["root"]),
                {record["weight"]: record["files"][record["weight"]]},
            ),
            (Path(record["runtime"]["root"]), record["runtime"]["files"]),
        ):
            for name, artifact in files.items():
                mover.verify(
                    root, {**artifact, "path": (folder / name).relative_to(root)}
                )
    return profile, label, record


class ContextExceeded(ValueError):
    """Single-context extraction is too large."""


def extraction_groups(rows):
    """Split the transcript into contiguous groups of similar text length."""
    sizes = [len(row.get("text") or "") for row in rows]
    total = sum(sizes)
    count = min(MAX_GROUPS, len(rows), max(1, math.ceil(total / GROUP_CHARS)))
    groups, current, done = [], [], 0
    for ref, size in enumerate(sizes, 1):
        boundary = total * (len(groups) + 1) / count
        if current and len(groups) < count - 1 and done + size / 2 > boundary:
            groups.append(current)
            current = []
        current.append(ref)
        done += size
    groups.append(current)
    return groups


def single_plan(rows, language, work, policy, tokens, groups=None):
    """Render and tokenize the exact E11 request without generation."""
    calls = []
    groups = groups or [list(range(1, len(rows) + 1))]

    class Planner:
        def tokens(self, messages):
            return tokens(messages)

        def generate(self, messages, schema):
            count = tokens(messages)
            if count > WINDOW:
                raise ContextExceeded
            calls.append(
                {
                    "sha256": request_digest(messages, schema, mover.RESERVED),
                    "prompt_tokens": count,
                    "output_budget": mover.RESERVED,
                }
            )
            return '{"items":[]}', {}

    with TemporaryDirectory(dir=work, prefix="planning-") as folder:
        try:
            detailed_corrected(
                Planner(),
                rows,
                language,
                Path(folder),
                lambda _: None,
                policy,
                ledger_only=True,
                instruction=ROLE_ACTIONS,
                groups=groups,
                allowance=6,
                output_reserve=mover.RESERVED,
            )
        except ValueError as exc:
            if (
                isinstance(exc, ContextExceeded)
                or str(exc) == "Frozen extraction request no longer fits."
            ):
                return None
            if "Nenhum conteúdo" not in str(exc) or len(calls) != len(groups):
                raise
    return calls


def local_refs(messages, raw):
    """Drop refs to spans outside this request when an item also cites its own.

    The model sometimes adds the last span of the previous group to a finding.
    That extra number made the whole finding unbound, and a group could lose
    all six findings. An item that cites no span of its own still fails."""
    try:
        allowed = {entry["ref"] for entry in json.loads(messages[-1]["content"])}
        result = json.loads(raw)
    except (ValueError, KeyError, TypeError):
        return raw
    if not isinstance(result, dict) or not isinstance(result.get("items"), list):
        return raw
    for item in result["items"]:
        refs = item.get("refs") if isinstance(item, dict) else None
        if isinstance(refs, list):
            kept = [ref for ref in refs if ref in allowed]
            if kept and len(kept) != len(refs):
                item["refs"] = kept
    return json.dumps(result, ensure_ascii=False)


class LocalRefs:
    def generate(self, messages, schema):
        raw, usage = super().generate(messages, schema)
        if "items" in schema["properties"]:
            raw = local_refs(messages, raw)
        return raw, usage


class GroupBudgetServer(LocalRefs, BudgetServer):
    pass


class SequentialServer(LocalRefs, ConditionServer):
    def __init__(self, server, work):
        super().__init__(
            server, work, seed=SEED, output_cap=mover.RESERVED, single=False
        )

    def generate(self, messages, schema):
        if "items" in schema["properties"] and len(self.calls) >= LIMIT:
            raise ValueError("Limite de extrações sequenciais atingido.")
        if self.tokens(messages) > WINDOW:
            raise ContextExceeded("A solicitação não cabe no contexto disponível.")
        try:
            return super().generate(messages, schema)
        except OutputLimit as exc:
            if "items" in schema["properties"]:
                raise ValueError("Extração atingiu o limite de geração.") from exc
            raise


def generate(server, rows, language, work, status, content_kind):
    from dataclasses import replace

    policy = replace(DEFAULT_POLICY, content_kind=content_kind)
    groups = extraction_groups(rows)
    expected = single_plan(rows, language, work, policy, server.tokens, groups)
    if expected is None:
        status("Ata · reunião longa, extração sequencial experimental.")
        wrapped = SequentialServer(server, work)
        groups = None
    else:
        wrapped = GroupBudgetServer(server, work, SEED, mover.RESERVED, expected)
    ledger, _, report = detailed_corrected(
        wrapped,
        rows,
        language,
        work,
        status,
        policy,
        ledger_only=True,
        instruction=ROLE_ACTIONS,
        groups=groups,
        allowance=6,
        output_reserve=mover.RESERVED,
    )
    report["minutes_architecture"] = (
        LONG if groups is None else ARCHITECTURE if len(groups) == 1 else GROUPED
    )
    if groups is not None:
        report["extraction_groups"] = len(groups)
    report["sampling_seed"] = SEED
    if report["processed_source_spans"] < len(rows):
        report.update(status="partial", extraction_status="partial")
    title = ""
    try:
        summary, title = (
            wrapped.overview(ledger)
            if groups
            else overview_from_ledger(wrapped, ledger)
        )
    except mover.Cancelled:
        raise
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        report.update(
            status="partial",
            overview_status="unavailable",
            synthesis_issue=type(error).__name__,
        )
        items = ledger
    else:
        report["overview_status"] = "requires_review"
        items = [summary, *ledger]
    # Headings are display text outside the sealed plan, so they bypass the
    # budget checks and never change the extraction or the overview.
    if any(item.get("category") == "topic" for item in ledger):
        try:
            labels = topic_labels(
                lambda messages, schema: ConditionServer.generate(
                    wrapped, messages, schema
                ),
                ledger,
                language,
            )
        except mover.Cancelled:
            raise
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            report["topic_labels_status"] = "unavailable"
            report["topic_labels_issue"] = type(error).__name__
        else:
            for index, label in labels.items():
                ledger[index]["label"] = label
            report["topic_labels_status"] = "generated"
    write(work / "minutes-coverage.json", report)
    return items, title, report


def run(rows, language, work, cancel, status, content_kind):
    profile, label, record = deployment(verify_bytes=True)
    if record is None:
        raise ValueError("Use o pipeline legado apenas com rollback explícito.")
    with minutes_server(
        work, cancel, TEMPERATURE, alternate=record, measure=True, profile=profile
    ) as server:
        layers = server.gpu_layers
        if layers is not None:
            status(
                f"Modo leve: {layers} camadas do modelo na placa e o resto na memória "
                "RAM. A ata demora mais."
            )
        items, title, report = generate(
            server, rows, language, work, status, content_kind
        )
    if profile == "qwen35-4b" and report["minutes_architecture"] == ARCHITECTURE:
        report["minutes_architecture"] = "mover-e11-b-v1"
    report["model"] = {
        "profile": profile,
        "label": label,
        **model_binding(record),
        "context": mover.CONTEXT,
        "temperature": TEMPERATURE,
        "reasoning": "off",
        "gpu_layers": "all" if layers is None else layers,
    }
    return items, title, report


def preflight():
    root = mover.source_root()
    selection = mover.selection(root)
    mover.vulkan(root)
    for group, keys in (
        ("transcription", ("runtime", "model", "model_support", "runtime_artifacts")),
        ("diarization", ("model_artifacts", "runtime_artifacts")),
    ):
        for key in keys:
            items = selection[group][key]
            for item in items if isinstance(items, list) else [items]:
                mover.verify(root, item)
    profile, label, _ = deployment(verify_bytes=True)
    print(f"Configuração verificada: {profile} / {label} · M02/W04 · L04b Vulkan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True, action="store_true")
    parser.parse_args()
    preflight()
