"""Opt-in minutes correctness layer. Frozen Phase 02 keeps its original code and defaults."""

import json
import re
from types import FunctionType

import mover_minutes as legacy

VERSION = "corrected-minutes-v1"
_NULL = {"null", "none", "n/a", "unspecified"}
_ROLE = re.compile(r"\b(?:designer|executive|manager|responsável|equipe|team)\b", re.I)
_SCHEDULE = re.compile(r"\b(?:next meeting|meeting is|reunião|会议)\b", re.I)
_DURATION = re.compile(r"\b(?:for|during|por|durante)\s+\d+", re.I)
_DEADLINE = re.compile(r"\b(?:by|before|until|até|antes de)\b", re.I)


def temporal_kind(item):
    value = item.get("deadline")
    text = item["text"]
    if item["category"] == "action" and value and _DEADLINE.search(value):
        return "task_deadline"
    if _SCHEDULE.search(text):
        return "meeting_schedule_or_reference"
    if _DURATION.search(text):
        return "duration"
    return "unclassified_relative_or_absolute" if value else None


def audited_validation(content, sources, allowed, audit, history):
    payload = legacy.exact_json(content)
    for item in payload["items"]:
        original = {key: item[key] for key in ("category", "text", "owner", "deadline")}
        for key in ("owner", "deadline"):
            value = item[key]
            if isinstance(value, str) and value.strip().casefold() in _NULL:
                item[key] = None
        speakers = sorted(
            {
                sources[cite["segment_id"]]["speaker_id"]
                for cite in item["evidence"]
                if cite["segment_id"] in sources
                and sources[cite["segment_id"]].get("speaker_id")
                and sources[cite["segment_id"]].get("speaker_state") == "assigned"
            }
        )
        history.append(
            {
                "generated": original,
                "normalized": {key: item[key] for key in ("owner", "deadline")},
                "evidence_ids": [cite["segment_id"] for cite in item["evidence"]],
                "evidence_speakers": speakers,
                "time_kind": temporal_kind(item),
                "owner_kind": "role"
                if item.get("owner") and _ROLE.search(item["owner"])
                else None,
            }
        )
    return legacy.validated(
        json.dumps(payload, ensure_ascii=False), sources, allowed=allowed, audit=audit
    )


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class StageView:
    def __init__(
        self, server, *, ledger_only=False, instruction="", synthesis_instruction=""
    ):
        self.server = server
        self.ledger_only = ledger_only
        self.instruction = instruction
        self.synthesis_instruction = synthesis_instruction

    def messages(self, messages):
        system = messages[0]["content"]
        if "Extract up to" in system:
            addition = self.instruction
        elif "executive overview" in system:
            addition = self.synthesis_instruction
        else:
            addition = ""
        return (
            [{**messages[0], "content": system + " " + addition}, *messages[1:]]
            if addition
            else messages
        )

    def tokens(self, messages):
        return self.server.tokens(self.messages(messages))

    def generate(self, messages, schema):
        if "summary" in schema["properties"] and self.ledger_only:
            raise ValueError("overview_intentionally_disabled")
        try:
            return self.server.generate(self.messages(messages), schema)
        except legacy.Cancelled:
            raise
        except (OSError, RuntimeError) as exc:
            if "summary" not in schema["properties"]:
                raise
            raise ValueError(
                f"Overview transport failure: {type(exc).__name__}"
            ) from exc


def detailed_corrected(
    server,
    rows,
    language,
    work,
    status,
    policy,
    *,
    ledger_only=False,
    instruction="",
    synthesis_instruction="",
    groups=None,
    allowance=None,
    output_reserve=None,
):
    """Rebind only the opt-in hooks. The frozen legacy function always uses its own globals."""
    history = []
    scope = dict(vars(legacy))

    def validate(content, sources, allowed=None, audit=None):
        return audited_validation(content, sources, allowed, audit, history)

    def keep_ledger(items):
        kept = legacy.deduplicate(items)
        write(work / "validated-ledger.json", kept)
        return kept

    scope.update(validated=validate, deduplicate=keep_ledger)
    if groups is not None:
        # Only extraction uses a batched list of ref-bearing transcript entries.
        def prescribed(entries, fits):
            lengths = [len(group) for group in groups]
            if len(entries) != sum(lengths):
                yield from legacy.batches(entries, fits)
                return
            start = 0
            for refs, length in zip(groups, lengths, strict=True):
                batch = entries[start : start + length]
                if [entry["ref"] for entry in batch] != refs or not fits(batch, False):
                    raise ValueError("Frozen extraction request no longer fits.")
                yield batch
                start += length

        scope["batches"] = prescribed
    if allowance is not None:
        scope["DETAIL_LEVELS"] = {**legacy.DETAIL_LEVELS, policy.detail: allowance}
    if output_reserve is not None:
        scope["RESERVED"] = output_reserve
    fn = FunctionType(
        legacy.detailed_minutes.__code__,
        scope,
        argdefs=legacy.detailed_minutes.__defaults__,
    )
    fn.__kwdefaults__ = legacy.detailed_minutes.__kwdefaults__
    try:
        items, title, report = fn(
            StageView(
                server,
                ledger_only=ledger_only,
                instruction=instruction,
                synthesis_instruction=synthesis_instruction,
            ),
            rows,
            language,
            work,
            status,
            policy,
        )
    finally:
        write(work / "action-field-audit.json", history)
    report["validation_pipeline"] = VERSION
    report["overview_status"] = (
        "disabled"
        if ledger_only
        else (
            "requires_review"
            if any(item["category"] == "summary" for item in items)
            else "unavailable"
        )
    )
    if ledger_only:
        report.pop("synthesis_issue", None)
        report["calls"] = [
            entry for entry in report["calls"] if entry["stage"] != "synthesis"
        ]
        report["status"] = (
            "partial" if report.get("unresolved_extraction") else "complete"
        )
    write(work / "minutes-coverage.json", report)
    return items, title, report


def serialize(items, title, report, evidence):
    output = legacy.legacy_minutes(items)
    referenced = {cite["segment_id"] for item in items for cite in item["evidence"]}
    output.update(
        titulo=title or "",
        generation_status=report["status"],
        semantic_review_status="unreviewed",
        overview_status=report["overview_status"],
        validation_pipeline=VERSION,
        extraction_ledger=[item for item in items if item["category"] != "summary"],
        fatos=[item["text"] for item in items if item["category"] == "fact"],
        riscos=[item["text"] for item in items if item["category"] == "risk"],
        evidence_source_segments={
            row["segment_id"]: row["source_segment_ids"]
            for row in evidence
            if row["segment_id"] in referenced
        },
        evidence_timestamps={
            row["segment_id"]: [row["start_seconds"], row["end_seconds"]]
            for row in evidence
            if row["segment_id"] in referenced
        },
    )
    return output
