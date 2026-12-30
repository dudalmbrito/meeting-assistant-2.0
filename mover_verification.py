"""Bounded source-context verification for draft minutes."""

import json
import re
import time

from mover_minutes import (
    CATEGORIES,
    EXTRACTION_ITEM,
    OutputLimit,
    exact_json,
    object_schema,
    validated,
)
from mover_mvp import CONTEXT, HEADROOM, MAX_CALLS, RESERVED

NUMBER = re.compile(r"(?<!\w)\d+(?:\s*[.,]\s*\d+)*")
OUTCOMES = ("supported", "partial", "contradicted", "insufficient")
CLAIM_FIELDS = {
    **EXTRACTION_ITEM["properties"],
    "category": {"type": "string", "enum": list(CATEGORIES)},
    "refs": {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
}
RESULT = object_schema(
    {
        "id": {"type": "integer"},
        "outcome": {"type": "string", "enum": list(OUTCOMES)},
        **CLAIM_FIELDS,
    }
)

SCHEMA = object_schema({"reviews": {"type": "array", "items": RESULT, "maxItems": 3}})


def numeric_literals(text):
    return {
        re.sub(r"[.,](?=\d{3}(?:[.,]|$))", "", re.sub(r"\s+", "", match))
        for match in NUMBER.findall(text)
    }


def bind_claim(claim, allowed, sources, narrative, audit):
    refs = claim.get("refs")
    if (
        set(claim) != set(EXTRACTION_ITEM["properties"])
        or not isinstance(refs, list)
        or not 1 <= len(refs) <= 3
        or any(type(ref) is not int or ref not in allowed for ref in refs)
    ):
        audit.append({"outcome": "unbound_verification_refs"})
        return None
    if claim["category"] == "summary":
        audit.append({"outcome": "overview_requires_document_level_review"})
        return None
    if narrative and claim["category"] not in {
        "summary",
        "fact",
        "topic",
        "question",
        "risk",
    }:
        audit.append({"outcome": "invalid_narrative_category"})
        return None
    evidence = [allowed[ref] for ref in sorted(set(refs))]
    text = " ".join(row["text"] for row in evidence)
    if not isinstance(claim["text"], str) or numeric_literals(
        claim["text"]
    ) - numeric_literals(text):
        audit.append({"outcome": "unsupported_numeric_literal"})
        return None
    result = {key: value for key, value in claim.items() if key != "refs"}
    result["evidence"] = [
        {"segment_id": row["segment_id"], "quote": row["text"]} for row in evidence
    ]
    allowed_quotes = {
        (cite["segment_id"], cite["quote"]) for cite in result["evidence"]
    }
    accepted = validated(
        json.dumps({"items": [result]}), sources, allowed=allowed_quotes, audit=audit
    )
    return accepted[0] if accepted else None


def verify_claims(server, items, rows, language, work, narrative):
    sources = {row["segment_id"]: row for row in rows}
    numbered = dict(enumerate(rows, 1))
    positions = {row["segment_id"]: ref for ref, row in numbered.items()}
    jobs = []
    scopes = {}
    for index, item in enumerate(items, 1):
        anchors = []
        for cite in item["evidence"]:
            ref = positions.get(cite["segment_id"])
            if ref is None or cite["quote"] not in numbered[ref]["text"]:
                raise ValueError("The draft contains an unbound source citation.")
            anchors.append(ref)
        neighbors = {
            near
            for ref in anchors
            for near in range(max(1, ref - 5), min(len(rows), ref + 5) + 1)
        }
        scopes[index] = {ref: numbered[ref] for ref in sorted(neighbors)}
        jobs.append(
            {
                "id": index,
                "claim": {
                    key: item[key] for key in ("category", "text", "owner", "deadline")
                },
                "cited": anchors,
                "context_refs": sorted(neighbors),
            }
        )

    instruction = (
        f"Audit the draft in {language}. Only transcript excerpts are evidence. "
        "For each input id return one review. Check the whole statement, subject, who did what "
        "to whom, earlier versus later events, speculation, negation and exact quantities and units. "
        "If the draft conflates events, replace it with one precise source-supported statement using "
        "the surrounding context. Use the original review outcome even when supplying a correction. "
        "For supported claims, always return the verified text and evidence references. "
        "For irrelevant or unsupported contents with no defensible correction, set text to "
        "an empty string and refs to an empty list. Cite one to three numeric ref IDs from context_refs. "
        "Use digits only if exactly supported and preserve the association of number and event. "
        "State a single concise claim. Keep source uncertainty. An assigned future task is an action, "
        "a suggestion is a proposal, and only a confirmed choice is a decision. A question or "
        "a proposed feature is not a commitment. Quote explicit owner and due phrase verbatim "
        "or use null. Never treat a meeting time as an action deadline. Never infer who a speaker is. "
        "Remove anonymous speaker labels from prose. Separate narrator commentary from story events. "
        "For a summary, salvage a single salient fully supported statement as a fact or topic."
    )
    if narrative:
        instruction += " This is narrative content. Classify reported events as facts, never meeting actions or decisions."

    def messages(group):
        refs = sorted({ref for job in group for ref in scopes[job["id"]]})
        context = [
            [ref, numbered[ref].get("start_seconds"), numbered[ref]["text"]]
            for ref in refs
        ]
        return [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": json.dumps(
                    {"draft": group, "source": context},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        ]

    receipt = {
        "input_claims": len(items),
        "source_spans": len(rows),
        "calls": [],
        "reviews": [],
    }
    output = {}

    def review(group):
        request = messages(group)
        tokens = server.tokens(request)
        if tokens > CONTEXT - HEADROOM - RESERVED and len(group) > 1:
            middle = len(group) // 2
            review(group[:middle])
            review(group[middle:])
            return
        call = {"ids": [job["id"] for job in group], "prompt_tokens_measured": tokens}
        if tokens > CONTEXT - HEADROOM - RESERVED or len(receipt["calls"]) >= MAX_CALLS:
            receipt["reviews"].extend(
                {
                    "id": job["id"],
                    "outcome": "insufficient",
                    "retained": False,
                    "reason": "budget",
                }
                for job in group
            )
            return
        receipt["calls"].append(call)
        started = time.monotonic()
        try:
            raw, call["usage"] = server.generate(request, SCHEMA)
            call["finish_reason"] = "stop"
        except OutputLimit as exc:
            raw = exc.content
            call.update(finish_reason="length", usage=exc.usage)
        finally:
            call["wall_seconds"] = time.monotonic() - started
        (work / f"verification-response-{len(receipt['calls']):03d}.json").write_text(
            raw, encoding="utf-8"
        )
        if call["finish_reason"] == "length" and len(group) > 1:
            middle = len(group) // 2
            review(group[:middle])
            review(group[middle:])
            return
        responses = {}
        if call["finish_reason"] == "stop":
            try:
                entries = exact_json(raw)["reviews"]
                for entry in entries:
                    identifier = entry["id"]
                    if type(identifier) is not int or identifier not in call["ids"]:
                        raise ValueError("Unexpected verification ID")
                    if identifier in responses:
                        responses[identifier] = None
                    else:
                        responses[identifier] = entry
            except (TypeError, ValueError, KeyError):
                call["invalid_response"] = True
                responses.clear()
        for job in group:
            identifier = job["id"]
            response = responses.get(identifier)
            outcome = "insufficient"
            accepted = None
            audit = []
            if response and response.get("outcome") in OUTCOMES:
                outcome = response["outcome"]
                if response.get("text"):
                    try:
                        proposed = {key: response[key] for key in CLAIM_FIELDS}
                        if (
                            outcome in ("contradicted", "insufficient")
                            and proposed.get("text") == job["claim"]["text"]
                        ):
                            raise ValueError("Unsupported draft was repeated")
                        accepted = bind_claim(
                            proposed, scopes[identifier], sources, narrative, audit
                        )
                    except (ValueError, KeyError):
                        audit.append({"outcome": "invalid_verified_claim"})
                else:
                    audit.append({"outcome": "withheld_without_revision"})
            else:
                audit.append({"outcome": "missing_verification"})
            if accepted:
                output[identifier] = accepted
            receipt["reviews"].append(
                {
                    "id": identifier,
                    "outcome": outcome,
                    "retained": accepted is not None,
                    "original_refs": job["cited"],
                    "evidence_ids": [
                        cite["segment_id"] for cite in accepted["evidence"]
                    ]
                    if accepted
                    else [],
                    "adjustments": audit,
                }
            )

    try:
        for start in range(0, len(jobs), 3):
            review(jobs[start : start + 3])
    finally:
        receipt["retained_claims"] = len(output)
        receipt["unreviewed_claims"] = len(items) - len(receipt["reviews"])
        (work / "minutes-verification.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf-8"
        )
    return list(output.values()), receipt
