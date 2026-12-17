"""Versioned transcript evidence. Model-free, opt-in, and never rewrites saved files.

``legacy`` returns the Phase 02 spans unchanged. ``sequence-v1`` restores decoder order,
keeps lexical units whole and groups uncertain words without assigning them a speaker.
"""

import hashlib
import json
import re
from pathlib import Path

from mover_minutes import FIRST_PERSON, evidence_rows
from mover_mvp import annotate

LEGACY = "legacy"
CORRECTED = "sequence-v1"
VERSIONS = (LEGACY, CORRECTED)

# Phase 02 span limits, kept so that only the representation changes.
MAX_GAP = 0.75
MAX_SECONDS = 10
MAX_UNITS = 20
MAX_CHARS = 450
MAX_UNBROKEN = 2 * MAX_UNITS
MAX_LOOP_WORDS = 15

WORD_ID = re.compile(r"(?P<call>.+):seg(?P<segment>\d+):word(?P<word>\d+)")
IMPORTED = re.compile(r"import-\d+")
SEGMENT_ID = re.compile(r"(?P<call>.+):segment(?P<segment>\d+)")
GLOBAL_RAW = "untimed_segment_not_wholly_inside_core"
CJK = re.compile(r"[々-〇぀-ヿ㐀-䶿一-鿿豈-﫿]")
CJK_NUMERAL = set("〇零一二三四五六七八九十百千万萬亿億两兩")
CJK_UNIT = set("年月日号號点點分秒时時元块塊角毛个個")
CLOSING = tuple(".,;:!?…。，、；：！？")
CURRENCY = tuple("$€£¥￥₩")


class RepresentationError(ValueError):
    """The saved inputs cannot support the requested representation."""


def digest(value):
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def has_digit(text):
    return any(char.isdigit() for char in text)


def joined_without_space(left, right):
    return bool(left and right) and not (left[-1].isspace() or right[0].isspace())


def lexical_join(left, right):
    """True when two adjacent decoder tokens are one written unit."""
    if not joined_without_space(left, right):
        return False
    before, after = left[-1], right[0]
    if before.isdigit() or after.isdigit():
        return True
    if before in CJK_NUMERAL and (after in CJK_NUMERAL or after in CJK_UNIT):
        return True
    return not (CJK.match(before) or CJK.match(after))


def short_connector(text):
    word = text.strip()
    return word.isalpha() and len(word) <= 3 and not CJK.search(word)


def numeric_join(texts, index):
    """Keep a number with its neighbor, also across one short connector word.

    This is script-based rather than a language word list: "24 meses", "March 5",
    "10 de março" and "10 to 12" follow the same rule.
    """
    left, right = texts[index - 1].strip(), texts[index].strip()
    if not left or not right or left.endswith(CLOSING):
        return False
    if has_digit(left) or has_digit(right) or left.endswith(CURRENCY):
        return True
    if short_connector(left) and index >= 2:
        before = texts[index - 2].strip()
        if has_digit(before) and not before.endswith(CLOSING):
            return True
    return (
        short_connector(right)
        and index + 1 < len(texts)
        and has_digit(texts[index + 1])
    )


def sidecar_paths(transcript):
    """Locate the ASR and diarization files written with a saved transcript."""
    transcript = Path(transcript)
    suffix = "_transcript.json"
    if not transcript.name.endswith(suffix):
        raise RepresentationError("Expected a *_transcript.json file.")
    stem = transcript.name[: -len(suffix)]
    found = [
        path
        for path in transcript.parent.iterdir()
        if path.is_dir()
        and path.name.startswith(stem + "-")
        and (path / "asr.json").is_file()
    ]
    if len(found) != 1:
        raise RepresentationError(
            f"Expected one ASR sidecar for {transcript.name}, found {len(found)}."
        )
    return found[0] / "asr.json", found[0] / "diarization.json"


def decoder_sequence(asr):
    """Index decoder words and bind each unassignable item to its raw position."""
    order, offsets, cores, flat = {}, {}, {}, {}
    for call in asr["decoder_calls"]:
        call_id = call["call_id"]
        offsets[call_id] = call["padded_start_sample"] / 16_000
        cores[call_id] = (
            call["core_start_sample"] / 16_000,
            call["core_end_sample_exclusive"] / 16_000,
        )
        entries = flat[call_id] = []
        for number, segment in enumerate(call["raw_segments"]):
            words = segment["words"] or [
                {
                    "word_id": segment["segment_id"],
                    "text": segment["text"],
                    "start": segment["local_start_seconds"],
                    "end": segment["local_end_seconds"],
                }
            ]
            for word in words:
                order[word["word_id"]] = (call_id, len(entries), number)
                entries.append(word)
    cursors = {call_id: 0 for call_id in flat}
    untimed = []
    for number, item in enumerate(asr["unassignable_content"], 1):
        call_id = item["call_id"]
        entries = flat.get(call_id, [])
        outside = item["reason"] == GLOBAL_RAW
        shift = offsets.get(call_id, 0) if outside else 0
        for index in range(cursors.get(call_id, 0), len(entries)):
            word = entries[index]
            if word["text"] == item["text"] and all(
                raw == local
                or isinstance(raw, (int, float))
                and isinstance(local, (int, float))
                and abs(raw - shift - local) < 1e-6
                for raw, local in (
                    (item["raw_start"], word["start"]),
                    (item["raw_end"], word["end"]),
                )
            ):
                break
        else:
            raise RepresentationError(
                f"Unassignable item {number} has no matching decoder word."
            )
        cursors[call_id] = index + 1
        raw = item["raw_start"]
        recorded = (
            None
            if not isinstance(raw, (int, float))
            else raw
            if outside
            else offsets[call_id] + raw
        )
        low, high = cores[call_id]
        untimed.append(
            {
                "segment_id": f"unassignable-{number:04d}",
                "decoder_word_id": entries[index]["word_id"],
                "position": order[entries[index]["word_id"]],
                "reason": item["reason"],
                "raw_start_seconds": recorded,
                "outside_decoder_core": None
                if recorded is None
                else not low <= recorded < high,
            }
        )
    return order, untimed


def ordered_units(rows, asr=None, turns=None):
    """Return every saved row once, in decoder sequence, with saved fields intact."""
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise RepresentationError("Transcript row identifiers must be unique.")
    timed, missing = [], {}
    for row in rows:
        if row["segment_id"].startswith("unassignable-"):
            missing[row["segment_id"]] = row
        else:
            timed.append(row)
    if missing and asr is None:
        raise RepresentationError(
            "Untimed words need the saved ASR sidecar. Their position is never guessed."
        )
    order, located = decoder_sequence(asr) if asr is not None else ({}, [])
    if asr is not None:
        if {entry["segment_id"] for entry in located} != set(missing):
            raise RepresentationError("ASR sidecar does not match the untimed rows.")
        if [row["segment_id"] for row in timed] != [
            row["segment_id"] for row in asr["segments"]
        ]:
            raise RepresentationError("ASR sidecar does not match the timed rows.")

    def unit(row, entry=None):
        start, end = row.get("start_seconds"), row.get("end_seconds")
        usable = start is not None and end is not None
        candidates = None
        if turns is not None and usable:
            candidates = sorted(
                {
                    turn["speaker_id"]
                    for turn in turns
                    if turn["start_s"] < end and turn["end_s"] > start
                }
            )
            checked = annotate({"start_seconds": start, "end_seconds": end}, turns)
            if (checked["speaker_id"], checked["speaker_state"]) != (
                row.get("speaker_id"),
                row.get("speaker_state"),
            ):
                raise RepresentationError("Diarization sidecar mismatch.")
        position = order.get(row["segment_id"])
        identifier = row["segment_id"]
        return {
            "id": identifier,
            "text": row["text"],
            "start": start if usable else None,
            "end": end if usable else None,
            "language": row.get("language_code"),
            "speaker": row.get("speaker_id"),
            "state": row.get("speaker_state") or "unassigned",
            "candidates": candidates,
            "position": entry["position"] if entry else position,
            "word_level": bool(entry or WORD_ID.fullmatch(identifier)),
            "uncertainty": {
                key: entry[key]
                for key in (
                    "reason",
                    "raw_start_seconds",
                    "outside_decoder_core",
                    "decoder_word_id",
                )
            }
            if entry
            else None,
            "flags": [],
        }

    units = [unit(row) for row in timed]
    by_call = {}
    for index, item in enumerate(units):
        if item["position"]:
            call, number, _ = item["position"]
            by_call.setdefault(call, []).append((number, index))
    calls = [call["call_id"] for call in asr["decoder_calls"]] if asr else []
    after = {}
    for entry in located:
        call, number, _ = entry["position"]
        owned = by_call.get(call, [])
        earlier = [index for other, index in owned if other < number]
        later = [index for other, index in owned if other > number]
        if earlier:
            anchor = max(earlier)
        elif later:
            anchor = min(later) - 1
        else:
            previous = [
                index
                for name in calls[: calls.index(call)]
                for _, index in by_call.get(name, [])
            ]
            anchor = max(previous, default=-1)
        after.setdefault(anchor, []).append(unit(missing[entry["segment_id"]], entry))
    merged = list(after.get(-1, []))
    for index, item in enumerate(units):
        merged.append(item)
        merged.extend(after.get(index, []))
    return merged


def flag_repetition(units):
    """Mark likely decoder loops. Nothing is removed or reordered."""
    words = [re.sub(r"[^\w]+", "", item["text"].casefold()) for item in units]
    index = 0
    while index < len(words):
        best = None
        for size in range(1, min(MAX_LOOP_WORDS, (len(words) - index) // 2) + 1):
            pattern = words[index : index + size]
            if not any(pattern):
                continue
            copies = 1
            while words[index + copies * size : index + (copies + 1) * size] == pattern:
                copies += 1
            stop = index + copies * size
            untimed = any(item["start"] is None for item in units[index:stop])
            if copies >= 3 or copies == 2 and untimed:
                if best is None or stop > best:
                    best = stop
        if best is None:
            index += 1
            continue
        for item in units[index:best]:
            item["flags"].append("suspected_repetition")
        index = best


def close_in_time(left, right):
    """No measured pause between neighbors. Unknown timing is not a pause."""
    if left["end"] is None or right["start"] is None:
        return True
    return abs(right["start"] - left["end"]) <= MAX_GAP


def resolve_groups(units):
    """Choose the span each uncertain word may sit in. Its own speaker stays null."""
    for item in units:
        assigned = item["state"] == "assigned" and bool(item["speaker"])
        item["group"] = item["speaker"] if assigned else None
        item["basis"] = "assigned" if assigned else "none"

    # The diarizer recorded exactly one overlapping speaker for partial coverage.
    for sweep in (range(len(units)), range(len(units) - 1, -1, -1)):
        for index in sweep:
            item = units[index]
            if item["group"] or item["state"] != "partial_coverage":
                continue
            if not item["candidates"] or len(item["candidates"]) != 1:
                continue
            for other in (index - 1, index + 1):
                if (
                    0 <= other < len(units)
                    and units[other]["group"] == item["candidates"][0]
                    and close_in_time(*(units[i] for i in sorted((index, other))))
                ):
                    item["group"] = item["candidates"][0]
                    item["basis"] = "single_overlapping_speaker"
                    break

    # One written unit cannot change speaker midway if its own evidence agrees.
    for sweep in (range(1, len(units)), range(len(units) - 1, 0, -1)):
        for index in sweep:
            left, right = units[index - 1], units[index]
            if not lexical_join(left["text"], right["text"]):
                continue
            for item, other in ((left, right), (right, left)):
                if (
                    item["group"] is None
                    and other["group"]
                    and (
                        item["start"] is None
                        or other["group"] in (item["candidates"] or [])
                    )
                ):
                    item["group"] = other["group"]
                    item["basis"] = "lexical_continuity"

    # Short unattributed runs enclosed by one speaker.
    index = 0
    while index < len(units):
        if units[index]["group"] or units[index]["state"] not in (
            "unassigned",
            "no_timestamp",
        ):
            index += 1
            continue
        stop = index
        while (
            stop < len(units)
            and units[stop]["group"] is None
            and units[stop]["state"] in ("unassigned", "no_timestamp")
        ):
            stop += 1
        if index and stop < len(units):
            left, right = units[index - 1], units[stop]
            run = units[index:stop]
            seconds = sum(
                item["end"] - item["start"] for item in run if item["start"] is not None
            )
            timed = [item for item in (left, *run, right) if item["start"] is not None]
            if (
                left["group"]
                and left["group"] == right["group"]
                and seconds <= MAX_GAP
                and all(close_in_time(a, b) for a, b in zip(timed, timed[1:]))
            ):
                for item in run:
                    item["group"] = left["group"]
                    item["basis"] = "enclosed_by_one_speaker"
        index = stop


def boundary(units, index):
    """Return ``must``, ``may`` or ``no`` for a cut before this word."""
    left, right = units[index - 1], units[index]
    if left["group"] != right["group"]:
        return "must"
    if IMPORTED.match(left["id"]) and IMPORTED.match(right["id"]):
        # Imported lines and sentences are whole written units, never decoder
        # tokens, so the joins below do not apply between them.
        return "may"
    if left["group"] is None and left["state"] != right["state"]:
        # Untimed words carry no speaker claim, so they can stay in sequence.
        if "no_timestamp" not in (left["state"], right["state"]):
            return "must"
    if lexical_join(left["text"], right["text"]):
        return "no"
    previous = next(
        (
            item
            for item in reversed(units[max(0, index - 200) : index])
            if item["start"] is not None
        ),
        None,
    )
    if previous and right["start"] is not None and not close_in_time(previous, right):
        return "must"
    reference = previous if left["start"] is None else left
    if (
        reference
        and right["start"] is not None
        and reference["language"] != right["language"]
    ):
        return "must"
    texts = [item["text"] for item in units[max(0, index - 2) : index + 2]]
    if numeric_join(texts, min(index, 2)):
        return "no"
    return "may"


def render(items):
    """Join original token text and return character offsets for every source word."""
    text, offsets = "", []
    for item in items:
        piece = item["text"]
        if not text:
            piece = piece.lstrip()
        elif (
            joined_without_space(text, piece)
            and not item["word_level"]
            and not (CJK.match(text[-1]) or CJK.match(piece[0]))
        ):
            text += " "
        lead = len(piece) - len(piece.lstrip())
        offsets.append((len(text) + lead, len(text) + len(piece.rstrip())))
        text += piece
    return text.rstrip(), offsets


def fits(items):
    timed = [item for item in items if item["start"] is not None]
    return (
        len(items) <= MAX_UNITS
        and len(render(items)[0]) <= MAX_CHARS
        and (not timed or timed[-1]["end"] - timed[0]["start"] <= MAX_SECONDS)
    )


def ownership_conflict(items):
    """Do not let an uncertain word complete a first-person commitment."""
    if not items[0]["group"]:
        return []
    text, offsets = render(items)
    return [
        item
        for match in FIRST_PERSON.finditer(text)
        for item, (start, end) in zip(items, offsets)
        if item["state"] != "assigned" and start < match.end() and match.start() < end
    ]


def partition(units):
    cuts = [boundary(units, index) for index in range(1, len(units))]
    spans, start = [], 0
    while start < len(units):
        limit = start + 1
        while limit < len(units) and cuts[limit - 1] != "must":
            limit += 1
        stop = start + 1
        while stop < limit and fits(units[start : stop + 1]):
            stop += 1
        if stop < limit:
            allowed = [i for i in range(start + 1, stop + 1) if cuts[i - 1] == "may"]
            if allowed:
                stop = allowed[-1]
            else:
                # Keep the unit whole beyond the soft limit. The ceiling only stops
                # degenerate decoder output such as an endless run of digits.
                while (
                    stop < limit
                    and cuts[stop - 1] != "may"
                    and stop - start < MAX_UNBROKEN
                ):
                    stop += 1
        spans.append(units[start:stop])
        start = stop
    return spans


def corrected_rows(rows, asr=None, turns=None, *, interval=None):
    units = ordered_units(rows, asr, turns)
    if interval is not None:
        low, high = interval

        def inside(item):
            at = (
                item["start"]
                if item["uncertainty"] is None
                else item["uncertainty"]["raw_start_seconds"]
            )
            return at is not None and low <= at < high

        units = [item for item in units if inside(item)]
    if not units:
        return []
    flag_repetition(units)
    resolve_groups(units)
    while True:
        spans = partition(units)
        conflicts = [item for span in spans for item in ownership_conflict(span)]
        if not conflicts:
            break
        for item in conflicts:
            item["group"], item["basis"] = None, "withheld_first_person"
    output = []
    for items in spans:
        text, offsets = render(items)
        identifiers = [item["id"] for item in items]
        timed = [item for item in items if item["start"] is not None]
        states = {item["state"] for item in items}
        known = states - {"no_timestamp"} or states
        languages = {item["language"] for item in timed} or {None}
        speaker = items[0]["group"]
        output.append(
            {
                "segment_id": "sv1-" + digest(identifiers)[:12],
                "text": text,
                "speaker_id": speaker,
                "speaker_state": "assigned"
                if speaker
                else known.pop()
                if len(known) == 1
                else "unassigned",
                "source_segment_ids": identifiers,
                "start_seconds": timed[0]["start"] if timed else None,
                "end_seconds": timed[-1]["end"] if timed else None,
                "language_code": languages.pop() if len(languages) == 1 else None,
                "attribution_uncertain": any(
                    item["state"] != "assigned" for item in items
                ),
                "timing_uncertain": len(timed) != len(items),
                "suspected_repetition": any(
                    "suspected_repetition" in item["flags"] for item in items
                ),
                "words": [
                    {
                        "source_segment_id": item["id"],
                        "characters": list(bounds),
                        "speaker_id": item["speaker"],
                        "speaker_state": item["state"],
                        "grouping_basis": item["basis"],
                        **(
                            {"timing": item["uncertainty"]}
                            if item["uncertainty"]
                            else {}
                        ),
                        **({"flags": item["flags"]} if item["flags"] else {}),
                    }
                    for item, bounds in zip(items, offsets)
                ],
            }
        )
    if len({row["segment_id"] for row in output}) != len(output):
        raise RepresentationError("Span identifier collision.")
    return output


def build_evidence(rows, version=LEGACY, *, asr=None, turns=None, interval=None):
    """Single selector. Legacy stays the default and ignores the sidecars."""
    if version == LEGACY:
        if interval is not None:
            rows = [
                row
                for row in rows
                if isinstance(row.get("start_seconds"), (int, float))
                and interval[0] <= row["start_seconds"] < interval[1]
            ]
        return evidence_rows(rows)
    if version == CORRECTED:
        return corrected_rows(rows, asr, turns, interval=interval)
    raise RepresentationError(f"Unknown representation {version!r}.")


def load_saved(transcript):
    """Read a saved transcript with its verified timing and speaker sidecars."""
    transcript = Path(transcript)
    asr_path, turns_path = sidecar_paths(transcript)
    payloads = {
        name: path.read_bytes()
        for name, path in (
            ("transcript", transcript),
            ("asr", asr_path),
            ("diarization", turns_path),
        )
    }
    return {
        "rows": json.loads(payloads["transcript"])["segments"],
        "asr": json.loads(payloads["asr"]),
        "turns": json.loads(payloads["diarization"])["activities"],
        "sha256": {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in payloads.items()
        },
        "paths": {
            "transcript": transcript,
            "asr": asr_path,
            "diarization": turns_path,
        },
    }


def representation_metrics(rows, evidence, *, asr, interval=None, chunk_spans=None):
    """Compare any evidence list with the decoder sequence of its source words."""
    reference = ordered_units(rows, asr)
    if interval is not None:
        low, high = interval
        reference = [
            item
            for item in reference
            if (
                at := item["start"]
                if item["uncertainty"] is None
                else item["uncertainty"]["raw_start_seconds"]
            )
            is not None
            and low <= at < high
        ]
    position = {item["id"]: index for index, item in enumerate(reference)}
    covered = [word for row in evidence for word in row["source_segment_ids"]]
    owner = {
        word: index
        for index, row in enumerate(evidence)
        for word in row["source_segment_ids"]
    }
    # Displaced: emitted after a word that the decoder produced later.
    displaced, latest = [], -1
    for word in covered:
        if word.startswith("unassignable-") and position.get(word, latest) < latest:
            displaced.append(word)
        latest = max(latest, position.get(word, -1))
    group_of = [
        number for number, size in enumerate(chunk_spans or ()) for _ in range(size)
    ]
    if group_of and len(group_of) != len(evidence):
        raise RepresentationError("Chunk sizes do not match the evidence.")
    across_chunks = []

    def chunk_break(left, right):
        return bool(group_of) and group_of[owner[left]] != group_of[owner[right]]

    texts = [item["text"] for item in reference]
    broken_lexical, broken_numeric = [], []
    spaced = 0
    for index in range(1, len(reference)):
        left, right = reference[index - 1]["id"], reference[index]["id"]
        if left not in owner or right not in owner:
            continue
        numeric = has_digit(texts[index - 1]) or has_digit(texts[index])
        if lexical_join(texts[index - 1], texts[index]):
            joined = texts[index - 1].strip() + texts[index].strip()
            if owner[left] != owner[right]:
                (broken_numeric if numeric else broken_lexical).append(joined)
                if numeric and chunk_break(left, right):
                    across_chunks.append(joined)
            elif joined not in evidence[owner[left]]["text"]:
                spaced += 1
        elif owner[left] != owner[right] and numeric_join(texts, index):
            joined = texts[index - 1].strip() + " | " + texts[index].strip()
            broken_numeric.append(joined)
            if chunk_break(left, right):
                across_chunks.append(joined)
    single = [row for row in evidence if len(row["source_segment_ids"]) == 1]
    return {
        "spans": len(evidence),
        "source_words": len(reference),
        "covered_words": len(set(covered) & set(position)),
        "missing_words": len(set(position) - set(covered)),
        "duplicated_words": len(covered) - len(set(covered)),
        "untimed_words": sum(item["start"] is None for item in reference),
        "displaced_untimed_words": len(displaced),
        "order_inversions": sum(
            position[a] > position[b]
            for a, b in zip(covered, covered[1:])
            if a in position and b in position
        ),
        "isolated_spans": len(single),
        "isolated_by_state": {
            state: sum(row["speaker_state"] == state for row in single)
            for state in sorted({row["speaker_state"] for row in single})
        },
        "broken_numeric": broken_numeric,
        "broken_numeric_across_chunks": across_chunks if group_of else None,
        "broken_lexical": broken_lexical,
        "inserted_spaces": spaced,
        "suspected_repetition_words": sum(
            "suspected_repetition" in word.get("flags", ())
            for row in evidence
            for word in row.get("words", ())
        ),
    }
