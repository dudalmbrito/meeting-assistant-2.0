"""Revision-bound local minutes translation, retaining the source evidence."""

import copy
import json
import logging
import re

from mover_minutes import OutputLimit, minutes_server, object_schema
from mover_mvp import CONTEXT, HEADROOM, RESERVED
from mover_product import read_json, write_json
from mover_release_minutes import deployment

LANG = {
    "português": "Brazilian Portuguese",
    "English": "English",
    "中文": "Simplified Chinese",
}
KEYS = {
    "titulo",
    "resumo",
    "fatos",
    "riscos",
    "decisoes",
    "propostas",
    "proximos_passos",
    "pendencias",
    "tarefa",
    "text",
}
NUMBERS = re.compile(r"\d+(?:[.,:/-]\d+)*")
CJK_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
CJK_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
CJK_NUMBER = re.compile("[零〇一二两三四五六七八九十百千万]+")
ARTICLE_ONE = frozenset({1.0})
# More unresolved fields than this fails the language instead of shipping it.
MAX_UNRESOLVED_SHARE = 0.25
log = logging.getLogger("meeting_assistant")


class TranslationRejected(ValueError):
    """A generated translation failed a fidelity check; ``check`` names which."""

    def __init__(self, check, detail=""):
        super().__init__(
            "Translation rejected: " + check + (f" ({detail})" if detail else "")
        )
        self.check = check
        self.detail = detail


def failure_reason(exc):
    """Classify a failure for the state file and the log, without meeting text."""
    if isinstance(exc, TranslationRejected):
        return {"reason": exc.check, "detail": exc.detail}
    if isinstance(exc, OutputLimit):
        return {"reason": "output_limit"}
    if isinstance(exc, json.JSONDecodeError):
        return {"reason": "json"}
    if isinstance(exc, TimeoutError):
        return {"reason": "timeout"}
    if isinstance(exc, (RuntimeError, OSError)):
        return {"reason": "runtime", "detail": type(exc).__name__}
    return {"reason": "error", "detail": type(exc).__name__}


def _cjk_value(text):
    total, section, digit = 0, 0, None
    for char in text:
        if char in CJK_DIGITS:
            digit = CJK_DIGITS[char]
        elif char == "万":
            total += (section + (digit or 0)) * 10000
            section, digit = 0, None
        else:
            section += (1 if digit is None else digit) * CJK_UNITS[char]
            digit = None
    return total + section + (digit or 0)


def _part_values(part):
    """Candidate values of one number, accepting both decimal conventions."""
    if "." in part and "," in part:
        decimal = "." if part.rfind(".") > part.rfind(",") else ","
        whole = part.replace("," if decimal == "." else ".", "")
        return {float(whole.replace(decimal, "."))}
    separator = "." if "." in part else "," if "," in part else None
    if separator is None:
        return {float(part)}
    pieces = part.split(separator)
    values = set()
    if all(len(piece) == 3 for piece in pieces[1:]) and 1 <= len(pieces[0]) <= 3:
        values.add(float("".join(pieces)))  # thousands grouping: 2.400 / 2,400
    if len(pieces) == 2:
        values.add(float(pieces[0] + "." + pieces[1]))  # decimal: 3.5 / 3,5
    return values or {float("".join(pieces))}


def number_values(text):
    """Locale-neutral numbers of a text, each as a set of acceptable values.

    ``2.400``, ``2,400`` and ``2400`` match; ``3.5`` matches ``3,5``; simple
    Chinese numerals such as ``六`` or ``十一`` match their digits. Dates,
    times and ranges keep their structure (``10:30`` only matches ``10:30``).
    """
    found = []
    for token in NUMBERS.findall(text):
        parts = re.split(r"[:/-]", token)
        if len(parts) > 1:
            found.append({tuple(min(_part_values(p)) for p in parts)})
        else:
            found.append(_part_values(token))
    for token in CJK_NUMBER.findall(text):
        # A lone 一 is usually an article ("一个"), so it may match a source 1
        # but is never reported as an added number.
        if token == "一":
            found.append(ARTICLE_ONE)
        elif any(char in CJK_DIGITS for char in token) or len(token) > 1:
            found.append({float(_cjk_value(token))})
    return found


def missing_numbers(source, output):
    """Source numbers absent from the output; extra output numbers are allowed
    (``six`` becoming ``6`` is fine) but are reported for review."""
    remaining = number_values(output)
    missing = []
    for values in number_values(source):
        match = next((i for i, cand in enumerate(remaining) if cand & values), None)
        if match is None:
            missing.append(values)
        else:
            remaining.pop(match)
    return missing, [values for values in remaining if values is not ARTICLE_ONE]


def translation_fields(ata):
    def visit(value, key=None):
        if isinstance(value, dict):
            for field, item in value.items():
                if field not in {
                    "evidence",
                    "literal_quotes",
                    "meta",
                    "human_review",
                    "model_runtime",
                    "speaker_names",
                }:
                    yield from visit(item, field)
        elif isinstance(value, list):
            for item in value:
                yield from visit(item, key)
        elif isinstance(value, str) and key in KEYS and value.strip():
            yield value

    return list(dict.fromkeys(visit(ata)))


def apply_translation(ata, replacements, target):
    result = copy.deepcopy(ata)

    def visit(value, key=None):
        if isinstance(value, dict):
            return {
                field: item
                if field
                in {
                    "evidence",
                    "literal_quotes",
                    "meta",
                    "human_review",
                    "model_runtime",
                    "speaker_names",
                }
                else visit(item, field)
                for field, item in value.items()
            }
        if isinstance(value, list):
            return [visit(item, key) for item in value]
        return (
            replacements.get(value, value)
            if isinstance(value, str) and key in KEYS
            else value
        )

    result = visit(result)
    result["meta"] = {**result.get("meta", {}), "idioma": target}
    result["publication_status"] = "draft"
    result["semantic_review_status"] = "unreviewed"
    result.pop("human_review", None)
    result["translation_status"] = "unreviewed"
    return result


def check_field(source, output, protected):
    """Raise TranslationRejected unless ``output`` is a faithful rendering."""
    if not isinstance(output, str) or not output.strip():
        raise TranslationRejected("empty")
    missing, _ = missing_numbers(source, output)
    if missing:
        raise TranslationRejected("numeric_mismatch", f"{len(missing)} missing")
    if any(
        name in source and source.count(name) != output.count(name)
        for name in protected
    ):
        raise TranslationRejected("participant_changed")


def translate(server, ata, target, *, done=None, checkpoint=lambda done: None):
    """Translate every text field of ``ata``.

    Each group is tried once; rejected fields are retried together with the
    reason, then one by one. A field that still fails keeps its original text
    and is listed in ``translation_review`` so one bad field cannot discard the
    whole language. ``done`` holds fields validated by an earlier attempt and
    ``checkpoint`` persists progress after each group.
    """
    values = translation_fields(ata)
    protected = (
        set((ata.get("speaker_names") or {}).values())
        | set((ata.get("speaker_labels") or {}).values())
        | {item.get("responsavel") for item in ata.get("acoes", [])}
    )
    protected = {name for name in protected if isinstance(name, str) and name.strip()}
    if target not in LANG:
        raise ValueError("Unsupported translation language.")
    translated = dict(done or {})
    review = []
    schema = object_schema(
        {
            "items": {
                "type": "array",
                "items": object_schema(
                    {"id": {"type": "integer"}, "text": {"type": "string"}}
                ),
            }
        }
    )

    def messages(group, feedback=None):
        system = (
            f"Translate each supplied text into {LANG[target]}. Keep exact numbers, "
            "dates, names, uncertainty and distinctions. Do not summarize or add "
            "facts. Return each ID exactly once."
        )
        if feedback:
            system += (
                f" A previous answer was rejected ({feedback}). Copy every number "
                "with the same digits as the source text, keep every name as "
                "written and return every ID."
            )
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(
                    [{"id": i, "text": t} for i, t in group], ensure_ascii=False
                ),
            },
        ]

    def attempt(group, feedback=None):
        """Return (accepted {id: text}, rejected {id: check})."""
        try:
            raw, _ = server.generate(messages(group, feedback), schema)
            items = json.loads(raw)["items"]
            if not isinstance(items, list):
                raise TranslationRejected("json")
        except (json.JSONDecodeError, KeyError, TypeError):
            return {}, {i: "json" for i, _ in group}
        except ValueError as exc:
            if isinstance(exc, (TranslationRejected, OutputLimit)):
                return {}, {i: failure_reason(exc)["reason"] for i, _ in group}
            raise
        index = dict(group)
        accepted, rejected = {}, {}
        for row in items:
            if not isinstance(row, dict) or row.get("id") not in index:
                continue
            ident = row["id"]
            try:
                check_field(index[ident], row.get("text"), protected)
            except TranslationRejected as exc:
                rejected.setdefault(ident, exc.check)
                continue
            accepted.setdefault(ident, row["text"])
        for ident in index:
            if ident not in accepted:
                rejected.setdefault(ident, "binding")
        return accepted, rejected

    pending = [(i, t) for i, t in enumerate(values) if t not in translated]
    groups = []
    current = []
    for item in pending:
        proposed = current + [item]
        if (
            len(proposed) > 8
            or server.tokens(messages(proposed)) > CONTEXT - RESERVED - HEADROOM
        ):
            if current:
                groups.append(current)
            current = [item]
            if server.tokens(messages(current)) > CONTEXT - RESERVED - HEADROOM:
                raise TranslationRejected("too_large", "field exceeds context")
        else:
            current = proposed
    if current:
        groups.append(current)
    if len(groups) > 48:
        raise TranslationRejected("too_many_calls", f"{len(groups)} groups")

    for number, group in enumerate(groups, 1):
        accepted, rejected = attempt(group)
        if rejected:
            retry = [(i, t) for i, t in group if i in rejected]
            again, rejected = attempt(retry, min(rejected.values()))
            accepted.update(again)
        for ident in list(rejected):
            alone, failed = attempt([(ident, values[ident])], rejected[ident])
            if alone:
                accepted.update(alone)
                rejected.pop(ident)
            else:
                rejected[ident] = failed[ident]
        for ident, text in accepted.items():
            translated[values[ident]] = text
        for ident, check in rejected.items():
            review.append({"field": ident, "check": check})
            log.warning(
                "Translation %s: field %d kept in the original language (%s).",
                target,
                ident,
                check,
            )
        checkpoint(dict(translated))
        log.info(
            "Translation %s: group %d/%d, %d accepted, %d unresolved.",
            target,
            number,
            len(groups),
            len(accepted),
            len(rejected),
        )
    if review and len(review) > max(2, MAX_UNRESOLVED_SHARE * len(values)):
        checks = sorted({row["check"] for row in review})
        raise TranslationRejected(
            checks[0] if len(checks) == 1 else "validation",
            f"{len(review)}/{len(values)} fields unresolved: {', '.join(checks)}",
        )
    for source in values:
        if source in translated:
            output = translated[source]
            _, added = missing_numbers(source, output)
            if added:
                review.append({"field": values.index(source), "check": "numbers_added"})
    result = apply_translation(ata, translated, target)
    result["translation_review"] = review
    return result


def cache_path(files, revision, target):
    if target not in LANG or revision not in files.revisions():
        raise ValueError("Invalid translation binding.")
    return files.file(
        "translation-"
        + revision
        + "-"
        + {"português": "pt", "English": "en", "中文": "zh"}[target]
        + ".json"
    )


def cached(files, revision, target):
    try:
        record = read_json(cache_path(files, revision, target))
    except (OSError, ValueError):
        return None
    if (
        record
        and record.get("source_revision", revision) == revision
        and record.get("edit_token") == files.edits()["token"]
        and isinstance(record.get("minutes"), dict)
    ):
        return record["minutes"]
    return None


def translation_status(files, revision):
    if not revision:
        return {}
    ata = files.original(revision) or {}
    canonical = (ata.get("meta") or {}).get("idioma")
    try:
        state = read_json(files.file(f"translation-state-{revision}.json"), {})
    except (OSError, ValueError):
        state = {}
    active = state.get("edit_token") == files.edits()["token"]
    result = {}
    for target in LANG:
        if target == canonical:
            result[target] = {"state": "canonical"}
        elif cached(files, revision, target) is not None:
            result[target] = {"state": "ready"}
        else:
            previous = state.get("languages", {}).get(target, {}) if active else {}
            result[target] = (
                previous
                if previous.get("state") in ("queued", "generating", "failed")
                else {"state": "missing"}
            )
    return result


def save_translation_state(files, revision, states, token):
    write_json(
        files.file(f"translation-state-{revision}.json"),
        {
            "schema_version": 1,
            "source_revision": revision,
            "edit_token": token,
            "languages": states,
        },
    )


def cache_output(files, revision, target, token, output):
    if token != files.edits()["token"]:
        raise ValueError("Source edits changed during translation.")
    write_json(
        cache_path(files, revision, target),
        {
            "schema_version": 1,
            "edit_token": token,
            "source_revision": revision,
            "minutes": output,
        },
    )


def partial_path(files, revision, target):
    return files.file(
        "translation-partial-"
        + revision
        + "-"
        + {"português": "pt", "English": "en", "中文": "zh"}[target]
        + ".json"
    )


def load_partial(files, revision, target, token):
    try:
        record = read_json(partial_path(files, revision, target))
    except (OSError, ValueError):
        return {}
    if (
        record
        and record.get("edit_token") == token
        and isinstance(record.get("fields"), dict)
    ):
        return record["fields"]
    return {}


def save_partial(files, revision, target, token, fields):
    write_json(
        partial_path(files, revision, target),
        {
            "schema_version": 1,
            "source_revision": revision,
            "edit_token": token,
            "fields": fields,
        },
    )


def prepare_languages(
    files, revision, work, cancel, notify=lambda: None, *, server_factory=None
):
    """Prepare every missing language with one supervised shared model lifecycle."""
    from mover_mvp import Cancelled

    server_factory = server_factory or minutes_server
    token = files.edits()["token"]
    ata = files.display(revision)
    states = translation_status(files, revision)
    targets = [
        target
        for target, value in states.items()
        if value["state"] not in ("canonical", "ready")
    ]
    if not targets:
        return states
    for target in targets:
        states[target] = {"state": "queued"}
    save_translation_state(files, revision, states, token)
    notify()
    try:
        profile, _, record = deployment(verify_bytes=True)
        with server_factory(
            work, cancel, 0.1, alternate=record, measure=True, profile=profile
        ) as server:
            for target in targets:
                if cancel.is_set():
                    raise Cancelled()
                states[target] = {"state": "generating"}
                save_translation_state(files, revision, states, token)
                notify()
                try:
                    output = translate(
                        server,
                        ata,
                        target,
                        done=load_partial(files, revision, target, token),
                        checkpoint=lambda fields, target=target: save_partial(
                            files, revision, target, token, fields
                        ),
                    )
                    cache_output(files, revision, target, token, output)
                    states[target] = {"state": "ready"}
                    if output.get("translation_review"):
                        states[target]["review_fields"] = len(
                            output["translation_review"]
                        )
                    try:
                        partial_path(files, revision, target).unlink(missing_ok=True)
                    except (OSError, ValueError):
                        pass
                except Cancelled:
                    raise
                except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                    states[target] = {"state": "failed", **failure_reason(exc)}
                    log.warning(
                        "Translation %s failed: %s %s",
                        target,
                        states[target]["reason"],
                        states[target].get("detail", ""),
                    )
                save_translation_state(files, revision, states, token)
                notify()
    except Exception as exc:
        reason = failure_reason(exc)
        log.warning(
            "Translation preparation stopped: %s %s",
            reason["reason"],
            reason.get("detail", ""),
        )
        for target in targets:
            if states[target]["state"] not in ("ready", "failed"):
                states[target] = {"state": "failed", **reason}
        save_translation_state(files, revision, states, token)
        notify()
    return states


def generate_cached(files, revision, target, work, cancel):
    old = cached(files, revision, target)
    if old is not None:
        return old
    prepare_languages(files, revision, work, cancel)
    output = cached(files, revision, target)
    if output is None:
        raise ValueError("Translation was not prepared.")
    return output
