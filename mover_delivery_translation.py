"""Revision-bound local minutes translation, retaining the source evidence."""

import copy
import json
import re

from mover_mvp import CONTEXT, RESERVED, HEADROOM
from mover_minutes import object_schema, minutes_server
from mover_release_minutes import deployment
from mover_product import read_json, write_json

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


def translate(server, ata, target):
    values = translation_fields(ata)
    protected = set(ata.get("speaker_names", {}).values()) | {
        item.get("responsavel") for item in ata.get("acoes", [])
    }
    protected = {name for name in protected if isinstance(name, str) and name.strip()}
    if target not in LANG:
        raise ValueError("Unsupported translation language.")
    translated = {}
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

    def messages(group):
        return [
            {
                "role": "system",
                "content": f"Translate each supplied text into {LANG[target]}. Keep exact numbers, dates, names, uncertainty and distinctions. Do not summarize or add facts. Return each ID exactly once.",
            },
            {
                "role": "user",
                "content": json.dumps(
                    [{"id": i, "text": t} for i, t in group], ensure_ascii=False
                ),
            },
        ]

    groups = []
    current = []
    for item in enumerate(values):
        proposed = current + [item]
        if (
            len(proposed) > 8
            or server.tokens(messages(proposed)) > CONTEXT - RESERVED - HEADROOM
        ):
            if current:
                groups.append(current)
            current = [item]
            if server.tokens(messages(current)) > CONTEXT - RESERVED - HEADROOM:
                raise ValueError(
                    "Translation field requires review: too large for context."
                )
        else:
            current = proposed
    if current:
        groups.append(current)
    if len(groups) > 48:
        raise ValueError("Translation exceeds bounded call count.")
    for group in groups:
        raw, _ = server.generate(messages(group), schema)
        items = json.loads(raw)["items"]
        if len(items) != len(group) or {x["id"] for x in items} != {
            i for i, _ in group
        }:
            raise ValueError("Translation returned incomplete field bindings.")
        index = {i: t for i, t in group}
        for row in items:
            source = index[row["id"]]
            output = row["text"]
            if (
                not isinstance(output, str)
                or not output.strip()
                or sorted(NUMBERS.findall(source)) != sorted(NUMBERS.findall(output))
            ):
                raise ValueError("Translation changed a numeric expression.")
            if any(
                name in source and source.count(name) != output.count(name)
                for name in protected
            ):
                raise ValueError(
                    "Translation changed a registered participant or owner."
                )
            translated[source] = output
    return apply_translation(ata, translated, target)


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
    record = read_json(cache_path(files, revision, target))
    if record and record["edit_token"] == files.edits()["token"]:
        return record["minutes"]
    return None


def generate_cached(files, revision, target, work, cancel):
    old = cached(files, revision, target)
    if old is not None:
        return old
    token = files.edits()["token"]
    ata = files.display(revision)
    _, _, record = deployment(verify_bytes=True)
    with minutes_server(work, cancel, 0.1, alternate=record, measure=True) as server:
        output = translate(server, ata, target)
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
    return output
