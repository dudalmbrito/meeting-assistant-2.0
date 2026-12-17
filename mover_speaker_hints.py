"""Suggest names and roles for anonymous speakers from what they say.

Deterministic, no model. A suggestion needs a literal cue in the transcript:
the speaker introduces themself ("I'm Laura", "eu sou a relatora"), or the
previous speaker explicitly hands over the floor ("passo a palavra à Renata")
right before this speaker talks. Being addressed by a role ("como designer,
você vai...") never names the speaker, because that is attribution by
proximity. A suggestion is never applied on its own: the user confirms it.
"""

import re

from mover_product import edge_words_removed

QUOTE_LIMIT = 200
HANDOVER_SECONDS = 15
ROLE_LOOKAHEAD = 2

# Capitalized words that start sentences or fill speech, never names.
BLOCKED = {
    word.casefold()
    for word in (
        "I", "OK", "Okay", "Sorry", "Here", "Just", "Not", "Going", "Sure",
        "Fine", "Glad", "Happy", "Afraid", "Also", "So", "The", "A", "An",
        "Um", "Uh", "Yeah", "Yes", "No", "Hi", "Hello", "Well", "Now", "Right",
        "Alright", "Please", "Thanks", "Thank", "Oh", "But", "And", "Then",
        "Great", "Good", "Cool", "Perfect", "Everyone", "Everybody", "Guys",
        "Bem", "Aqui", "Só", "Muito", "Também", "Então", "Bom", "Boa", "Agora",
        "Mas", "E", "Por", "Obrigado", "Obrigada", "Sim", "Não", "Certo",
        "Pois", "Olá", "Oi", "Gente", "Pessoal", "Senhor", "Senhora",
        "Senhores", "Senhoras", "Isso", "Ele", "Ela", "Eu", "Você", "O", "Os",
        "As", "Um", "Uma",
    )
}
PARTICLES = {"da", "das", "de", "do", "dos", "e", "van", "von", "del"}
CAPITALIZED = re.compile(r"[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ'’-]+")

# Closed list of roles, longest first, with the Portuguese display label.
ROLES = (
    ("user interface designer", "Designer de interface"),
    ("industrial designer", "Designer industrial"),
    ("interface designer", "Designer de interface"),
    ("project manager", "Gerente de projeto"),
    ("gerente de projetos", "Gerente de projeto"),
    ("gerente de projeto", "Gerente de projeto"),
    ("marketing expert", "Marketing"),
    ("marketing", "Marketing"),
    ("presidente", "Presidente"),
    ("relatora", "Relatora"),
    ("relator", "Relator"),
    ("secretária", "Secretária"),
    ("secretário", "Secretário"),
    ("coordenadora", "Coordenadora"),
    ("coordenador", "Coordenador"),
    ("moderadora", "Moderadora"),
    ("moderador", "Moderador"),
    ("facilitadora", "Facilitadora"),
    ("facilitador", "Facilitador"),
    ("diretora", "Diretora"),
    ("diretor", "Diretor"),
    ("gerente", "Gerente"),
    ("designer", "Designer"),
)
ROLE_LABELS = dict(ROLES)
ROLE = r"(?P<role>" + "|".join(re.escape(role) for role, _ in ROLES) + r")(?![\w-])"
ARTICLE = r"(?:(?:the|your|our|a|an|o|a)\s+)?"
I_AM = r"(?:i'm|i’m|i am)"

NAME_INTRO = re.compile(
    r"(?<![\w'’])(?:" + I_AM + r"|my name is|this is|eu sou (?:o|a)|meu nome é"
    r"|aqui é (?:o|a)|me chamo)\s+",
    re.IGNORECASE,
)
ROLE_INTRO = re.compile(
    r"(?<![\w'’])(?:"
    + I_AM
    + r"\s+(?:supposed to be\s+|going to be\s+)?"
    + ARTICLE
    + r"|i'll be\s+(?:the\s+)?|i’ll be\s+(?:the\s+)?|i will be\s+(?:the\s+)?"
    r"|eu sou (?:o|a)\s+|sou (?:o|a)\s+)"
    + ROLE,
    re.IGNORECASE,
)
ROLE_AS = re.compile(
    r"(?<![\w'’])(?:as\s+(?:the\s+)?" + ROLE + r",\s*i\b|como\s+"
    + ROLE.replace("role>", "role2>")
    + r",\s*eu\b)",
    re.IGNORECASE,
)
# A role right after the name: "Laura, and I'm the project manager", "Renata, relatora".
ROLE_AFTER_NAME = re.compile(
    r"\s*,?\s*(?:(?:and|e)\s+)?(?:(?:" + I_AM + r"|eu sou|sou)\s+)?"
    r"(?:supposed to be\s+|going to be\s+)?" + ARTICLE + ROLE,
    re.IGNORECASE,
)
# "I'm Laura, and I'm" with the role in the speaker's next turn.
DANGLING = re.compile(
    r"\s*,?\s*(?:and|e)\s+(?:" + I_AM + r"|sou|eu sou)\s*(?:the|o|a)?\s*[.,…-]*\s*$",
    re.IGNORECASE,
)
ROLE_AT_START = re.compile(r"\s*" + ARTICLE + ROLE, re.IGNORECASE)

# Name after the cue: "passo a palavra à Renata", "over to you, Ana".
HANDOVER_BEFORE = re.compile(
    r"(?<![\w'’])(?:passo a palavra (?:a|à|ao|para)\s+(?:(?:o|a)\s+)?"
    r"|com a palavra,?\s+(?:o|a)\s+|over to you,?\s+)",
    re.IGNORECASE,
)
# Name before the cue: "Renata, pode falar", "Ana, go ahead".
HANDOVER_AFTER = re.compile(
    r"\s*,\s*(?:a palavra é sua|pode falar|por favor|go ahead|your turn)\b",
    re.IGNORECASE,
)
NAME_BEFORE = re.compile(
    r"(?<![\w'’])((?:[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ'’-]+\s+(?:(?:da|das|de|do|dos|e)\s+)?){0,2}"
    r"[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ'’-]+)$"
)


def proper_name(text, start, *, leading_blocked_ok=False):
    """Up to three capitalized words at text[start:], or None. Case-sensitive."""
    words, position = [], start
    while len(words) < 3:
        match = CAPITALIZED.match(text, position)
        if not match:
            break
        words.append(match.group())
        position = match.end()
        gap = re.match(r" (?:(?:da|das|de|do|dos|e) )?", text[position:])
        if not gap or not CAPITALIZED.match(text, position + gap.end()):
            break
        if gap.group().strip():
            words.append(gap.group().strip())
        position += gap.end()
    while words and leading_blocked_ok and words[0].casefold() in BLOCKED:
        words.pop(0)
    while words and words[-1].casefold() in PARTICLES:
        words.pop()
    if not words or words[0].casefold() in BLOCKED:
        return None, start
    kept = []
    for word in words:
        if word.casefold() in BLOCKED:
            break
        kept.append(word)
    while kept and kept[-1].casefold() in PARTICLES:
        kept.pop()
    if not kept:
        return None, start
    name = " ".join(kept)
    return name, text.index(name, start) + len(name)


def quote_around(text, start, end):
    """A literal excerpt of at most QUOTE_LIMIT characters around a cue."""
    room = max(0, QUOTE_LIMIT - (end - start))
    left = max(0, start - room // 2)
    right = min(len(text), end + (room - (start - left)))
    if left > 0:
        space = text.find(" ", left, start)
        left = space + 1 if space != -1 else left
    if right < len(text):
        space = text.rfind(" ", end, right)
        right = space if space != -1 else right
    return text[left:right].strip()[:QUOTE_LIMIT]


def word_span(word):
    span = word.get("characters")
    if isinstance(span, str):
        span = span.split()
    try:
        start, end = (int(value) for value in span)
    except (TypeError, ValueError):
        return None
    return start, end


def edge_spans(turn, speaker):
    """Character spans of tolerated edge words, or None if the turn is unusable.

    A turn marked uncertain is still usable when its only doubt is a few words
    the diarizer partly covered at a turn edge: the rule and limits of
    mover_product.edge_words_removed, which the minutes use for evidence.
    Overlap, a speaker change or a missing word position keep it out."""
    if not turn.get("attribution_uncertain"):
        return []
    words = turn.get("words") or []
    rows = {
        str(word.get("source_segment_id") or index): word
        for index, word in enumerate(words)
    }
    ids = list(rows)
    kept = edge_words_removed(ids, rows)
    if not ids or kept == ids:
        return None
    if any(rows[i].get("speaker_id") != speaker for i in kept):
        return None
    spans = [word_span(rows[i]) for i in ids if i not in kept]
    return None if None in spans else spans


def blocks(turns):
    """Join consecutive turns of one speaker. Uncertain turns break a block."""
    result = []
    for turn in turns:
        speaker = turn.get("speaker_id")
        text = turn.get("text")
        segment = str(turn.get("segment_id") or "")
        eligible = (
            bool(speaker)
            and isinstance(text, str)
            and turn.get("speaker_state") == "assigned"
            and not segment.startswith("import-")
        )
        edges = edge_spans(turn, speaker) if eligible else None
        eligible = eligible and edges is not None
        stripped = text.strip() if isinstance(text, str) else ""
        lead = len(text) - len(text.lstrip()) if isinstance(text, str) else 0
        previous = result[-1] if result else None
        if (
            eligible
            and previous
            and previous["eligible"]
            and previous["speaker_id"] == speaker
        ):
            joined = previous["text"].rstrip()
            offset = len(joined) + 1 - lead
            previous["text"] = joined + " " + stripped
            previous["edges"].extend((s + offset, e + offset) for s, e in edges)
            previous["segment_ids"].append(segment)
            if turn.get("end_seconds") is not None:
                previous["end_seconds"] = turn["end_seconds"]
            continue
        result.append(
            {
                "speaker_id": speaker,
                "eligible": eligible,
                "text": stripped,
                "edges": [(s - lead, e - lead) for s, e in edges or []],
                "segment_ids": [segment],
                "start_seconds": turn.get("start_seconds"),
                "end_seconds": turn.get("end_seconds"),
            }
        )
    return result


def on_edge(block, start, end):
    """True when a name or role at block text [start, end) touches an edge word."""
    return any(s < end and e > start for s, e in block["edges"])


def suggestion(name, role, kind, block, start, end, extra_ids=()):
    if not name and not role:
        return None
    quote = quote_around(block["text"], start, end)
    if not quote or quote not in block["text"]:
        return None
    return {
        "name": name,
        "role": ROLE_LABELS[role.casefold()] if role else None,
        "kind": kind,
        "confidence": "alta" if kind == "autoapresentacao" else "media",
        "quote": quote,
        "segment_ids": list(dict.fromkeys([*block["segment_ids"], *extra_ids])),
        "start_seconds": block["start_seconds"],
    }


def role_later(all_blocks, index):
    """The role that opens one of the speaker's next ROLE_LOOKAHEAD blocks."""
    speaker, seen = all_blocks[index]["speaker_id"], 0
    for later in all_blocks[index + 1 :]:
        if later["speaker_id"] != speaker or not later["eligible"]:
            continue
        seen += 1
        match = ROLE_AT_START.match(later["text"])
        if match:
            if on_edge(later, match.start("role"), match.end("role")):
                return None, None
            return match["role"], later
        if seen >= ROLE_LOOKAHEAD:
            break
    return None, None


def introductions(all_blocks, index):
    block = all_blocks[index]
    text, found = block["text"], []
    for cue in NAME_INTRO.finditer(text):
        name, end = proper_name(text, cue.end())
        if not name:
            continue
        role, role_end, extra = None, end, ()
        after = ROLE_AFTER_NAME.match(text, end)
        if after:
            role, role_end = after["role"], after.end()
            if on_edge(block, after.start("role"), after.end("role")):
                role = None
        elif DANGLING.match(text, end):
            role, later = role_later(all_blocks, index)
            extra = later["segment_ids"] if later else ()
        if on_edge(block, end - len(name), end):
            name = None
        item = suggestion(
            name, role, "autoapresentacao", block, cue.start(), role_end, extra
        )
        if item:
            found.append(item)
    for pattern in (ROLE_INTRO, ROLE_AS):
        for cue in pattern.finditer(text):
            group = "role" if cue.groupdict().get("role") else "role2"
            role = cue[group]
            if on_edge(block, cue.start(group), cue.end(group)):
                continue
            item = suggestion(None, role, "autoapresentacao", block, cue.start(), cue.end())
            if item:
                found.append(item)
    return found


def handovers(all_blocks, index):
    block = all_blocks[index]
    following = all_blocks[index + 1] if index + 1 < len(all_blocks) else None
    if (
        not following
        or not following["eligible"]
        or following["speaker_id"] == block["speaker_id"]
    ):
        return None, []
    reference = block["end_seconds"]
    if reference is None:
        reference = block["start_seconds"]
    begins = following["start_seconds"]
    if (
        reference is None
        or begins is None
        or not 0 <= begins - reference <= HANDOVER_SECONDS
    ):
        return None, []
    text, found = block["text"], []
    for cue in HANDOVER_BEFORE.finditer(text):
        name, end = proper_name(text, cue.end())
        if name and not on_edge(block, end - len(name), end):
            found.append((name, cue.start(), end))
    for cue in HANDOVER_AFTER.finditer(text):
        match = NAME_BEFORE.search(text[: cue.start()])
        if not match:
            continue
        name, end = proper_name(text, match.start(), leading_blocked_ok=True)
        if name and not on_edge(block, end - len(name), end):
            found.append((name, match.start(), cue.end()))
    items = [
        suggestion(name, None, "passagem", block, start, end)
        for name, start, end in found
    ]
    return following["speaker_id"], [item for item in items if item]


def deduplicated(items):
    items = sorted(
        items, key=lambda item: (item["kind"] != "autoapresentacao", item["start_seconds"] or 0)
    )
    kept, seen = [], set()
    for item in items:
        key = (item["name"], item["role"])
        if key in seen or (item["name"] is None and item["role"] is None):
            continue
        seen.add(key)
        kept.append(item)
    names_with_role = {item["name"] for item in kept if item["name"] and item["role"]}
    roles_with_name = {item["role"] for item in kept if item["name"] and item["role"]}
    return [
        item
        for item in kept
        if not (item["role"] is None and item["name"] in names_with_role)
        and not (item["name"] is None and item["role"] in roles_with_name)
    ]


def speaker_suggestions(turns):
    """{"suggestions": {speaker_id: [suggestion, ...]}, "conflicts": [...]}."""
    all_blocks = blocks(turns or [])
    found = {}
    for index, block in enumerate(all_blocks):
        if not block["eligible"]:
            continue
        found.setdefault(block["speaker_id"], []).extend(introductions(all_blocks, index))
        target, items = handovers(all_blocks, index)
        if target:
            found.setdefault(target, []).extend(items)
    found = {speaker: deduplicated(items) for speaker, items in found.items()}

    conflicts = []
    for field, kind in (("name", "nome"), ("role", "papel")):
        owners = {}
        for speaker, items in found.items():
            for item in items:
                if item[field]:
                    owners.setdefault(item[field].casefold(), (item[field], set()))[1].add(speaker)
        for value, speakers in owners.values():
            if len(speakers) < 2:
                continue
            conflicts.append({"type": kind, "value": value, "speakers": sorted(speakers)})
            for speaker in speakers:
                for item in found[speaker]:
                    if item[field] and item[field].casefold() == value.casefold():
                        item[field] = None
        found = {speaker: deduplicated(items) for speaker, items in found.items()}
    return {
        "suggestions": {speaker: items for speaker, items in sorted(found.items()) if items},
        "conflicts": conflicts,
    }
