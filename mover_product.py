"""Local product storage and presentation. Experiment artifacts are separate."""

import copy
import json
import os
import re
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

LANGUAGES = ("auto", "pt", "en", "zh")
SAFE_ID = re.compile(r"[^\W_][\w .-]{0,159}\Z")
REVISION = re.compile(r"[a-f0-9]{32}\Z")


def meeting_storage(config):
    configured = os.environ.get("MOVER_MEETING_DIR") or config.get("meeting_storage")
    if configured:
        folder = Path(configured).expanduser()
        if not folder.is_absolute():
            raise ValueError("Meeting storage must use an absolute path.")
    else:
        folder = (
            Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local/share")
            / "MOVER"
            / "meetings"
        )
    for parent in (folder, *folder.parents):
        if parent.is_symlink() or parent.is_junction():
            raise ValueError("Meeting storage cannot traverse a reparse point.")
    folder = folder.resolve()
    roots = (
        Path(__file__).resolve().parent,
        Path(os.environ.get("MOVER_ROOT", r"D:\MeetingAssistant")).resolve(),
    )
    if any(folder.is_relative_to(root) for root in roots) or any(
        (parent / ".git").exists() for parent in (folder, *folder.parents)
    ):
        raise ValueError(
            "Select meeting storage outside application and research checkouts."
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def storage_warning(folder):
    if os.name != "nt":
        return "Validação de permissões do Windows indisponível."
    script = (
        "$ErrorActionPreference='Stop'; "
        "$acl=Get-Acl -LiteralPath $env:MOVER_ACL_TARGET; "
        "$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
        "$allowed=@($sid,'S-1-5-18','S-1-5-32-544'); "
        "$rules=$acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]); "
        "$broad=@($rules | Where-Object { $_.AccessControlType -eq 'Allow' "
        " -and $_.IdentityReference.Value -notin $allowed "
        "-and $_.IdentityReference.Value -notmatch '^S-1-15-3-' }); "
        "if($broad.Count -gt 0){'BROAD'} else {'OK'}"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            env={**os.environ, "MOVER_ACL_TARGET": str(folder)},
            capture_output=True,
            timeout=8,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return "Não foi possível verificar as permissões da pasta de reuniões."
    if result.stdout.strip() != b"OK":
        return "A pasta de reuniões permite acesso a outras identidades. Revise as permissões com TI."
    return None


def atomic_bytes(path, body):
    path = Path(path)
    if path.is_symlink() or path.is_junction():
        raise ValueError("Cannot publish through a reparse point.")
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    pending = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        replace_with_retry(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def replace_with_retry(source, target, attempts=20, delay=0.05):
    """Replace ``target``, retrying Windows sharing violations.

    On Windows a rename onto a file that another thread is reading at that
    moment (for example the UI polling the translation state) fails with
    PermissionError. The reader finishes within milliseconds, so retry for
    about one second before giving up.
    """
    for attempt in range(attempts):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def write_json(path, value):
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2).encode())


def read_json(path, default=None, *, schema_versions=None):
    if path.is_symlink() or path.is_junction():
        raise ValueError("Cannot read through a reparse point.")
    if not path.is_file():
        return default
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError("Documento de reunião inválido.")
    version = document.get("schema_version", 1)
    maximum = (
        2
        if path.name.endswith(("transcript.json", "ata.json"))
        or "-minutes-" in path.name
        or "_minutes-" in path.name
        else 1
    )
    allowed = schema_versions if schema_versions is not None else range(1, maximum + 1)
    if type(version) not in (int, str) or version not in allowed:
        raise ValueError("Versão de documento não suportada.")
    return document


def meeting_id(stem):
    stem = re.sub(r"[^\w.-]+", "-", stem).strip(".-_")[:64]
    return f"{stem or 'meeting'}_{uuid.uuid4().hex}"


def turn_groups(rows, *, merge=True):
    groups = []
    for row in rows:
        start, end = row.get("start_seconds"), row.get("end_seconds")
        speaker = row.get("speaker_id")
        state = row.get("speaker_state")
        language = row.get("language_code") or "?"
        text = row["text"]
        key = (speaker, state, language)
        if (
            merge
            and groups
            and start is not None
            and end is not None
            and groups[-1][2] is not None
            and groups[-1][0] == key
            and -0.05 <= start - groups[-1][2] <= 0.75
            and end - groups[-1][1] <= 30
            and len(groups[-1][3]) + len(text) <= 900
        ):
            previous = groups[-1][3]
            contiguous = (
                not previous
                or not text
                or previous[-1].isspace()
                or text[0].isspace()
                or text[0] in ".,!?;:%，。！？：、）"
                or previous[-1] in "$€¥£（("
                or (previous.endswith((".", ",")) and text[0].isdigit())
                or (
                    language == "zh"
                    and (
                        re.match(r"[\u3400-\u9fff]", previous[-1])
                        or re.match(r"[\u3400-\u9fff]", text[0])
                    )
                )
            )
            separator = "" if contiguous else " "
            groups[-1][2] = end
            groups[-1][3] += separator + text
            groups[-1][4].extend(
                row.get("source_segment_ids") or [row.get("segment_id")]
            )
        else:
            groups.append(
                [
                    key,
                    start,
                    end,
                    text,
                    list(row.get("source_segment_ids") or [row.get("segment_id")]),
                    row.get("segment_id"),
                ]
            )
    return [
        {
            "speaker_id": speaker,
            "speaker_state": state,
            "language_code": language,
            "start_seconds": start,
            "end_seconds": end,
            "text": text,
            "segment_id": group_id or ids[0],
            "source_segment_ids": list(dict.fromkeys(ids)),
        }
        for (speaker, state, language), start, end, text, ids, group_id in groups
    ]


# Words the diarizer only partly covered sit at the edge of a turn. A few of
# them do not make a quote uncertain when every other word has one speaker.
EDGE_WORDS = 4


def edge_words_removed(ids, rows):
    edge = [
        i
        for i in ids
        if i in rows and rows[i].get("speaker_state") == "partial_coverage"
    ]
    assigned = [
        i for i in ids if i in rows and rows[i].get("speaker_state") == "assigned"
    ]
    if (
        not edge
        or len(edge) > EDGE_WORDS
        or len(edge) + len(assigned) != len(ids)
        or len(assigned) < 3 * len(edge)
        or len({rows[i].get("speaker_id") for i in assigned}) != 1
    ):
        return ids
    return assigned


def participant_labels(rows, names):
    rows = list(rows)
    speakers = sorted({row["speaker_id"] for row in rows if row.get("speaker_id")})
    # Diarized speakers get anonymous IDs. An imported transcript names them.
    named = {
        row["speaker_id"]
        for row in rows
        if row.get("speaker_id")
        and str(row.get("segment_id", "")).startswith("import-")
    }
    return {
        speaker: names.get(speaker)
        or (speaker if speaker in named else f"Speaker {index}")
        for index, speaker in enumerate(speakers, 1)
    }


def turn_lines(rows, names=None, *, merge=True):
    names = names or {}
    lines = []
    for row in turn_groups(rows, merge=merge):
        speaker, state, language = (
            row["speaker_id"],
            row["speaker_state"],
            row["language_code"],
        )
        start, text = row["start_seconds"], row["text"]
        seconds = max(0, int(start)) if start is not None else None
        clock = (
            f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
            if seconds is not None
            else "--:--:--"
        )
        if state == "assigned" and speaker:
            label = names.get(speaker, speaker)
        else:
            label = f"? · {speaker}" if speaker else "?"
        label = label.replace("]", "］").replace("[", "［")
        lines.append(f"[{clock}] [{language}] [{label}] " + text)
    return lines


def display_speaker_ids(text, names):
    """Resolve standalone, registered speaker IDs in presentation text only."""
    if not isinstance(text, str) or not names:
        return text
    alternatives = "|".join(
        re.escape(key) for key in sorted(names, key=len, reverse=True)
    )
    return re.sub(
        r"(?<![A-Za-z0-9_-])(?:" + alternatives + r")(?![A-Za-z0-9_-])",
        lambda match: names[match.group()],
        text,
    )


def metadata(document):
    value = document.get("meta")
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Metadados de reunião inválidos.")
    return value


def capture_wav(recorder, cancel):
    """Wait for recorder shutdown independently of any decoding or resource lock."""
    try:
        if cancel.is_set():
            return
        recorder.start()
        while not recorder.stop_ev.wait(0.15):
            if cancel.is_set() or not recorder.thread.is_alive():
                break
            stream = getattr(recorder, "stream", None)
            if (
                stream is not None
                and not stream.active
                and not getattr(recorder, "survives_mic_loss", False)
            ):
                raise RuntimeError("O dispositivo de áudio parou durante a gravação.")
    finally:
        recorder.stop()
        if recorder.thread:
            recorder.thread.join(timeout=10)
    if recorder.thread and recorder.thread.is_alive():
        raise RuntimeError("O gravador não encerrou a tempo.")
    if recorder.error:
        raise RuntimeError(
            "A captura falhou. O áudio recuperável foi preservado."
        ) from recorder.error


def valid_text(value, maximum):
    if (
        not isinstance(value, str)
        or len(value) > maximum
        or any(ord(ch) < 32 for ch in value)
    ):
        raise ValueError("Campo de texto inválido.")
    return value.strip()


class MeetingFiles:
    def __init__(self, root, mid):
        if not isinstance(mid, str) or not SAFE_ID.fullmatch(mid):
            raise ValueError("Identificador inválido.")
        self.root, self.mid = Path(root), mid

    def file(self, suffix):
        path = self.root / f"{self.mid}_{suffix}"
        if path.is_symlink() or path.is_junction():
            raise ValueError("Meeting artifact is a reparse point.")
        return path

    def preferences(self):
        return read_json(self.file("meeting.json"), {})

    def set_preferences(self, **values):
        write_json(
            self.file("meeting.json"),
            {**self.preferences(), **values, "schema_version": 1},
        )

    def version(self):
        pointer = read_json(self.file("current.json"))
        if pointer is None:
            return "legacy" if self.file("ata.json").is_file() else None
        revision = pointer["revision"]
        if revision != "legacy" and not REVISION.fullmatch(revision):
            raise ValueError("Invalid minutes revision.")
        return revision

    def original(self, revision):
        if revision == "legacy":
            return read_json(self.file("ata.json"))
        if revision and REVISION.fullmatch(revision):
            return read_json(self.file(f"minutes-{revision}.json"))
        return None

    def publish(self, document):
        revision = uuid.uuid4().hex
        write_json(
            self.file(f"minutes-{revision}.json"),
            {
                **document,
                "publication_status": "draft",
                "semantic_review_status": "unreviewed",
                "schema_version": 2,
                "revision": revision,
                "previous_revision": self.version(),
            },
        )
        write_json(
            self.file("current.json"),
            {"schema_version": 1, "revision": revision, "history": self.revisions()},
        )
        return revision

    def revisions(self):
        revision, found = self.version(), []
        while revision and revision not in found:
            document = self.original(revision)
            if document is None:
                break
            found.append(revision)
            revision = (
                document.get("previous_revision") if revision != "legacy" else None
            )
        history = read_json(self.file("current.json"), {}).get("history", [])
        return found + [
            item for item in history if item not in found and self.original(item)
        ]

    def edits(self):
        return read_json(
            self.file("edits.json"),
            {"schema_version": 1, "names": {}, "actions": {}, "token": None},
        )

    def rows(self):
        path = self.file("transcript.json")
        if not path.is_file():
            # A pasted .txt has no audio sidecar, only the rows it was split into.
            path = self.file("imported-rows.json")
        return read_json(path, {}).get("segments", [])

    def update_edits(
        self,
        revision,
        token,
        names,
        actions,
        additions=None,
        removed=None,
        confirmed=None,
        claims=None,
    ):
        old = self.edits()
        if revision != self.version() or token != old["token"]:
            raise RuntimeError("A reunião foi alterada. Reabra antes de editar.")
        if not isinstance(names, dict) or not isinstance(actions, dict):
            raise ValueError("Correções inválidas.")
        known = {row.get("speaker_id") for row in self.rows()} - {None, ""}
        if not names.keys() <= known:
            raise ValueError("Identificador de falante inválido.")
        original_actions = (self.original(revision) or {}).get("acoes", [])
        count = len(original_actions)
        clean = {}
        for index, fields in actions.items():
            if (
                not re.fullmatch(r"0|[1-9]\d{0,5}", index)
                or int(index) >= count
                or not isinstance(fields, dict)
                or not set(fields) <= {"responsavel", "tarefa", "prazo"}
            ):
                raise ValueError("Ação inválida.")
            fields = {
                key: valid_text(value, 2000 if key == "tarefa" else 200)
                for key, value in fields.items()
            }
            if "tarefa" in fields and not fields["tarefa"]:
                raise ValueError("Descreva a ação.")
            changed = {
                key: value
                for key, value in fields.items()
                if value != (original_actions[int(index)].get(key) or "")
            }
            if changed:
                clean[index] = changed
        additions = (
            additions
            if additions is not None
            else old.get("added", {}).get(revision, [])
        )
        removed = (
            removed if removed is not None else old.get("removed", {}).get(revision, [])
        )
        confirmed = (
            confirmed
            if confirmed is not None
            else old.get("confirmed", {}).get(revision, [])
        )
        if (
            not isinstance(additions, list)
            or len(additions) > 100
            or not isinstance(removed, list)
            or not isinstance(confirmed, list)
        ):
            raise ValueError("Correções de ação inválidas.")
        new_actions = []
        source_rows = {row["segment_id"]: row["text"] for row in self.rows()}
        for item in additions:
            if not isinstance(item, dict) or not set(item) <= {
                "tarefa",
                "responsavel",
                "prazo",
                "source_ids",
                "confirmed",
            }:
                raise ValueError("Ação manual inválida.")
            fields = {
                key: valid_text(item.get(key, ""), 2000 if key == "tarefa" else 200)
                for key in ("tarefa", "responsavel", "prazo")
            }
            refs = item.get("source_ids", [])
            if (
                not fields["tarefa"]
                or not isinstance(refs, list)
                or any(ref not in source_rows for ref in refs)
            ):
                raise ValueError("Ação manual ou evidência inválida.")
            if type(item.get("confirmed", False)) is not bool:
                raise ValueError("Estado de ação inválido.")
            new_actions.append(
                {
                    **fields,
                    "source_ids": list(dict.fromkeys(refs)),
                    "confirmed": item.get("confirmed", False),
                }
            )
        if any(type(i) is not int or not 0 <= i < count for i in removed + confirmed):
            raise ValueError("Índice de ação inválido.")
        original = self.original(revision) or {}
        existing_claims = old.get("claims", {}).get(revision, {})
        claims = existing_claims if claims is None else claims
        if not isinstance(claims, dict):
            raise ValueError("Correções de conteúdo inválidas.")
        clean_claims = {}
        for key, value in claims.items():
            if key == "summary":
                if any(
                    item.get("category") == "summary"
                    for item in original.get("structured_items", [])
                ):
                    raise ValueError("Edite o resumo na afirmação correspondente.")
                previous = original.get("resumo") or ""
            elif key == "title":
                previous = original.get("titulo") or ""
            elif isinstance(key, str) and re.fullmatch(r"0|[1-9]\d{0,5}", key):
                index = int(key)
                items = original.get("structured_items", [])
                if index >= len(items) or items[index].get("category") == "action":
                    raise ValueError("Afirmação inválida.")
                previous = items[index]["text"]
            else:
                raise ValueError("Afirmação inválida.")
            if not isinstance(value, str):
                raise ValueError("Correção de conteúdo inválida.")
            value = valid_text(" ".join(value.split()), 8000)
            if not value:
                raise ValueError("Descreva o conteúdo corrigido.")
            if value != previous:
                clean_claims[key] = value
        normalized_names = {key: valid_text(value, 100) for key, value in names.items()}
        by_version = old["actions"]
        if revision:
            by_version[revision] = clean
        updated = {
            "schema_version": 1,
            "names": {k: v for k, v in normalized_names.items() if v},
            "actions": by_version,
            "added": {**old.get("added", {}), revision: new_actions}
            if revision
            else {},
            "removed": {**old.get("removed", {}), revision: removed}
            if revision
            else {},
            "confirmed": {**old.get("confirmed", {}), revision: confirmed}
            if revision
            else {},
            "claims": {**old.get("claims", {}), revision: clean_claims}
            if revision
            else {},
            "token": uuid.uuid4().hex,
        }
        write_json(self.file("edits.json"), updated)
        return updated

    def finalize(self, revision, token):
        if not revision or revision != self.version() or token != self.edits()["token"]:
            raise RuntimeError("A reunião mudou. Reabra a versão atual para revisar.")
        original = self.original(revision)
        transcript = read_json(self.file("transcript.json"), {})
        if (
            not original
            or original.get("generation_status") != "complete"
            or transcript.get("text_assembly_complete") is False
            or transcript.get("timestamp_complete") is False
        ):
            raise ValueError("Uma ata parcial não pode ser publicada como final.")
        path = self.file("review.json")
        review = read_json(path, {"schema_version": 1, "receipts": []})
        receipts = review["receipts"]
        if not any(
            row["revision"] == revision and row["edit_token"] == token
            for row in receipts
        ):
            receipts.append(
                {
                    "revision": revision,
                    "edit_token": token,
                    "reviewed_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            write_json(path, review)

    def display(self, revision):
        original = self.original(revision)
        if original is None:
            return None
        output = copy.deepcopy(original)
        output.setdefault("schema_version", 1)
        edits = self.edits()
        review = read_json(self.file("review.json"), {}).get("receipts", [])
        receipt = next(
            (
                row
                for row in reversed(review)
                if row["revision"] == revision and row["edit_token"] == edits["token"]
            ),
            None,
        )
        transcript = read_json(self.file("transcript.json"), {})
        output["transcript_partial"] = not transcript.get(
            "text_assembly_complete", True
        ) or not transcript.get("timestamp_complete", True)
        output["publication_status"] = "final" if receipt else "draft"
        output["semantic_review_status"] = "human_reviewed" if receipt else "unreviewed"
        if receipt and (
            original.get("generation_status") != "complete"
            or output["transcript_partial"]
        ):
            output["publication_status"] = "draft"
            output["semantic_review_status"] = "unreviewed"
        elif receipt:
            output["human_review"] = receipt
        names = edits["names"]
        rows = {row["segment_id"]: row for row in self.rows()}
        labels = participant_labels(rows.values(), names)
        claims = edits.get("claims", {}).get(revision, {})
        if "title" in claims:
            output["titulo"] = claims["title"]
        if "summary" in claims:
            output["resumo"] = claims["summary"]
        category_fields = {
            "fact": "fatos",
            "risk": "riscos",
            "decision": "decisoes",
            "proposal": "propostas",
            "next_step": "proximos_passos",
            "question": "pendencias",
        }
        original_items = original.get("structured_items", [])
        for index, item in enumerate(output.get("structured_items", [])):
            corrected = claims.get(str(index))
            if corrected is None:
                continue
            previous = item["text"]
            category = item["category"]
            item["text"] = corrected
            item["manual_claim_edit"] = True
            ordinal = sum(
                other["category"] == category for other in original_items[:index]
            )
            field = category_fields.get(category)
            if category == "topic":
                topics = output.get("topicos", [])
                if ordinal < len(topics):
                    # A generated heading keeps the sentence in resumo.
                    for key in ("resumo", "titulo"):
                        if topics[ordinal].get(key) == previous:
                            topics[ordinal][key] = corrected
                            break
            elif field:
                values = output.get(field, [])
                if ordinal < len(values) and values[ordinal] == previous:
                    values[ordinal] = corrected
        if any(
            str(i) in claims and item["category"] == "summary"
            for i, item in enumerate(original_items)
        ):
            output["resumo"] = "\n".join(
                item["text"]
                for item in output["structured_items"]
                if item["category"] == "summary"
            )
        if claims:
            output["manual_claim_edits"] = sorted(claims)
        actions = [
            item
            for item in output.get("structured_items", [])
            if item["category"] == "action"
        ]
        displayed = output.get("acoes", [])
        evidence_participants = {}
        uncertain_evidence = set()
        for item in output.get("structured_items", []):
            for cite in item.get("evidence", []):
                key = cite["segment_id"]
                ids = output.get("evidence_source_segments", {}).get(key, [key])
                # A word Whisper returned with a zero-length timestamp has no
                # speaker claim of its own. It does not make the quote uncertain.
                ids = [
                    i
                    for i in ids
                    if not (
                        str(i).startswith("unassignable-")
                        and i in rows
                        and rows[i].get("speaker_state") == "no_timestamp"
                    )
                ] or ids
                ids = edge_words_removed(ids, rows)
                speakers = {
                    rows[i].get("speaker_id")
                    for i in ids
                    if i in rows and rows[i].get("speaker_state") == "assigned"
                }
                if len(speakers) != 1 or any(
                    i not in rows or rows[i].get("speaker_state") != "assigned"
                    for i in ids
                ):
                    uncertain_evidence.add(key)
                elif next(iter(speakers)) in labels:
                    evidence_participants[key] = labels[next(iter(speakers))]
        manual = edits["actions"].get(revision, {})
        for index, action in enumerate(displayed):
            fields = manual.get(str(index), {})
            action.update(fields)
            action["source_action_index"] = index
            owner_id = action.get("responsavel")
            if owner_id in labels:
                action["responsavel"] = labels[owner_id]
                action["original_owner_id"] = owner_id
            if fields:
                action["manual_fields"] = sorted(fields)
            if len(actions) == len(displayed):
                source = actions[index]
                for key, attr in (
                    ("responsavel", "owner"),
                    ("tarefa", "text"),
                    ("prazo", "deadline"),
                ):
                    if key in fields or (key == "responsavel" and owner_id in labels):
                        source[attr] = action[key]
                if owner_id in labels:
                    source["original_owner_id"] = owner_id
                if fields:
                    source["manual_fields"] = sorted(fields)
        removed = set(edits.get("removed", {}).get(revision, []))
        confirmed = set(edits.get("confirmed", {}).get(revision, []))
        if len(actions) == len(displayed):
            for index, (action, structured) in enumerate(
                zip(displayed, actions, strict=True)
            ):
                action["evidence"] = structured.get("evidence", [])
                action["manual_review_confirmed"] = index in confirmed
                structured["manual_review_confirmed"] = index in confirmed
            output["structured_items"] = [
                item
                for item in output.get("structured_items", [])
                if not any(item is actions[i] for i in removed)
            ]
        output["acoes"] = displayed = [
            item for index, item in enumerate(displayed) if index not in removed
        ]
        for item in edits.get("added", {}).get(revision, []):
            for ref in item["source_ids"]:
                if ref in rows:
                    output.setdefault("evidence_timestamps", {})[ref] = [
                        rows[ref].get("start_seconds"),
                        rows[ref].get("end_seconds"),
                    ]
                    output.setdefault("evidence_source_segments", {})[ref] = [ref]
            refs = [
                {"segment_id": ref, "quote": rows[ref]["text"]}
                for ref in item["source_ids"]
                if ref in rows
            ]
            displayed.append(
                {
                    **item,
                    "evidence": refs,
                    "manual_added": True,
                    "manual_review_confirmed": item.get("confirmed", False),
                }
            )
            output.setdefault("structured_items", []).append(
                {
                    "category": "action",
                    "text": item["tarefa"],
                    "owner": item["responsavel"],
                    "deadline": item["prazo"],
                    "evidence": refs,
                    "manual_added": True,
                    "manual_review_confirmed": item.get("confirmed", False),
                }
            )
        ledger = output.get("extraction_ledger")
        original_ledger = [
            item
            for item in original.get("structured_items", [])
            if item["category"] != "summary"
        ]
        if ledger == original_ledger:
            output["extraction_ledger"] = [
                item
                for item in output.get("structured_items", [])
                if item["category"] != "summary"
            ]

        def project(value):
            return display_speaker_ids(value, labels)

        for key in ("titulo", "resumo"):
            if key in output:
                output[key] = project(output[key])
        for key in (
            "decisoes",
            "fatos",
            "riscos",
            "propostas",
            "proximos_passos",
            "pendencias",
        ):
            if isinstance(output.get(key), list):
                output[key] = [project(value) for value in output[key]]
        for topic in output.get("topicos") or []:
            for key in ("titulo", "resumo"):
                if key in topic:
                    topic[key] = project(topic[key])
        for item in output.get("structured_items") or []:
            item["text"] = project(item.get("text"))
        for action in displayed:
            action["tarefa"] = project(action.get("tarefa"))
        output.update(
            speaker_names=names,
            speaker_labels=labels,
            speaker_ids=sorted(
                {row["speaker_id"] for row in rows.values() if row.get("speaker_id")}
            ),
            evidence_participants=evidence_participants,
            uncertain_evidence=sorted(uncertain_evidence),
        )
        return output

    def restore(self, revision, current, token):
        if self.version() != current or self.edits()["token"] != token:
            raise RuntimeError("A reunião foi alterada. Reabra antes de restaurar.")
        if revision not in self.revisions():
            raise ValueError("Versão anterior inválida.")
        all_revisions = self.revisions()
        pointer = self.file("current.json")
        write_json(
            pointer,
            {"schema_version": 1, "revision": revision, "history": all_revisions},
        )
