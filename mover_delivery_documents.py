"""Local, inference-free document exports of one saved displayed revision."""

from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import os
import subprocess

LABELS = {
    "português": (
        "Minuta",
        "Final",
        "Parcial",
        "Participantes",
        "Resumo executivo",
        "Tópicos e fatos",
        "Decisões",
        "Propostas",
        "Plano de ação",
        "Ação",
        "Responsável",
        "Prazo",
        "Evidências",
    ),
    "English": (
        "Draft",
        "Final",
        "Partial",
        "Participants",
        "Executive summary",
        "Topics and findings",
        "Decisions",
        "Proposals",
        "Action plan",
        "Action",
        "Owner",
        "Deadline",
        "Evidence",
    ),
    "中文": (
        "草稿",
        "定稿",
        "部分",
        "参与者",
        "执行摘要",
        "议题与事实",
        "决定",
        "提议",
        "行动计划",
        "行动",
        "负责人",
        "截止日期",
        "证据",
    ),
}


def document_blocks(ata):
    meta = ata.get("meta") or {}
    labels = LABELS.get(meta.get("idioma"), LABELS["português"])
    (
        draft,
        final,
        partial,
        people,
        overview,
        topics,
        decisions,
        proposals,
        plan,
        action,
        owner,
        deadline,
        evidence,
    ) = labels
    status = final if ata.get("publication_status") == "final" else draft
    if ata.get("generation_status") == "partial" or ata.get("transcript_partial"):
        status += " · " + partial
    blocks = [
        ("title", ata.get("titulo") or overview),
        ("status", status),
        ("text", " · ".join(str(meta.get(k) or "") for k in ("data", "duracao"))),
        ("heading", people),
        (
            "text",
            ", ".join(
                ata.get("speaker_names", {}).get(speaker, speaker)
                for speaker in ata.get(
                    "speaker_ids", list(ata.get("speaker_names", {}))
                )
            )
            or "—",
        ),
        ("heading", overview),
        ("text", ata.get("resumo") or "—"),
        ("heading", topics),
    ]
    for item in ata.get("topicos") or []:
        blocks.append(
            (
                "text",
                " · ".join(str(item.get(key) or "") for key in ("titulo", "resumo")),
            )
        )
    blocks.extend(("text", text) for text in ata.get("fatos") or [])
    for heading, key in ((decisions, "decisoes"), (proposals, "propostas")):
        blocks.append(("heading", heading))
        blocks.extend(("text", text) for text in ata.get(key) or ["—"])
    blocks.append(("heading", plan))
    table = [[action, owner, deadline, evidence]]
    for item in ata.get("acoes") or []:
        refs = ", ".join(cite["segment_id"] for cite in item.get("evidence", []))
        table.append(
            [item.get("tarefa"), item.get("responsavel"), item.get("prazo"), refs]
        )
    blocks.append(("table", table))
    blocks.append(("heading", evidence))
    seen = set()
    for item in ata.get("structured_items") or []:
        for ref in item.get("evidence", []):
            key = (ref["segment_id"], ref["quote"])
            if key not in seen:
                seen.add(key)
                blocks.append(("text", f"{key[0]} — {key[1]}"))
    return blocks


def html_document(ata):
    body = []
    for kind, value in document_blocks(ata):
        if kind == "table":
            body.append(
                "<table>"
                + "".join(
                    "<tr>"
                    + "".join(
                        ("<th>" if i == 0 else "<td>")
                        + escape(str(cell or ""))
                        + ("</th>" if i == 0 else "</td>")
                        for cell in row
                    )
                    + "</tr>"
                    for i, row in enumerate(value)
                )
                + "</table>"
            )
        else:
            tag = {"title": "h1", "heading": "h2"}.get(kind, "p")
            body.append(f'<{tag} class="{kind}">{escape(str(value or ""))}</{tag}>')
    return """<!doctype html><meta charset="utf-8"><style>
@page { size:A4; margin:18mm } body {font-family:'Microsoft YaHei','Arial',sans-serif;font-size:10.5pt;color:#172638;line-height:1.4}
h1 {font-size:22pt;margin:0 0 10pt} h2 {font-size:14pt;color:#1c4864;break-after:avoid;border-bottom:1px solid #b5c4ce;padding-bottom:4pt}
p {white-space:pre-wrap;overflow-wrap:anywhere} .status{font-weight:bold;color:#365469}
table{border-collapse:collapse;width:100%;table-layout:fixed} th,td{border:1px solid #ccd7dd;padding:6pt;overflow-wrap:anywhere;vertical-align:top} th{background:#e7eff4}
thead{display:table-header-group} tr{break-inside:avoid}
</style>""" + "".join(body)


def docx_bytes(ata):
    def paragraph(value, size=22, bold=False):
        text = escape(str(value or "").replace("\x00", ""))
        return (
            '<w:p><w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="Microsoft YaHei"/>'
            f'<w:sz w:val="{size}"/>'
            + ("<w:b/>" if bold else "")
            + f'</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
        )

    body = []
    for kind, value in document_blocks(ata):
        if kind == "table":
            rows = []
            for i, row in enumerate(value):
                cells = "".join(
                    '<w:tc><w:tcPr><w:tcW w:w="2250" w:type="dxa"/></w:tcPr>'
                    + paragraph(c, 20, i == 0)
                    + "</w:tc>"
                    for c in row
                )
                rows.append(
                    "<w:tr>"
                    + ("<w:trPr><w:tblHeader/></w:trPr>" if i == 0 else "")
                    + cells
                    + "</w:tr>"
                )
            body.append(
                '<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/><w:tblBorders>'
                + "".join(
                    f'<w:{edge} w:val="single" w:sz="4" w:color="B5C4CE"/>'
                    for edge in ("top", "left", "bottom", "right", "insideH", "insideV")
                )
                + "</w:tblBorders></w:tblPr>"
                + "".join(rows)
                + "</w:tbl>"
            )
        else:
            body.append(
                paragraph(
                    value,
                    36 if kind == "title" else 28 if kind == "heading" else 22,
                    kind in ("title", "heading", "status"),
                )
            )
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    package = BytesIO()
    with ZipFile(package, "w", ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        z.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        )
        z.writestr(
            "word/document.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{ns}"><w:body>'
            + "".join(body)
            + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1020" w:right="1020" w:bottom="1020" w:left="1020"/></w:sectPr></w:body></w:document>',
        )
    return package.getvalue()


def pdf_bytes(ata, private_root):
    chrome = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        / "Google/Chrome/Application/chrome.exe"
    )
    edge = Path(
        os.environ.get(
            "MOVER_PDF_BROWSER",
            str(
                chrome
                if chrome.is_file()
                else Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
                / "Microsoft/Edge/Application/msedge.exe"
            ),
        )
    )
    if not edge.is_file():
        raise RuntimeError(
            "A configured local Chromium browser is required for PDF export."
        )
    with TemporaryDirectory(dir=private_root, prefix=".pdf-") as temp:
        folder = Path(temp)
        source = folder / "document.html"
        target = folder / "document.pdf"
        source.write_text(html_document(ata), encoding="utf-8")
        subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-sync",
                "--disable-component-update",
                f"--user-data-dir={folder / 'profile'}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={target}",
                source.as_uri(),
            ],
            check=True,
            timeout=60,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        result = target.read_bytes()
        if not result.startswith(b"%PDF-"):
            raise RuntimeError("Invalid PDF export.")
        return result
