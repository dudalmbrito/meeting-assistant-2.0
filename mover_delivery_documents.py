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


DETAILS = {
    "português": (
        "Resumo",
        "Principais acontecimentos",
        "Pendências",
        "Riscos",
        "Próximos passos",
        "Situação",
        "Confirmada",
        "A revisar",
    ),
    "English": (
        "Summary",
        "Key events",
        "Open issues",
        "Risks",
        "Next steps",
        "Status",
        "Confirmed",
        "Needs review",
    ),
    "中文": (
        "摘要",
        "主要事件",
        "待解决事项",
        "风险",
        "后续步骤",
        "状态",
        "已确认",
        "待审核",
    ),
}


def readable_text(value):
    import re

    return re.sub(
        r"\s*\(ref:\d+(?:\s*,\s*\d+)*\)", "", str(value or ""), flags=re.I
    ).strip()


def time_label(value):
    if type(value) not in (int, float) or not 0 <= value < 1000000:
        return None
    seconds = int(value)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"


def evidence_index(ata):
    result = {}
    for item in [*(ata.get("structured_items") or []), *(ata.get("acoes") or [])]:
        for ref in item.get("evidence") or []:
            key = ref.get("segment_id")
            if key not in result:
                times = ata.get("evidence_timestamps", {}).get(key) or []
                clock = time_label(times[0]) if times else None
                label = f"E{len(result) + 1:02}" + (f" ({clock})" if clock else "")
                result[key] = {"label": label, "quotes": []}
            quote = ref.get("quote")
            if quote and quote not in result[key]["quotes"]:
                result[key]["quotes"].append(quote)
    return result


def document_blocks(ata, evidence_appendix=False):
    meta = ata.get("meta") or {}
    lang = meta.get("idioma", "português")
    labels = LABELS.get(lang, LABELS["português"])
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
    (
        short_summary,
        events,
        pending,
        risks,
        next_steps,
        status_label,
        confirmed,
        review,
    ) = DETAILS.get(lang, DETAILS["português"])
    narrative = meta.get("content_kind") == "narrative" or (
        not ata.get("acoes")
        and not ata.get("decisoes")
        and not ata.get("propostas")
        and bool(ata.get("fatos"))
    )
    status = final if ata.get("publication_status") == "final" else draft
    if ata.get("generation_status") == "partial" or ata.get("transcript_partial"):
        status += " / " + partial
    names = ata.get("speaker_names", {})
    speaker_labels = ata.get("speaker_labels", {})
    speakers = [
        names.get(speaker) or speaker_labels.get(speaker) or f"Speaker {index}"
        for index, speaker in enumerate(ata.get("speaker_ids", list(names)), 1)
    ]
    blocks = [
        ("title", readable_text(ata.get("titulo")) or overview),
        ("status", status),
        (
            "metadata",
            "    ".join(str(meta[k]) for k in ("data", "duracao") if meta.get(k)),
        ),
    ]
    if speakers:
        blocks.append(("metadata", people + " — " + ", ".join(speakers)))
    if ata.get("manual_claim_edits"):
        message = {
            "português": "Conteúdo corrigido manualmente. Referências originais preservadas.",
            "English": "Content manually corrected. Original evidence references retained.",
            "中文": "内容已人工更正，原始证据引用已保留。",
        }.get(lang, "Content manually corrected.")
        blocks.append(("metadata", message))
    summary = readable_text(ata.get("resumo"))
    if summary:
        blocks.extend(
            [("heading", short_summary if narrative else overview), ("text", summary)]
        )
    refs = evidence_index(ata)
    seen = {summary.casefold()} if summary else set()

    def with_refs(text, category):
        matches = [
            item
            for item in ata.get("structured_items", [])
            if item.get("category") == category
            and readable_text(item.get("text")) == text
        ]
        citations = list(
            dict.fromkeys(
                refs[ref["segment_id"]]["label"]
                for item in matches
                for ref in item.get("evidence", [])
                if ref.get("segment_id") in refs
            )
        )
        return text + ("  [" + ", ".join(citations) + "]" if citations else "")

    def section(heading, values, category):
        entries = []
        for raw in values or []:
            text = readable_text(raw)
            if not text or text.casefold() in seen:
                continue
            seen.add(text.casefold())
            entries.append(("bullet", with_refs(text, category)))
        if entries:
            blocks.append(("heading", heading))
            blocks.extend(entries)

    topic_texts = [
        " — ".join(str(t.get(k)) for k in ("titulo", "resumo") if t.get(k))
        for t in ata.get("topicos") or []
    ]
    section(topics, topic_texts, "topic")
    section(
        events
        if narrative
        else topics
        if not topic_texts
        else {"English": "Findings", "中文": "事实"}.get(lang, "Fatos"),
        ata.get("fatos"),
        "fact",
    )
    section(decisions, ata.get("decisoes"), "decision")
    section(proposals, ata.get("propostas"), "proposal")
    section(risks, ata.get("riscos"), "risk")
    section(next_steps, ata.get("proximos_passos"), "next_step")
    if ata.get("acoes"):
        blocks.append(("heading", plan))
        table = [[action, owner, deadline, status_label, evidence]]
        for item in ata["acoes"]:
            citations = list(
                dict.fromkeys(
                    refs[r["segment_id"]]["label"]
                    for r in item.get("evidence", [])
                    if r.get("segment_id") in refs
                )
            )
            table.append(
                [
                    readable_text(item.get("tarefa")),
                    item.get("responsavel") or "—",
                    item.get("prazo") or "—",
                    confirmed if item.get("manual_review_confirmed") else review,
                    ", ".join(citations) or "—",
                ]
            )
        blocks.append(("table", table))
    section(pending, ata.get("pendencias"), "question")
    if evidence_appendix and refs:
        blocks.append(("appendix_heading" if len(refs) > 10 else "heading", evidence))
        for value in refs.values():
            blocks.append(
                ("evidence", value["label"] + " — " + " / ".join(value["quotes"]))
            )
    return blocks


def html_document(ata, evidence_appendix=False):
    body = []
    for kind, value in document_blocks(ata, evidence_appendix):
        if kind == "table":

            def cells(row, tag):
                return (
                    "<tr>"
                    + "".join(
                        f"<{tag}>{escape(str(cell or ''))}</{tag}>" for cell in row
                    )
                    + "</tr>"
                )

            body.append(
                "<table><colgroup><col style='width:34%'><col style='width:18%'><col style='width:17%'><col style='width:14%'><col style='width:17%'></colgroup><thead>"
                + cells(value[0], "th")
                + "</thead><tbody>"
                + "".join(cells(row, "td") for row in value[1:])
                + "</tbody></table>"
            )
        else:
            tag = {"title": "h1", "heading": "h2", "appendix_heading": "h2"}.get(
                kind, "p"
            )
            body.append(f'<{tag} class="{kind}">{escape(str(value or ""))}</{tag}>')
    return """<!doctype html><meta charset="utf-8"><style>
@page { size:A4; margin:18mm 17mm 18mm; @top-left { content:"MOVER  /  Meeting Assistant"; font-size:8pt; color:#6b778a; font-family:Arial,sans-serif } @bottom-right { content:counter(page) " / " counter(pages); font:9pt Arial; color:#697586 } }
*{box-sizing:border-box} body{font-family:'Segoe UI','Microsoft YaHei',Arial,sans-serif;font-size:10pt;color:#243247;line-height:1.4;margin:0}
h1{font-size:21pt;letter-spacing:-.35pt;line-height:1.18;margin:0 0 8pt;color:#27356b;break-after:avoid}
h2{font-size:12pt;line-height:1.3;color:#27356b;break-after:avoid;margin:14pt 0 5pt;padding:0 0 3pt;border-bottom:0.6pt solid #d0d8e5}
p{white-space:pre-wrap;overflow-wrap:anywhere;orphans:3;widows:3;margin:0 0 6pt}
.status{font-size:10pt;font-weight:600;color:#80531b;background:#fff4dc;padding:4pt 7pt;display:inline-block;border-radius:3pt;margin:0 0 6pt}
.metadata{font-size:9.5pt;color:#52657d;margin:0 0 4pt}
.bullet{padding-left:9pt;text-indent:-9pt;margin-bottom:5pt}.bullet::before{content:"• ";color:#424bb0}
.appendix_heading{break-before:page;margin-top:0}.evidence{font-size:9pt;margin:0 0 5pt}table{border-collapse:collapse;width:100%;table-layout:fixed;margin-bottom:7pt;font-size:9pt}
th,td{padding:6pt 5pt;border-bottom:.6pt solid #dce2eb;overflow-wrap:anywhere;text-align:left;vertical-align:top} th{color:#2e3c6c;background:#edf0f8;font-weight:650}
thead{display:table-header-group}tr{break-inside:avoid}tbody tr:nth-child(even){background:#f8f9fc}
</style>""" + "".join(body)


def docx_bytes(ata, evidence_appendix=False):
    def paragraph(value, kind="text"):
        appendix = kind == "appendix_heading"
        if appendix:
            kind = "heading"
        text = escape(str(value or "").replace("\x00", ""))
        size = {
            "title": 40,
            "heading": 25,
            "status": 21,
            "metadata": 19,
            "evidence": 19,
        }.get(kind, 21)
        color = (
            "27356B"
            if kind in ("title", "heading")
            else "52657D"
            if kind == "metadata"
            else "243247"
        )
        before = 170 if kind == "heading" else 0
        keep = "<w:keepNext/><w:keepLines/>" if kind in ("title", "heading") else ""
        if appendix:
            keep += "<w:pageBreakBefore/>"
        style = (
            f'<w:pStyle w:val="{"Title" if kind == "title" else "Heading1"}"/>'
            if kind in ("title", "heading")
            else ""
        )
        bullet = '<w:ind w:left="180" w:hanging="180"/>' if kind == "bullet" else ""
        return (
            f'<w:p><w:pPr>{style}{keep}<w:widowControl/>{bullet}<w:spacing w:before="{before}" w:after="75" w:line="274" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="Segoe UI" w:hAnsi="Segoe UI" w:eastAsia="Microsoft YaHei"/><w:sz w:val="{size}"/><w:color w:val="{color}"/>'
            + (
                "<w:b/>"
                if kind in ("title", "heading", "status", "table_header")
                else ""
            )
            + f'</w:rPr><w:t xml:space="preserve">{("• " if kind == "bullet" else "") + text}</w:t></w:r></w:p>'
        )

    body = []
    widths = (3300, 1700, 1700, 1300, 1700)
    for kind, value in document_blocks(ata, evidence_appendix):
        if kind != "table":
            body.append(paragraph(value, kind))
            continue
        rows = []
        for i, row in enumerate(value):
            cells = "".join(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/><w:shd w:fill="{"EDF0F8" if i == 0 else "F8F9FC" if i % 2 == 0 else "FFFFFF"}"/><w:vAlign w:val="top"/></w:tcPr>'
                + paragraph(c, "table_header" if i == 0 else "evidence")
                + "</w:tc>"
                for width, c in zip(widths, row, strict=True)
            )
            rows.append(
                "<w:tr><w:trPr><w:cantSplit/>"
                + ("<w:tblHeader/>" if i == 0 else "")
                + "</w:trPr>"
                + cells
                + "</w:tr>"
            )
        body.append(
            '<w:tbl><w:tblPr><w:tblW w:w="9700" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="80" w:type="dxa"/><w:left w:w="90" w:type="dxa"/><w:bottom w:w="80" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar><w:tblBorders><w:insideH w:val="single" w:sz="4" w:color="DCE2EB"/><w:bottom w:val="single" w:sz="4" w:color="DCE2EB"/></w:tblBorders></w:tblPr><w:tblGrid>'
            + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
            + "</w:tblGrid>"
            + "".join(rows)
            + "</w:tbl>"
        )
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    types = "application/vnd.openxmlformats-officedocument.wordprocessingml."
    package = BytesIO()
    with ZipFile(package, "w", ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package-relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
            + "".join(
                f'<Override PartName="/word/{name}.xml" ContentType="{types}{mime}+xml"/>'
                for name, mime in (
                    ("document", "document.main"),
                    ("header1", "header"),
                    ("footer1", "footer"),
                    ("styles", "styles"),
                )
            )
            + "</Types>",
        )
        z.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="word/document.xml"/></Relationships>',
        )
        z.writestr(
            "word/_rels/document.xml.rels",
            f'<Relationships xmlns="{pkg}"><Relationship Id="rIdHeader" Type="{rel}/header" Target="header1.xml"/><Relationship Id="rIdFooter" Type="{rel}/footer" Target="footer1.xml"/><Relationship Id="rIdStyles" Type="{rel}/styles" Target="styles.xml"/></Relationships>',
        )
        z.writestr(
            "word/styles.xml",
            f'<w:styles xmlns:w="{ns}"><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style></w:styles>',
        )
        z.writestr(
            "word/header1.xml",
            f'<w:hdr xmlns:w="{ns}">'
            + paragraph("MOVER  /  Meeting Assistant", "metadata")
            + "</w:hdr>",
        )
        z.writestr(
            "word/footer1.xml",
            f'<w:ftr xmlns:w="{ns}"><w:p><w:pPr><w:jc w:val="right"/></w:pPr><w:fldSimple w:instr="PAGE"/><w:r><w:t> / </w:t></w:r><w:fldSimple w:instr="NUMPAGES"/></w:p></w:ftr>',
        )
        z.writestr(
            "word/document.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{ns}" xmlns:r="{rel}"><w:body>'
            + "".join(body)
            + '<w:sectPr><w:headerReference w:type="default" r:id="rIdHeader"/><w:footerReference w:type="default" r:id="rIdFooter"/><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1020" w:right="1020" w:bottom="1020" w:left="1020" w:header="550" w:footer="550"/></w:sectPr></w:body></w:document>',
        )
    return package.getvalue()


def pdf_bytes(ata, private_root, evidence_appendix=False):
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
        source.write_text(html_document(ata, evidence_appendix), encoding="utf-8")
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
