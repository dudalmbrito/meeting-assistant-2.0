"""Model-free regressions for transcript import, span cuts and extraction groups."""

import tempfile
import unittest
from pathlib import Path

import app
import mover_mvp
from mover_representation import CORRECTED, MAX_CHARS, build_evidence
from mover_release_minutes import (
    GROUPED,
    MAX_GROUPS,
    ROLE_ACTIONS,
    extraction_groups,
    generate,
)
from test_mover_release_minutes import ScriptedServer, evidence
from web import assembly_complete

SENTENCE = "A comissão discutiu os dados de acidentes nas rodovias federais. "
HEARING = [
    "O SR. PRESIDENTE(Orlando Silva. PCdoB - SP) - Boa tarde a todos. " + SENTENCE * 40,
    "O SR. LUÍS FABIANO COSTA- Muito obrigado, Deputado. " + SENTENCE * 30,
    "O SR. PRESIDENTE(Orlando Silva. PCdoB - SP) - Obrigado. Passo a palavra.",
    "A SRA. RENATA ROTHJE RUIZ- Boa tarde! Estou conectada, sim.",
]


class ImportTests(unittest.TestCase):
    def test_hearing_labels_become_speakers_and_long_lines_split(self):
        rows = mover_mvp.import_rows(HEARING)
        self.assertEqual(
            [rows[0]["speaker_id"], rows[-1]["speaker_id"]],
            ["Presidente (Orlando Silva)", "Renata Rothje Ruiz"],
        )
        self.assertIn("Luís Fabiano Costa", {row["speaker_id"] for row in rows})
        self.assertTrue(all(row["speaker_state"] == "assigned" for row in rows))
        self.assertTrue(rows[0]["text"].startswith("O SR. PRESIDENTE(Orlando Silva. PCdoB"))
        self.assertGreater(len(rows), len(HEARING))
        self.assertLess(max(len(row["text"]) for row in rows), 500)
        self.assertEqual(len({row["segment_id"] for row in rows}), len(rows))

    def test_colon_labels_and_plain_lines(self):
        rows = mover_mvp.import_rows(["Ana: fechamos o orçamento.", "Bruno: eu envio amanhã."])
        self.assertEqual([row["speaker_id"] for row in rows], ["Ana", "Bruno"])
        plain = mover_mvp.import_rows(["Nota: revisar a pauta.", "texto", "mais texto"])
        self.assertEqual({row["speaker_state"] for row in plain}, {"no_timestamp"})
        self.assertEqual({row["speaker_id"] for row in plain}, {None})

    def test_imported_text_is_cut_by_speaker_and_size(self):
        spans = build_evidence(mover_mvp.import_rows(HEARING), CORRECTED)
        self.assertGreater(len(spans), 4)
        self.assertLessEqual(max(len(span["text"]) for span in spans), MAX_CHARS + 50)
        self.assertEqual(spans[-1]["speaker_id"], "Renata Rothje Ruiz")
        speakers = [span["speaker_id"] for span in spans]
        self.assertEqual(speakers.count("Renata Rothje Ruiz"), 1)

    def test_unlabelled_lines_are_not_glued_into_one_span(self):
        lines = [SENTENCE * 8 for _ in range(5)]
        spans = build_evidence(mover_mvp.import_rows(lines), CORRECTED)
        self.assertGreater(len(spans), 5)


class GroupTests(unittest.TestCase):
    def test_short_meeting_keeps_one_group(self):
        self.assertEqual(extraction_groups(evidence(3)), [[1, 2, 3]])

    def test_long_meeting_is_split_into_contiguous_groups(self):
        rows = [{"text": "x" * 1500} for _ in range(40)]
        groups = extraction_groups(rows)
        self.assertEqual(len(groups), MAX_GROUPS)
        self.assertEqual([ref for group in groups for ref in group], list(range(1, 41)))
        self.assertLessEqual(max(map(len, groups)) - min(map(len, groups)), 1)

    def test_grouped_extraction_returns_more_than_six_findings(self):
        rows = evidence(12)
        for row in rows:
            row["text"] = "Evidence " + "y" * 1500
        with tempfile.TemporaryDirectory() as temp:
            server = ScriptedServer()
            items, _, report = generate(
                server, rows, "English", Path(temp), lambda _: None, "auto"
            )
        self.assertEqual(report["minutes_architecture"], GROUPED)
        self.assertEqual(report["extraction_groups"], 4)
        self.assertEqual(report["processed_source_spans"], 12)
        self.assertEqual(sum(item["category"] == "fact" for item in items), 12)
        extraction = [
            request
            for request in server.requests
            if "items" in request["response_format"]["json_schema"]["schema"]["properties"]
        ]
        self.assertEqual(len(extraction), 4)
        self.assertTrue(
            all(ROLE_ACTIONS in request["messages"][0]["content"] for request in extraction)
        )


class AssemblyTests(unittest.TestCase):
    @staticmethod
    def rows(*flags):
        return [
            {
                "words": [
                    {"source_segment_id": "call:seg1:word1"},
                    *(
                        {"source_segment_id": f"unassignable-{n:04d}", "flags": flag}
                        for n, flag in enumerate(flags, 1)
                    ),
                ]
            }
        ]

    def test_repeated_untimed_phrase_does_not_mark_partial(self):
        source = {"text_assembly_complete": False, "execution_status": "success"}
        self.assertTrue(assembly_complete(source, self.rows(["suspected_repetition"])))

    def test_other_untimed_words_keep_partial(self):
        source = {"text_assembly_complete": False}
        self.assertFalse(assembly_complete(source, self.rows(["suspected_repetition"], [])))
        self.assertFalse(assembly_complete(source, self.rows()))
        failed = {"text_assembly_complete": False, "execution_status": "partial"}
        self.assertFalse(assembly_complete(failed, self.rows(["suspected_repetition"])))
        self.assertTrue(assembly_complete({"text_assembly_complete": True}, []))


class MarkdownTests(unittest.TestCase):
    def test_evidence_is_listed_once_and_shortened(self):
        long_quote = "palavra " * 200
        cite = {"segment_id": "sv1-a", "quote": long_quote}
        ata = {
            "titulo": "T",
            "resumo": "R",
            "topicos": [],
            "decisoes": [],
            "acoes": [],
            "proximos_passos": [],
            "pendencias": [],
            "evidence_timestamps": {"sv1-a": [None, None]},
            "structured_items": [{"evidence": [cite]}, {"evidence": [cite]}],
        }
        md = app.render_md(ata, "português", {"data": "", "fonte": "", "duracao": ""})
        lines = [line for line in md.splitlines() if line.startswith("- sv1-a")]
        self.assertEqual(len(lines), 1)
        self.assertLess(len(lines[0]), app.QUOTE_LIMIT + 20)
        self.assertTrue(lines[0].endswith("…"))


if __name__ == "__main__":
    unittest.main()
