"""Model-free checks for translation validation, retries and failure reasons."""

import json
import re
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from test_mover_product import ROWS, document

from mover_delivery_translation import (
    TranslationRejected,
    cached,
    failure_reason,
    missing_numbers,
    partial_path,
    prepare_languages,
    translate,
    translation_fields,
)
from mover_minutes import OutputLimit
from mover_product import MeetingFiles, read_json, write_json


def minutes(texts):
    data = document()
    data["meta"]["idioma"] = "português"
    data["fatos"] = list(texts)
    return data


class Server:
    """Answers with ``rewrite(text, call)`` for each requested field."""

    def __init__(self, rewrite=lambda text, call: "EN " + text, raw=None):
        self.rewrite = rewrite
        self.raw = raw
        self.calls = []

    def tokens(self, messages):
        return 80

    def generate(self, messages, schema):
        rows = json.loads(messages[1]["content"])
        self.calls.append((messages[0]["content"], [row["id"] for row in rows]))
        call = len(self.calls)
        if self.raw:
            override = self.raw(rows, call)
            if override is not None:
                return override, {}
        return json.dumps(
            {
                "items": [
                    {"id": r["id"], "text": self.rewrite(r["text"], call)} for r in rows
                ]
            },
            ensure_ascii=False,
        ), {}


def english_numbers(text, call):
    # A correct English rendering changes the Brazilian separators.
    text = re.sub(r"(\d)\.(\d{3})", r"\1,\2", text)
    return "EN " + re.sub(r"(\d),(\d)\b", r"\1.\2", text)


class NumberTests(unittest.TestCase):
    def test_locale_formats_are_equivalent(self):
        for source, output in [
            ("R$ 2.400", "R$2,400"),
            ("R$ 2.400", "2400 雷亚尔"),
            ("3.5 to 5 km", "3,5 a 5 km"),
            ("R$ 1.500,00", "R$1,500.00"),
            ("11 filhos", "十一个孩子"),
            ("6 anos", "六岁"),
            ("às 10:30", "at 10:30"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(missing_numbers(source, output)[0], [])

    def test_lost_or_changed_numbers_are_rejected(self):
        self.assertTrue(missing_numbers("R$ 2.400", "R$ 2,500")[0])
        self.assertTrue(missing_numbers("em 30 dias", "in a month")[0])
        self.assertTrue(missing_numbers("às 10:30", "at 10:45")[0])

    def test_spelled_numbers_may_become_digits_but_are_flagged(self):
        missing, added = missing_numbers("age of six", "6岁")
        self.assertEqual(missing, [])
        self.assertEqual(len(added), 1)
        self.assertEqual(missing_numbers("um carro", "一辆车"), ([], []))
        self.assertEqual(missing_numbers("1 carro", "一辆车")[0], [])


class TranslateTests(unittest.TestCase):
    def test_real_failure_pattern_now_translates(self):
        source = minutes(
            [
                "Carlos depositou R$ 2.400 para um fornecedor.",
                "A impressora custava R$ 3.000 e seria entregue em 30 dias.",
                "O trajeto tinha de 3,5 a 5 quilômetros.",
            ]
        )
        result = translate(Server(english_numbers), source, "English")
        self.assertEqual(
            result["fatos"][0], "EN Carlos depositou R$ 2,400 para um fornecedor."
        )
        self.assertNotIn("numeric_mismatch", json.dumps(result["translation_review"]))

    def test_rejected_field_is_retried_with_the_reason(self):
        server = Server(
            lambda text, call: (
                "EN " + (text.replace("30", "trinta") if call == 1 else text)
            )
        )
        result = translate(server, minutes(["Entrega em 30 dias."]), "English")
        self.assertEqual(result["fatos"][0], "EN Entrega em 30 dias.")
        self.assertEqual(len(server.calls), 2)
        self.assertIn("numeric_mismatch", server.calls[1][0])
        self.assertEqual(result["translation_review"], [])

    def test_one_bad_field_keeps_its_original_and_the_language_survives(self):
        texts = [f"Fato {n}." for n in range(1, 9)] + ["Prazo de 30 dias."]
        server = Server(lambda text, call: "EN " + text.replace("30", "trinta"))
        result = translate(server, minutes(texts), "English")
        self.assertEqual(result["fatos"][0], "EN Fato 1.")
        self.assertEqual(result["fatos"][-1], "Prazo de 30 dias.")
        self.assertEqual(
            [row["check"] for row in result["translation_review"]], ["numeric_mismatch"]
        )

    def test_many_bad_fields_fail_with_a_named_reason(self):
        texts = [f"Item {n} custa {n}0 reais." for n in range(1, 9)]
        server = Server(lambda text, call: "EN sem números")
        with self.assertRaises(TranslationRejected) as caught:
            translate(server, minutes(texts), "English")
        self.assertEqual(caught.exception.check, "numeric_mismatch")
        self.assertIn("fields unresolved", caught.exception.detail)

    def test_missing_id_and_invalid_json_are_retried(self):
        def raw(rows, call):
            if call == 1:
                return "{not json"
            if call == 2:
                return json.dumps(
                    {"items": [{"id": rows[0]["id"], "text": "EN " + rows[0]["text"]}]}
                )
            return None

        server = Server(raw=raw)
        result = translate(server, minutes(["Um.", "Dois."]), "English")
        self.assertEqual(result["translation_review"], [])
        self.assertTrue(all(text.startswith("EN ") for text in result["fatos"]))

    def test_output_limit_falls_back_to_single_fields(self):
        def raw(rows, call):
            if len(rows) > 1:
                raise OutputLimit({}, "")

        result = translate(Server(raw=raw), minutes(["Um.", "Dois."]), "English")
        self.assertTrue(all(text.startswith("EN ") for text in result["fatos"]))

    def test_runtime_errors_still_fail_the_language(self):
        class Broken(Server):
            def generate(self, messages, schema):
                raise RuntimeError("llama-server saiu antes de responder.")

        with self.assertRaises(RuntimeError):
            translate(Broken(), minutes(["Um."]), "English")


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(folder)
        self.files = MeetingFiles(folder, "fixture")
        write_json(
            self.files.file("transcript.json"),
            {"segments": ROWS, "timestamp_complete": True},
        )
        texts = [f"Fato número {n}." for n in range(1, 13)]
        data = minutes(texts)
        data["generation_status"] = "complete"
        self.revision = self.files.publish(data)
        self.enterContext(
            patch(
                "mover_delivery_translation.deployment",
                return_value=("fixture", "fixture", {}),
            )
        )

    def run_with(self, server):
        @contextmanager
        def factory(*args, **kwargs):
            yield server

        with self.assertLogs("meeting_assistant", "INFO") as logs:
            states = prepare_languages(
                self.files,
                self.revision,
                self.folder,
                threading.Event(),
                server_factory=factory,
            )
        return states, "\n".join(logs.output)

    def test_failure_reason_is_recorded_and_logged(self):
        states, logs = self.run_with(Server(lambda text, call: "EN sem números"))
        self.assertEqual(states["English"]["reason"], "numeric_mismatch")
        self.assertIn("fields unresolved", states["English"]["detail"])
        saved = read_json(self.files.file(f"translation-state-{self.revision}.json"))
        self.assertEqual(saved["languages"]["English"]["reason"], "numeric_mismatch")
        self.assertIn("Translation English failed: numeric_mismatch", logs)
        self.assertNotIn("Fato número", logs)

    def test_retry_resumes_validated_groups(self):
        class Crash(Server):
            def generate(self, messages, schema):
                if len(self.calls) == 1 and "English" in messages[0]["content"]:
                    raise RuntimeError("llama-server excedeu o tempo limite.")
                return super().generate(messages, schema)

        first = Crash()
        states, _ = self.run_with(first)
        self.assertEqual(states["English"]["reason"], "runtime")
        self.assertTrue(partial_path(self.files, self.revision, "English").is_file())
        self.assertEqual(states["中文"]["state"], "ready")

        second = Server()
        states, _ = self.run_with(second)
        self.assertEqual(states["English"]["state"], "ready")
        total = len(translation_fields(self.files.display(self.revision)))
        self.assertEqual([len(ids) for _, ids in second.calls], [total - 8])
        self.assertFalse(partial_path(self.files, self.revision, "English").exists())
        self.assertEqual(
            cached(self.files, self.revision, "English")["fatos"][0],
            "EN Fato número 1.",
        )

    def test_classification(self):
        self.assertEqual(failure_reason(TimeoutError())["reason"], "timeout")
        self.assertEqual(failure_reason(RuntimeError("x"))["reason"], "runtime")
        self.assertEqual(failure_reason(OutputLimit({}, ""))["reason"], "output_limit")
        self.assertEqual(
            failure_reason(json.JSONDecodeError("x", "", 0))["reason"], "json"
        )


if __name__ == "__main__":
    unittest.main()


class AtomicWriteTests(unittest.TestCase):
    def test_state_write_survives_a_brief_windows_sharing_violation(self):
        from mover_product import write_json as write

        original = Path.replace
        failures = []

        def flaky(self, target):
            if len(failures) < 2:
                failures.append(1)
                raise PermissionError(13, "file in use")
            return original(self, target)

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "state.json"
            with patch.object(Path, "replace", flaky):
                write(target, {"schema_version": 1, "ok": True})
            self.assertEqual(read_json(target)["ok"], True)
            self.assertEqual(len(failures), 2)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["state.json"])
