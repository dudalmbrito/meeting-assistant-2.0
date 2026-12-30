"""Interface language (pt/en/zh) of web/index.html, checked with Node."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "web/index.html"


def run_node(test, script):
    node = shutil.which("node")
    if not node:
        test.skipTest("Node.js is unavailable.")
    done = subprocess.run(
        [node, "-"], input=script, text=True, capture_output=True, timeout=10,
        encoding="utf-8",
    )
    test.assertEqual(done.returncode, 0, done.stderr)
    return done.stdout


class InterfaceLanguageTest(unittest.TestCase):
    def setUp(self):
        self.page = PAGE.read_text(encoding="utf-8")
        start = self.page.index("const I18N = {")
        self.dictionary = self.page[start : self.page.index("/* i18n:end */", start)]

    def load_dictionary(self):
        out = run_node(
            self,
            self.dictionary + "\nprocess.stdout.write(JSON.stringify(I18N));",
        )
        return json.loads(out)

    def test_languages_have_the_same_keys_and_placeholders(self):
        i18n = self.load_dictionary()
        self.assertEqual(set(i18n), {"pt", "en", "zh"})
        for lang in ("en", "zh"):
            self.assertEqual(set(i18n[lang]), set(i18n["pt"]), lang)
        for key, text in i18n["pt"].items():
            marks = set(re.findall(r"\{\w+\}", text))
            for lang in ("en", "zh"):
                self.assertTrue(i18n[lang][key].strip(), (lang, key))
                self.assertEqual(set(re.findall(r"\{\w+\}", i18n[lang][key])), marks, (lang, key))

    def test_every_text_used_by_the_page_exists(self):
        keys = set(self.load_dictionary()["pt"])
        script = self.page[self.page.index("/* i18n:end */") :]
        used = {k for k in re.findall(r'\bt\("([^"]+)"', script) if not k.endswith(".")}
        used |= set(re.findall(r'data-i18n(?:-html|-ph|-title|-aria)?="([^"]+)"', self.page))
        # Families looked up by prefix.
        phases = re.search(r"const PHASE_CLASS = \{(.*?)\};", self.page, re.S).group(1)
        used |= {"phase." + p for p in re.findall(r'"?([\w-]+)"?:', phases)}
        used |= {"file." + f for f in ["ata.pdf", "ata.docx", "ata.md", "ata.json",
                                      "transcript.json", "transcricao.txt", "gravacao.wav"]}
        used |= {"tr." + s for s in ["canonical", "ready", "missing", "queued", "generating", "failed"]}
        used |= {"cat." + c for c in ["summary", "fact", "topic", "decision", "proposal",
                                     "risk", "question", "next_step"]}
        self.assertEqual(sorted(used - keys), [])

    def test_minutes_language_follows_the_meeting(self):
        self.assertNotIn('"ma.lang"', self.page)
        begin = self.page.index("const MEETING_TO_ATA")
        finish = self.page.index("function renderLangSeg()", begin)
        run_node(
            self,
            """
const assert = require("node:assert/strict");
const L = {"português":{}, "English":{}, "中文":{}};
let info = {languages:["português","English","中文"], ata_language:"English"};
let uiLang = "zh";
"""
            + self.page[begin:finish]
            + """
assert.equal(defaultAtaLang("pt"), "português");
assert.equal(defaultAtaLang("en"), "English");
assert.equal(defaultAtaLang("zh"), "中文");
assert.equal(defaultAtaLang("auto"), "中文");
uiLang = "pt";
assert.equal(defaultAtaLang("auto"), "português");
info = {languages:["English"], ata_language:"English"};
assert.equal(defaultAtaLang("zh"), "English");
assert.equal(defaultAtaLang("auto"), "English");
""",
        )

    def test_translate_fills_placeholders_and_falls_back_to_portuguese(self):
        begin = self.page.index("const UI_LANGS")
        finish = self.page.index("const uiLocale", begin)
        run_node(
            self,
            """
const assert = require("node:assert/strict");
const store = {get(_k, d) { return "zh"; }};
"""
            + self.dictionary
            + "\n"
            + self.page[begin:finish]
            + """
assert.equal(uiLang, "zh");
assert.equal(t("participantsN", {n: 3}), "3 位参与者");
I18N.zh = {};
assert.equal(t("participantsN", {n: 3}), "3 participantes");
assert.equal(t("unknown.key"), "unknown.key");
""",
        )

    def test_playing_turn_is_the_last_one_started_and_not_finished(self):
        begin = self.page.index("function playingTurn(")
        finish = self.page.index("function markPlaying(", begin)
        run_node(
            self,
            'const assert = require("node:assert/strict");'
            + self.page[begin:finish]
            + """
const turns = [{start_seconds:0, end_seconds:5}, {start_seconds:4, end_seconds:8},
               {start_seconds:null}, {start_seconds:10, end_seconds:12}];
assert.equal(playingTurn(turns, 2), 0);
assert.equal(playingTurn(turns, 4.5), 1);
assert.equal(playingTurn(turns, 9), -1);
assert.equal(playingTurn(turns, 11), 3);
assert.equal(playingTurn([], 1), -1);
""",
        )


if __name__ == "__main__":
    unittest.main()
