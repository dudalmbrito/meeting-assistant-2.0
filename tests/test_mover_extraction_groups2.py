"""Model-free regressions for stray group refs, turn-edge words and the owner rule."""

import json
import tempfile
import unittest
from pathlib import Path

from mover_product import edge_words_removed
from mover_release_minutes import ROLE_ACTIONS, generate, local_refs
from test_mover_release_minutes import ScriptedServer, evidence


def request(refs):
    return [{"role": "user", "content": json.dumps([{"ref": ref} for ref in refs])}]


class LocalRefTests(unittest.TestCase):
    def test_refs_outside_the_group_are_dropped(self):
        raw = json.dumps(
            {"items": [{"refs": [65, 66]}, {"refs": [65]}, {"refs": [67]}]}
        )
        result = json.loads(local_refs(request([66, 67]), raw))
        self.assertEqual(
            [item["refs"] for item in result["items"]], [[66], [65], [67]]
        )

    def test_non_json_response_is_unchanged(self):
        self.assertEqual(local_refs(request([1]), "not json"), "not json")

    def test_owner_rule_is_in_the_prompt(self):
        self.assertIn("never the speaker who hands it out", ROLE_ACTIONS)

    def test_classification_rules_are_in_the_prompt(self):
        self.assertIn("is a question, not a decision", ROLE_ACTIONS)
        self.assertIn("are never actions", ROLE_ACTIONS)


class StrayRefServer(ScriptedServer):
    """Every finding also cites the span before its own, as the model did."""

    def call(self, path, body, timeout):
        answer = super().call(path, body, timeout)
        if "items" in body["response_format"]["json_schema"]["schema"]["properties"]:
            message = answer["choices"][0]["message"]
            result = json.loads(message["content"])
            for item in result["items"]:
                ref = item["refs"][0]
                item["refs"] = [max(1, ref - 1), ref]
            message["content"] = json.dumps(result)
        return answer


class GroupTests(unittest.TestCase):
    def test_groups_keep_findings_that_cite_the_previous_span(self):
        rows = evidence(12)
        for row in rows:
            row["text"] = "Evidence " + "y" * 1500
        with tempfile.TemporaryDirectory() as temp:
            items, _, report = generate(
                StrayRefServer(), rows, "English", Path(temp), lambda _: None, "auto"
            )
        self.assertEqual(report["processed_source_spans"], 12)
        self.assertEqual(sum(item["category"] == "fact" for item in items), 12)


class EdgeWordTests(unittest.TestCase):
    @staticmethod
    def rows(*states):
        return {
            f"w{index}": {"speaker_state": state, "speaker_id": speaker}
            for index, (state, speaker) in enumerate(states)
        }

    def test_two_edge_words_do_not_make_the_quote_uncertain(self):
        rows = self.rows(
            ("partial_coverage", None),
            *[("assigned", "speaker_001")] * 12,
            ("partial_coverage", None),
        )
        ids = list(rows)
        self.assertEqual(edge_words_removed(ids, rows), ids[1:13])

    def test_other_quotes_stay_unchanged(self):
        edge = ("partial_coverage", None)
        one = ("assigned", "speaker_001")
        cases = [
            self.rows(edge, *[one] * 12, ("overlap_or_transition", None)),
            self.rows(edge, *[one] * 11, ("assigned", "speaker_002")),
            self.rows(edge, one, one),
        ]
        for rows in cases:
            ids = list(rows)
            self.assertEqual(edge_words_removed(ids, rows), ids)


if __name__ == "__main__":
    unittest.main()
