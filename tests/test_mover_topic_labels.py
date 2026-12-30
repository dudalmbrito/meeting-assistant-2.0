"""Model-free checks for the short topic headings."""

import json
import tempfile
import unittest
from pathlib import Path

from test_mover_release_minutes import ScriptedServer, evidence

from mover_minutes import legacy_minutes
from mover_release_minutes import generate
from mover_topic_labels import topic_labels


def topic(text):
    return {
        "category": "topic",
        "text": text,
        "owner": None,
        "deadline": None,
        "evidence": [{"segment_id": "s0", "quote": "q"}],
    }


class TopicServer(ScriptedServer):
    def __init__(self, labels):
        super().__init__()
        self.labels = labels

    def call(self, path, body, timeout):
        schema = body["response_format"]["json_schema"]["schema"]["properties"]
        if "labels" in schema:
            self.requests.append(body)
            content = json.dumps({"labels": self.labels})
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            }
        response = super().call(path, body, timeout)
        if "items" in schema:
            payload = json.loads(response["choices"][0]["message"]["content"])
            for item in payload["items"]:
                item["category"] = "topic"
                item["text"] = f"In 1957 the doctor attended birth {item['refs'][0]}"
            response["choices"][0]["message"]["content"] = json.dumps(payload)
        return response


class TopicLabelTests(unittest.TestCase):
    def test_labels_become_titles_and_sentence_stays_as_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            server = TopicServer(["First doctor birth", "Doctor in 1957"])
            items, _, report = generate(
                server, evidence(2), "English", Path(temp), lambda _: None, "auto"
            )
            self.assertEqual(report["topic_labels_status"], "generated")
            self.assertEqual(len(server.requests), 3)
            topics = legacy_minutes(items)["topicos"]
            self.assertEqual(topics[0]["titulo"], "First doctor birth")
            self.assertTrue(topics[0]["resumo"].startswith("In 1957"))

    def test_any_bad_label_keeps_plain_topics(self):
        with tempfile.TemporaryDirectory() as temp:
            server = TopicServer(["Doctor in 1958", "Fine heading"])
            items, _, report = generate(
                server, evidence(2), "English", Path(temp), lambda _: None, "auto"
            )
            self.assertEqual(report["topic_labels_status"], "unavailable")
            topics = legacy_minutes(items)["topicos"]
            self.assertEqual(topics[0]["resumo"], "")
            self.assertTrue(topics[0]["titulo"].startswith("In 1957"))

    def test_no_topics_makes_no_call(self):
        calls = []
        self.assertEqual(
            topic_labels(
                lambda *a: calls.append(a),
                [{"category": "fact", "text": "x"}],
                "English",
            ),
            {},
        )
        self.assertEqual(calls, [])

    def test_long_or_copied_label_is_rejected(self):
        items = [topic("Children were born at home")]
        for bad in (
            "Children were born at home",
            "one two three four five six seven eight",
        ):
            with self.assertRaises(ValueError):
                topic_labels(
                    lambda m, s, b=bad: (json.dumps({"labels": [b]}), {}),
                    items,
                    "English",
                )


if __name__ == "__main__":
    unittest.main()
