"""Speaker name suggestions from the transcript. No model, no audio."""

import unittest

from mover_speaker_hints import speaker_suggestions


def turn(index, speaker, text, start, *, state="assigned", uncertain=False, end=None):
    return {
        "segment_id": f"sv1-{index:04d}",
        "speaker_id": speaker,
        "speaker_state": state,
        "attribution_uncertain": uncertain,
        "text": text,
        "start_seconds": start,
        "end_seconds": start + 2 if end is None else end,
    }


def with_words(item, edges=(), *, overlap=()):
    """Word positions as the display turns store them; given indexes are edges."""
    words, position = [], 0
    for index, word in enumerate(item["text"].split()):
        start = item["text"].index(word, position)
        position = start + len(word)
        state = "assigned"
        if index in edges:
            state = "partial_coverage"
        if index in overlap:
            state = "overlap_or_transition"
        words.append(
            {
                "source_segment_id": f"{item['segment_id']}:w{index}",
                "characters": [start, position],
                "speaker_id": item["speaker_id"] if state == "assigned" else None,
                "speaker_state": state,
            }
        )
    return {**item, "words": words, "attribution_uncertain": bool(edges or overlap)}


AMI = [
    turn(1, "speaker_001", "So, first of all, just to kind of make sure that we all know each other, I'm Laura, and I'm", 68),
    turn(2, "speaker_001", "the project manager.", 73),
    turn(3, "speaker_003", "Hi, I'm David, and I'm supposed to be an industrial designer.", 77),
    turn(4, "speaker_002", "And I'm Andrew, and I'm our marketing expert.", 82),
    turn(5, "speaker_004", "I'm Greg, and I'm major interface.", 86),
    turn(6, "speaker_004", "I'm a small, cute, and furry, and, uh, when the plant becomes real.", 268),
]


def only(result, speaker):
    return [(s["name"], s["role"], s["kind"], s["confidence"]) for s in result["suggestions"].get(speaker, [])]


class SpeakerHintsTest(unittest.TestCase):
    def test_ami_introductions(self):
        result = speaker_suggestions(AMI)
        self.assertEqual(
            only(result, "speaker_001"),
            [("Laura", "Gerente de projeto", "autoapresentacao", "alta")],
        )
        self.assertEqual(
            only(result, "speaker_003"),
            [("David", "Designer industrial", "autoapresentacao", "alta")],
        )
        self.assertEqual(
            only(result, "speaker_002"), [("Andrew", "Marketing", "autoapresentacao", "alta")]
        )
        # "major interface" is not a known role, and "a small, cute" is no name.
        self.assertEqual(only(result, "speaker_004"), [("Greg", None, "autoapresentacao", "alta")])
        self.assertEqual(result["conflicts"], [])
        laura = result["suggestions"]["speaker_001"][0]
        self.assertEqual(laura["segment_ids"], ["sv1-0001", "sv1-0002"])
        self.assertEqual(laura["start_seconds"], 68)

    def test_role_in_a_later_turn_of_the_same_speaker(self):
        turns = [
            turn(1, "s1", "Hello everyone, I'm Laura, and I'm", 1),
            turn(2, "s2", "Hi.", 4),
            turn(3, "s1", "the project manager.", 6),
        ]
        (item,) = speaker_suggestions(turns)["suggestions"]["s1"]
        self.assertEqual((item["name"], item["role"]), ("Laura", "Gerente de projeto"))
        self.assertEqual(item["segment_ids"], ["sv1-0001", "sv1-0003"])

    def test_small_cute_and_furry_is_not_a_name(self):
        result = speaker_suggestions([AMI[5]])
        self.assertEqual(result, {"suggestions": {}, "conflicts": []})

    def test_portuguese_introduction_with_role(self):
        result = speaker_suggestions([turn(1, "s1", "Bom dia, eu sou a Renata, relatora desta comissão.", 3)])
        self.assertEqual(only(result, "s1"), [("Renata", "Relatora", "autoapresentacao", "alta")])

    def test_role_only_introduction(self):
        result = speaker_suggestions([turn(1, "s1", "Como coordenadora, eu abro a sessão.", 3)])
        self.assertEqual(only(result, "s1"), [(None, "Coordenadora", "autoapresentacao", "alta")])

    def test_valid_handover_goes_to_the_next_speaker(self):
        turns = [
            turn(1, "s1", "Obrigado a todos. Passo a palavra à Renata.", 10, end=14),
            turn(2, "s2", "Obrigada, presidente.", 17),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Renata", None, "passagem", "media")])
        self.assertEqual(only(result, "s1"), [])

    def test_handover_with_name_before_the_cue(self):
        turns = [
            turn(1, "s1", "Thanks. Andrew, go ahead.", 10, end=12),
            turn(2, "s2", "Sure, so the market research shows...", 13),
        ]
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [("Andrew", None, "passagem", "media")])

    def test_invalid_handovers(self):
        cue = "Passo a palavra à Renata."
        same_speaker = [turn(1, "s1", cue, 10, end=12), turn(2, "s2", "...", 13, state="unassigned"), turn(3, "s1", "Renata?", 14)]
        too_late = [turn(1, "s1", cue, 10, end=12), turn(2, "s2", "Obrigada.", 52)]
        uncertain = [turn(1, "s1", cue, 10, end=12), turn(2, "s2", "Obrigada.", 13, uncertain=True)]
        uncertain_cue = [turn(1, "s1", cue, 10, end=12, uncertain=True), turn(2, "s2", "Obrigada.", 13)]
        followed_by_self = [turn(1, "s1", cue, 10, end=12), turn(2, "s1", "Pode começar.", 13)]
        for turns in (same_speaker, too_late, uncertain, uncertain_cue, followed_by_self):
            with self.subTest(turns=turns):
                self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_addressing_someone_by_role_names_nobody(self):
        turns = [
            turn(1, "s1", "Como designer, você vai preparar o protótipo.", 10),
            turn(2, "s2", "Combinado.", 13),
        ]
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_same_name_for_two_speakers_is_a_conflict(self):
        turns = [
            turn(1, "s1", "I'm Laura, the project manager.", 1),
            turn(2, "s2", "Hi, I'm Laura too.", 5),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(result["conflicts"], [{"type": "nome", "value": "Laura", "speakers": ["s1", "s2"]}])
        self.assertEqual(only(result, "s1"), [(None, "Gerente de projeto", "autoapresentacao", "alta")])
        self.assertNotIn("s2", result["suggestions"])

    def test_same_role_for_two_speakers_is_a_conflict(self):
        turns = [
            turn(1, "s1", "I'm the project manager.", 1),
            turn(2, "s2", "Actually I am the project manager.", 5),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(result["conflicts"], [{"type": "papel", "value": "Gerente de projeto", "speakers": ["s1", "s2"]}])
        self.assertEqual(result["suggestions"], {})

    def test_quote_is_literal_and_short(self):
        long_text = "word " * 120 + "and by the way I'm Laura, and I'm the project manager. " + "more " * 120
        result = speaker_suggestions([turn(1, "s1", long_text, 1), *AMI[2:5]])
        for items in result["suggestions"].values():
            for item in items:
                self.assertLessEqual(len(item["quote"]), 200)
        (laura,) = result["suggestions"]["s1"]
        self.assertIn(laura["quote"], long_text.strip())
        self.assertIn("I'm Laura", laura["quote"])
        for source in AMI[2:5]:
            for item in result["suggestions"][source["speaker_id"]]:
                self.assertIn(item["quote"], source["text"])

    def test_edge_word_at_the_end_still_suggests(self):
        # The real ES2002a turn: "expert." is the one partly covered word, so
        # the name stands and the role that falls on it is dropped.
        andrew = with_words(turn(1, "speaker_002", "And I'm Andrew, and I'm our marketing expert.", 82), {7})
        self.assertEqual(
            only(speaker_suggestions([andrew]), "speaker_002"),
            [("Andrew", None, "autoapresentacao", "alta")],
        )
        andrew = with_words(turn(1, "speaker_002", "And I'm Andrew, our marketing expert, as you know.", 82), {8})
        self.assertEqual(
            only(speaker_suggestions([andrew]), "speaker_002"),
            [("Andrew", "Marketing", "autoapresentacao", "alta")],
        )

    def test_edge_word_at_the_start_still_suggests(self):
        greg = with_words(turn(1, "speaker_004", "I'm Greg, and I'm major interface.", 86), {0})
        self.assertEqual(
            only(speaker_suggestions([greg]), "speaker_004"),
            [("Greg", None, "autoapresentacao", "alta")],
        )

    def test_too_many_edge_words_suggest_nothing(self):
        text = "Well um so I'm Greg and I'm here for the interface work today okay right"
        greg = with_words(turn(1, "s4", text, 86), {0, 1, 2, 13, 14})
        self.assertEqual(speaker_suggestions([greg])["suggestions"], {})

    def test_cue_on_an_edge_word_suggests_nothing(self):
        greg = with_words(turn(1, "s4", "Hello there, I'm Greg", 86), {3})
        self.assertEqual(speaker_suggestions([greg])["suggestions"], {})
        role = with_words(turn(1, "s4", "Hello there, I am the moderator", 86), {5})
        self.assertEqual(speaker_suggestions([role])["suggestions"], {})

    def test_overlap_still_blocks(self):
        greg = with_words(turn(1, "s4", "I'm Greg, and I'm major interface.", 86), {0}, overlap={5})
        self.assertEqual(speaker_suggestions([greg])["suggestions"], {})

    def test_edge_tolerated_turn_counts_for_a_handover(self):
        turns = [
            turn(1, "s1", "Passo a palavra à Renata.", 10, end=12),
            with_words(turn(2, "s2", "Obrigada, presidente, bom dia a todos.", 13), {5}),
        ]
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [("Renata", None, "passagem", "media")])

    def test_imported_rows_are_ignored(self):
        rows = [
            {
                "segment_id": "import-000001",
                "speaker_id": "Ana",
                "speaker_state": "assigned",
                "text": "Eu sou a Ana, relatora.",
                "start_seconds": None,
                "end_seconds": None,
            }
        ]
        self.assertEqual(speaker_suggestions(rows), {"suggestions": {}, "conflicts": []})


    # Lowercase transcripts (AMI IS1009a, ES2005a): names only after strong cues.
    LOWER_FILLER = turn(
        90, "s9", "okay so we have to design a new remote control and it should be cheap and nice to use " * 2, 900
    )

    def test_lowercase_transcript_accepts_name_after_strong_cue(self):
        turns = [
            turn(1, "s1", "as you already know i'm betsy i'm the project manager for today", 1),
            turn(2, "s2", "my name is france and i'm a user interface my role is", 5),
            turn(3, "s3", "hello my name's eileen, nice to meet you", 9),
            self.LOWER_FILLER,
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s1"), [("Betsy", "Gerente de projeto", "autoapresentacao", "media")])
        self.assertEqual(only(result, "s2"), [("France", "Designer de interface", "autoapresentacao", "media")])
        self.assertEqual(only(result, "s3"), [("Eileen", None, "autoapresentacao", "media")])
        self.assertIn("i'm betsy", result["suggestions"]["s1"][0]["quote"])

    def test_lowercase_name_needs_a_boundary_after_it(self):
        turns = [turn(1, "s1", "i'm john v and so on", 1), self.LOWER_FILLER]
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_lowercase_common_words_are_not_names(self):
        for text in (
            "i'm going to share my screen",
            "i'm not sure about that",
            "i'm just checking",
            "my name is not important",
            "i'm sorry, i'm late",
            "i'm fine. i'm here and i'm glad",
            "i'm gonna start, i'm afraid",
            "i am supposed to talk",
            "i'm really happy and i'm also ready",
            "eu sou o responsável, me chamo e",
        ):
            with self.subTest(text=text):
                turns = [turn(1, "s1", text, 1), self.LOWER_FILLER]
                self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_capitalized_transcript_keeps_requiring_a_capital(self):
        turns = [
            turn(1, "s1", "Hello everyone, I'm laura, and we will look at the Remote Control today.", 1),
            turn(2, "s2", "Thanks Laura. The Budget is Twelve Euros, said Marketing in Paris.", 5),
        ]
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    # ASR stops inside a role phrase (AMI IS1000a).
    def test_asr_stops_inside_the_role_are_ignored(self):
        text = "I wanted to. To be sure. I'm the. The industrial. Designer."
        result = speaker_suggestions([turn(1, "s1", text, 1)])
        self.assertEqual(only(result, "s1"), [(None, "Designer industrial", "autoapresentacao", "alta")])
        self.assertIn(result["suggestions"]["s1"][0]["quote"], text)
        self.assertIn("I'm the. The industrial. Designer.", result["suggestions"]["s1"][0]["quote"])

    def test_asr_stop_after_i_am_does_not_join_a_new_sentence(self):
        result = speaker_suggestions([turn(1, "s1", "Yes I am. Marketing will pay for it.", 1)])
        self.assertEqual(result["suggestions"], {})

    # New forms.
    def test_my_name_is_short_form(self):
        result = speaker_suggestions([turn(1, "s1", "Hello. My name's Frank, I'm the marketing expert.", 1)])
        self.assertEqual(only(result, "s1"), [("Frank", "Marketing", "autoapresentacao", "alta")])

    def test_my_role_is(self):
        result = speaker_suggestions([turn(1, "s1", "Yeah, my role is industrial designer.", 1)])
        self.assertEqual(only(result, "s1"), [(None, "Designer industrial", "autoapresentacao", "alta")])
        result = speaker_suggestions([turn(1, "s1", "And my role is the project manager.", 1)])
        self.assertEqual(only(result, "s1"), [(None, "Gerente de projeto", "autoapresentacao", "alta")])

    def test_being_and_as_when_the_speaker_talks_of_themself(self):
        for text, role in (
            ("Yeah, uh, being as a marketing expert expert I will like to say this.", "Marketing"),
            ("Being the designer, I think we need buttons.", "Designer"),
            ("As a project manager I want this done by Friday.", "Gerente de projeto"),
            ("I'll speak as the industrial designer here.", "Designer industrial"),
        ):
            with self.subTest(text=text):
                result = speaker_suggestions([turn(1, "s1", text, 1)])
                self.assertEqual(only(result, "s1"), [(None, role, "autoapresentacao", "alta")])

    def test_as_a_role_about_someone_else_names_nobody(self):
        for text in (
            "As a designer, you should look at this.",
            "She works as the project manager. You know that.",
            "Being a designer is hard work.",
        ):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 1)])["suggestions"], {})

    def test_user_interface_without_designer_and_marketing_alone(self):
        result = speaker_suggestions([turn(1, "s1", "And I'm a user interface.", 1)])
        self.assertEqual(only(result, "s1"), [(None, "Designer de interface", "autoapresentacao", "alta")])
        result = speaker_suggestions([turn(1, "s1", "I'm marketing. So.", 1)])
        self.assertEqual(only(result, "s1"), [(None, "Marketing", "autoapresentacao", "alta")])

    # "this is X" is about things, not people.
    def test_this_is_names_nothing(self):
        for text in (
            "So this isn't Sony. This is Crown, the one we're wearing.",
            "This is Laura's idea.",
            "Aqui é o Brasil, pessoal.",
        ):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 1)])["suggestions"], {})

    def test_this_is_x_speaking(self):
        result = speaker_suggestions([turn(1, "s1", "Hi, this is Laura speaking.", 1)])
        self.assertEqual(only(result, "s1"), [("Laura", None, "autoapresentacao", "alta")])
        result = speaker_suggestions([turn(1, "s1", "Bom dia, aqui é a Renata falando.", 1)])
        self.assertEqual(only(result, "s1"), [("Renata", None, "autoapresentacao", "alta")])


if __name__ == "__main__":
    unittest.main()
