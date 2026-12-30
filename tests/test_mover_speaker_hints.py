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
            turn(2, "s2", "Thanks for that. The Budget is Twelve Euros, said Marketing in Paris.", 5),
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


def handover_case(call, reply="Obrigado pela oportunidade.", *, gap=3, thanks=None):
    """Caller s1 ends with call; s2 starts gap seconds later; s1 thanks after."""
    turns = [turn(1, "s1", call, 10, end=20), turn(2, "s2", reply, 20 + gap, end=60 + gap)]
    if thanks is not None:
        turns.append(turn(3, "s1", thanks, 62 + gap, end=70 + gap))
    return turns


LONG = (
    "Antes de ouvirmos os convidados, quero registrar que este tema exige atenção, "
    "porque os números de acidentes no trabalho são altos e crescem a cada ano, "
    "com impacto direto nas famílias, na Previdência e no sistema de saúde, e por "
    "isso esta comissão vai acompanhar de perto cada proposta que surgir aqui hoje."
)


class FloorHandoverTest(unittest.TestCase):
    def test_title_and_interposed_clause(self):
        call = (
            "Mas, ao tempo em que eu agradeço a presença de todos, eu passo a palavra "
            "para o Dr. Luiz Fabiano Costa fazer uso desse instante."
        )
        result = speaker_suggestions(handover_case(call))
        self.assertEqual(only(result, "s2"), [("Luiz Fabiano Costa", None, "passagem", "media")])
        self.assertIn("Dr. Luiz Fabiano Costa", result["suggestions"]["s2"][0]["quote"])

    def test_clause_between_cue_and_name(self):
        call = "Passo a palavra, ao tempo em que agradeço a presença de todos, para o Dr. Luiz Fabiano Costa."
        self.assertEqual(only(speaker_suggestions(handover_case(call)), "s2"),
                         [("Luiz Fabiano Costa", None, "passagem", "media")])

    def test_other_handover_verbs_and_titles(self):
        cases = {
            "Concedo a palavra à deputada Ana Paula Lima.": "Ana Paula Lima",
            "Vou conceder a palavra agora ao Professor Marcos.": "Marcos",
            "Passarei a palavra, inicialmente, à Sra. Helena.": "Helena",
            "Com a palavra, o Vereador Carlos.": "Carlos",
            "Com a palavra a Renata.": "Renata",
            "A palavra está com a Renata.": "Renata",
            "A palavra fica com o Senador Paulo Souza.": "Paulo Souza",
            "Convido a Dra. Silvia a fazer uso da palavra.": "Silvia",
            "Convido o Gustavo de Paula Oliveira para falar.": "Gustavo de Paula Oliveira",
            "Por favor, Renata, a palavra está contigo. Seja bem-vinda.": "Renata",
            "Então, passo a palavra ao Antônio Benedito Gonçalves, por favor.": "Antônio Benedito Gonçalves",
        }
        for call, name in cases.items():
            with self.subTest(call=call):
                self.assertEqual(only(speaker_suggestions(handover_case(call)), "s2"),
                                 [(name, None, "passagem", "media")])

    def test_cue_split_by_an_unattributed_word(self):
        turns = [
            turn(1, "s1", "Te ouço bem. Então, passo a", 10, end=14),
            turn(2, None, "palavra", 14, state="overlap_or_transition", uncertain=True, end=15),
            turn(3, "s1", "ao Antônio Benedito Gonçalves.", 15, end=18),
            turn(4, "s2", "Boa tarde,", 19, uncertain=True, end=20),
            turn(5, "s2", "da plenária. Faltou um pouco da minha história.", 23, end=30),
        ]
        self.assertEqual(only(speaker_suggestions(turns), "s2"),
                         [("Antônio Benedito Gonçalves", None, "passagem", "media")])

    def test_future_call_only_when_the_next_speaker_follows(self):
        call = "Eu vou passar a palavra inicialmente ao doutor Luiz Fabiano, e na sequência ouviremos os que estão virtualmente."
        self.assertEqual(only(speaker_suggestions(handover_case(call)), "s2"),
                         [("Luiz Fabiano", None, "passagem", "media")])
        self.assertEqual(speaker_suggestions(handover_case(call + " " + LONG))["suggestions"], {})

    def test_call_in_the_middle_of_the_speech_names_nobody(self):
        call = "Passo a palavra ao Dr. Luiz Fabiano. " + LONG
        self.assertEqual(speaker_suggestions(handover_case(call))["suggestions"], {})

    def test_courtesy_after_the_call_is_fine(self):
        call = "Passo a palavra à Renata. Seja bem-vinda. Por favor. Boa tarde."
        self.assertEqual(only(speaker_suggestions(handover_case(call)), "s2"),
                         [("Renata", None, "passagem", "media")])

    def test_two_names_in_one_call_name_nobody(self):
        for call in (
            "Vou passar a palavra, inicialmente, ao Dr. Luiz e, na sequência, à Dra. Renata.",
            "Passo a palavra à Renata e Silvia.",
            "Renata e Silvia, por favor.",
        ):
            with self.subTest(call=call):
                self.assertEqual(speaker_suggestions(handover_case(call))["suggestions"], {})

    def test_next_speaker_too_late(self):
        call = "Passo a palavra à Renata."
        self.assertEqual(speaker_suggestions(handover_case(call, gap=60))["suggestions"], {})
        self.assertEqual(only(speaker_suggestions(handover_case(call, gap=25)), "s2"),
                         [("Renata", None, "passagem", "media")])

    def test_institution_or_lowercase_after_the_cue_is_not_a_name(self):
        for call in (
            "Vou passar a palavra agora para uma trabalhadora da Voz das Mulheres.",
            "Passo a palavra à Comissão de Direitos Humanos.",
            "Eu te passo a palavra, por favor.",
        ):
            with self.subTest(call=call):
                self.assertEqual(speaker_suggestions(handover_case(call))["suggestions"], {})

    def test_greeting_or_consulting_names_nobody(self):
        for call in ("Boa tarde, Renata.", "Eu consulto se a Renata Rote Ruiz está conectada."):
            with self.subTest(call=call):
                self.assertEqual(speaker_suggestions(handover_case(call))["suggestions"], {})

    def test_uncertain_turn_of_a_third_speaker_blocks_the_handover(self):
        turns = [
            turn(1, "s1", "Passo a palavra à Renata.", 10, end=12),
            turn(2, "s3", "Pela ordem!", 12, uncertain=True, end=13),
            turn(3, "s2", "Obrigada.", 14),
        ]
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})


class ThanksTest(unittest.TestCase):
    def test_thanks_alone_is_medium(self):
        for thanks, name in (
            ("Muito obrigado, Antônio. Essa sua emoção é reflexo de um drama.", "Antônio"),
            ("Muito obrigado. Muito obrigado, Luiz Fabiano. Agora seguimos.", "Luiz Fabiano"),
            ("Bem, muito obrigado, Orlando Silva, por essa oportunidade.", "Orlando Silva"),
            ("Eu que agradeço, doutor Gustavo. E assim encerramos.", "Gustavo"),
            ("Obrigada, Dra. Renata.", "Renata"),
        ):
            with self.subTest(thanks=thanks):
                turns = [turn(1, "s2", "Era isso que eu tinha a dizer.", 10, end=20), turn(2, "s1", thanks, 22)]
                self.assertEqual(only(speaker_suggestions(turns), "s2"),
                                 [(name, None, "agradecimento", "media")])

    def test_handover_and_thanks_agree(self):
        turns = handover_case(
            "Eu passo a palavra para o Dr. Luiz Fabiano Costa.",
            thanks="Muito obrigado, Luiz Fabiano. Seguimos.",
        )
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Luiz Fabiano Costa", None, "passagem", "alta")])
        self.assertIn("Muito obrigado, Luiz Fabiano", result["suggestions"]["s2"][0]["confirmation_quote"])
        self.assertEqual(result["conflicts"], [])

    def test_handover_and_thanks_disagree(self):
        turns = handover_case("Passo a palavra à Renata.", thanks="Muito obrigado, Silvia.")
        result = speaker_suggestions(turns)
        self.assertEqual(result["suggestions"], {})
        self.assertEqual(result["conflicts"], [{"type": "passagem", "value": "Renata / Silvia", "speakers": ["s2"]}])

    def test_thanks_without_a_previous_speaker(self):
        turns = [
            turn(1, "s1", "Chamando os convidados. Renata Rote Ruiz, me ouve?", 10, end=14),
            turn(2, None, "Renata.", 15, state="no_timestamp", uncertain=True),
            turn(3, "s1", "Obrigado, Renata. Silvia Helena Santos?", 18),
        ]
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})
        self.assertEqual(speaker_suggestions([turn(1, "s1", "Obrigado, Renata.", 5)])["suggestions"], {})

    def test_thanks_to_someone_who_did_not_just_speak(self):
        long_ago = [turn(1, "s2", "Era isso.", 10, end=20), turn(2, "s1", "Obrigado, Renata.", 80)]
        self.assertEqual(speaker_suggestions(long_ago)["suggestions"], {})
        third = [
            turn(1, "s2", "Era isso.", 10, end=20),
            turn(2, "s3", "Aparte rápido.", 20, uncertain=True, end=21),
            turn(3, "s1", "Obrigado, Renata.", 22),
        ]
        self.assertEqual(speaker_suggestions(third)["suggestions"], {})
        late_in_speech = [
            turn(1, "s2", "Era isso.", 10, end=20),
            turn(2, "s1", "Bom, seguimos com a pauta e depois agradeço, obrigado, Renata.", 22),
        ]
        self.assertEqual(speaker_suggestions(late_in_speech)["suggestions"], {})

    def test_thanks_without_a_name_or_greeting_names_nobody(self):
        for text in ("Obrigado, deputado.", "Muito obrigado, senhor, tá bom?", "Obrigada. Boa tarde a todos.", "Boa tarde, Renata."):
            with self.subTest(text=text):
                turns = [turn(1, "s2", "Era isso.", 10, end=20), turn(2, "s1", text, 22)]
                self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_same_name_from_handovers_on_two_speakers_is_a_conflict(self):
        turns = [
            turn(1, "s1", "Passo a palavra à Renata.", 10, end=12),
            turn(2, "s2", "Obrigada. Era isso.", 13, end=20),
            turn(3, "s1", "Com a palavra, a Renata Rote Ruiz.", 22, end=24),
            turn(4, "s3", "Sou eu agora.", 25),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(result["suggestions"], {})
        self.assertEqual(result["conflicts"][0]["type"], "nome")


def greeting_case(call, reply, *, gap=3, middle=()):
    """s1 ends with call; optional turns in the middle; s2 replies gap seconds later."""
    turns = [turn(1, "s1", call, 10, end=20), *middle]
    turns.append(turn(9, "s2", reply, 20 + gap, end=40 + gap))
    return turns


PODCAST = [
    turn(1, "speaker_001", "na América Latina, Daniel Furlan, fazendo shows no BSB Punk Fest, dia 21.", 105, end=113),
    turn(2, "speaker_001", "o nosso merchandising. Agora sim, eu vou finalmente dar o meu Boa Tarde, Professor Serginho da Pereira Nunes, para mais", 121, end=131),
    turn(3, "speaker_001", "um incrível programa.", 131, end=132),
    turn(4, None, "Serginho da Pereira Nunes Professor", 133, state="unassigned", uncertain=True, end=135),
    turn(5, "speaker_002", "Boa Tarde, craque Daniel, Boa Tarde, amigo de casa, e eu vou responder a sua pergunta, sobre seleção brasileira.", 135, end=142),
]


class GreetingExchangeTest(unittest.TestCase):
    def test_podcast_exchange_across_an_unattributed_turn(self):
        result = speaker_suggestions(PODCAST)
        self.assertEqual(only(result, "speaker_002"),
                         [("Serginho da Pereira Nunes", None, "cumprimento", "media")])
        self.assertEqual(only(result, "speaker_001"), [("Daniel", None, "cumprimento", "media")])
        self.assertIn("Boa Tarde, Professor Serginho da Pereira Nunes",
                      result["suggestions"]["speaker_002"][0]["quote"])
        self.assertIn("Boa Tarde, craque Daniel", result["suggestions"]["speaker_001"][0]["quote"])
        self.assertEqual(result["conflicts"], [])

    def test_english_exchange(self):
        result = speaker_suggestions(greeting_case("Okay, we are recording now. Hi John.", "Hello Mary, thanks for having me."))
        self.assertEqual(only(result, "s2"), [("John", None, "cumprimento", "media")])
        self.assertEqual(only(result, "s1"), [("Mary", None, "cumprimento", "media")])

    def test_greeting_without_a_crossed_reply_names_nobody(self):
        for call, reply in (
            ("Boa tarde, Renata.", "Obrigada pelo convite, vamos começar."),
            ("Boa tarde, Renata.", "Boa tarde a todos, obrigada pelo convite."),
            ("Boa tarde, Renata.", "Boa tarde, amigo de casa, obrigada pelo convite."),
            ("Vamos começar o programa.", "Boa tarde, Daniel, obrigada pelo convite."),
        ):
            with self.subTest(call=call, reply=reply):
                self.assertEqual(speaker_suggestions(greeting_case(call, reply))["suggestions"], {})

    def test_reliable_third_speaker_in_the_middle_cancels(self):
        middle = [turn(5, "s3", "Só um aviso rápido antes.", 21, end=22)]
        turns = greeting_case("Boa tarde, Renata.", "Boa tarde, Daniel.", middle=middle)
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_reply_too_late(self):
        turns = greeting_case("Boa tarde, Renata.", "Boa tarde, Daniel.", gap=60)
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_greeting_in_the_middle_of_the_speech_names_nobody(self):
        turns = greeting_case("Boa tarde, Renata. " + LONG, "Boa tarde, Daniel.")
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_reply_greeting_late_in_the_speech_names_nobody(self):
        turns = greeting_case("Boa tarde, Renata.", LONG + " Boa tarde, Daniel.")
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_name_outside_a_greeting_is_no_cue(self):
        call = "na América Latina, Daniel Furlan, fazendo shows no BSB Punk Fest."
        turns = greeting_case(call, "Boa tarde, Sérgio, tudo bem?")
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_same_name_both_ways_names_nobody(self):
        turns = greeting_case("Bom dia, Renata.", "Bom dia, Renata Souza.")
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_two_people_in_the_reply_name_nobody(self):
        turns = greeting_case("Boa tarde, Renata.", "Boa tarde, Daniel, boa tarde, Pedro.")
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_other_cue_with_a_different_name_wins_with_a_conflict(self):
        turns = greeting_case("Boa tarde, Renata.", "Boa tarde, Daniel. Eu sou o Pedro, e hoje falo de futebol.")
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Pedro", None, "autoapresentacao", "alta")])
        self.assertEqual(only(result, "s1"), [("Daniel", None, "cumprimento", "media")])
        self.assertEqual(result["conflicts"], [{"type": "cumprimento", "value": "Pedro / Renata", "speakers": ["s2"]}])

    def test_other_cue_with_the_same_name_keeps_its_confidence(self):
        turns = greeting_case("Boa tarde, Renata.", "Boa tarde, Daniel. Meu nome é Renata Souza, sou relatora.")
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Renata Souza", "Relatora", "autoapresentacao", "alta")])
        self.assertEqual(result["conflicts"], [])


class QuoteTimeTest(unittest.TestCase):
    def test_time_is_the_turn_where_the_quote_starts(self):
        turns = [
            turn(1, "s1", "Bom dia a todos, vamos começar a reunião de hoje com a pauta de sempre.", 10, end=20),
            turn(2, "s1", LONG, 20, end=60),
            turn(3, "s1", "Passo a palavra à Renata.", 61, end=63),
            turn(4, "s2", "Obrigada.", 64),
        ]
        (item,) = speaker_suggestions(turns)["suggestions"]["s2"]
        self.assertEqual(item["kind"], "passagem")
        self.assertIn("Passo a palavra à Renata.", item["quote"])
        self.assertFalse(item["quote"].startswith("Bom dia"))
        self.assertEqual(item["start_seconds"], 20)

    def test_introduction_late_in_a_block_gets_its_own_time(self):
        turns = [
            turn(1, "s1", LONG, 10, end=50),
            turn(2, "s1", LONG, 50, end=90),
            turn(3, "s1", "E para terminar: meu nome é Renata.", 90, end=93),
        ]
        (item,) = speaker_suggestions(turns)["suggestions"]["s1"]
        self.assertEqual(item["name"], "Renata")
        self.assertEqual(item["start_seconds"], 50)


def roll(call, reply, *, gap=2, start=10):
    return [turn(1, "s1", call, start, end=start + 4), turn(2, "s2", reply, start + 4 + gap, end=start + 6 + gap)]


class RollCallTest(unittest.TestCase):
    def test_single_roll_call_is_medium(self):
        for call, reply, name in (
            ("Vamos à chamada. Renata Souza?", "Presente.", "Renata Souza"),
            ("Vamos à chamada. Dra. Silvia?", "Aqui, presidente.", "Silvia"),
            ("Ana. Pedro Lima?", "Sim, presente.", "Pedro Lima"),
            ("Let's take the roll. Mary?", "Here.", "Mary"),
            ("John Smith?", "Yes, here.", "John Smith"),
        ):
            with self.subTest(call=call):
                self.assertEqual(only(speaker_suggestions(roll(call, reply)), "s2"),
                                 [(name, None, "chamada", "media")])

    def test_three_roll_calls_are_high(self):
        turns = [
            *roll("Chamada. Renata?", "Presente.", start=10),
            turn(3, "s1", "Paulo?", 20, end=21), turn(4, "s3", "Aqui.", 22, end=23),
            turn(5, "s1", "Silvia?", 24, end=25), turn(6, "s4", "Estou aqui.", 26, end=27),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Renata", None, "chamada", "alta")])
        self.assertEqual(only(result, "s3"), [("Paulo", None, "chamada", "alta")])
        self.assertEqual(only(result, "s4"), [("Silvia", None, "chamada", "alta")])

    def test_not_a_roll_call(self):
        for call, reply, gap in (
            ("Renata?", "Presente.", 15),                           # too late
            ("Renata?", "Presente, e quero falar da pauta.", 2),    # more than presence
            ("Renata?", "Eu acho que sim, vamos ver.", 2),           # not presence
            ("Renata, você me ouve?", "Presente.", 2),               # not a bare name
            ("Quem vai começar, Renata ou Paulo?", "Aqui.", 2),      # not a bare name
            ("Presidente?", "Presente.", 2),                         # a title
            ("vamos lá, renata?", "presente.", 2),                   # no capital
        ):
            with self.subTest(call=call, reply=reply):
                self.assertEqual(speaker_suggestions(roll(call, reply, gap=gap))["suggestions"], {})

    def test_roll_call_with_a_third_speaker_in_between_names_nobody(self):
        turns = [
            turn(1, "s1", "Renata?", 10, end=11),
            turn(2, "s3", "Pela ordem.", 11, end=12),
            turn(3, "s2", "Presente.", 13, end=14),
        ]
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [])


class InformalHandoverTest(unittest.TestCase):
    def test_informal_calls(self):
        cases = {
            "Bom, chegou a hora. Fala, Daniel.": "Daniel",
            "Ok, entendi o ponto. Pode falar, Ana.": "Ana",
            "Diga, Pedro.": "Pedro",
            "Já falei demais. Sua vez, Marcos.": "Marcos",
            "Vai lá, Júlia!": "Júlia",
            "Tem a palavra o Deputado Carlos Souza.": "Carlos Souza",
            "Tem a palavra a Renata.": "Renata",
            "Deputado Carlos Souza, V.Exa. tem a palavra.": "Carlos Souza",
            "Deputada Ana Lima, Vossa Excelência tem a palavra.": "Ana Lima",
        }
        for call, name in cases.items():
            with self.subTest(call=call):
                self.assertEqual(only(speaker_suggestions(handover_case(call)), "s2"),
                                 [(name, None, "passagem", "media")])

    def test_informal_call_and_thanks_agree(self):
        turns = handover_case("Fala, Daniel.", thanks="Obrigado, Daniel. Seguimos.")
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [("Daniel", None, "passagem", "alta")])

    def test_not_an_informal_call(self):
        for call in (
            "V.Exa. tem a palavra.",                                  # no name
            "O senhor está com a palavra.",                           # no name
            "Ele fala, Daniel, que o prazo é curto.",                 # "fala" is not at a sentence start
            "Fala, Daniel. " + LONG,                                 # in the middle of the speech
            "Fala, pessoal.",                                         # a group
        ):
            with self.subTest(call=call):
                self.assertEqual(speaker_suggestions(handover_case(call))["suggestions"], {})
        self.assertEqual(speaker_suggestions(handover_case("Fala, Daniel.", gap=40))["suggestions"], {})


class NicknameTest(unittest.TestCase):
    def test_nicknames(self):
        for text, name in (
            ("Meu nome é complicado, pode me chamar de Zé.", "Zé"),
            ("Aqui na fábrica eu sou conhecido como Tião Carreiro.", "Tião Carreiro"),
            ("Todo mundo me chama, quer dizer, me chamam de Lu.", "Lu"),
            ("Podem me chamar de Dona Maria.", "Maria"),
        ):
            with self.subTest(text=text):
                self.assertEqual(only(speaker_suggestions([turn(1, "s1", text, 1)]), "s1"),
                                 [(name, None, "autoapresentacao", "alta")])

    def test_not_nicknames(self):
        for text in (
            "Pode me chamar de chato, mas eu discordo.",
            "Pode me chamar de Chato, mas eu discordo.",
            "Pode me chamar de você mesmo.",
            "Me chamam de Senhor aqui.",
        ):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 1)])["suggestions"], {})

    def test_role_is_not_a_name(self):
        result = speaker_suggestions([turn(1, "s1", "Eu sou o Presidente atualmente desta comissão.", 1)])
        self.assertEqual(only(result, "s1"), [(None, "Presidente", "autoapresentacao", "alta")])


class EnglishCuesTest(unittest.TestCase):
    def test_english_thanks(self):
        for thanks, name in (
            ("Thanks, Laura. Let's move on.", "Laura"),
            ("Thank you, David. That was clear.", "David"),
            ("Thanks so much, Mary Jones, for the update.", "Mary Jones"),
            ("Great, thank you very much, Andrew.", "Andrew"),
            ("Thank you, Dr. Smith.", "Smith"),
        ):
            with self.subTest(thanks=thanks):
                turns = [turn(1, "s2", "That's all from me.", 10, end=20), turn(2, "s1", thanks, 22)]
                self.assertEqual(only(speaker_suggestions(turns), "s2"),
                                 [(name, None, "agradecimento", "media")])

    def test_english_thanks_that_name_nobody(self):
        for thanks in ("Thank you, everyone.", "Thanks, guys.", "Thank you, Mr. Chairman.", "Thank you, sir.",
                       "So we agreed on that, thanks, Laura."):
            with self.subTest(thanks=thanks):
                turns = [turn(1, "s2", "That's all from me.", 10, end=20), turn(2, "s1", thanks, 22)]
                self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_english_invites(self):
        cases = {
            "That covers the budget. Let's hear from Laura.": "Laura",
            "Next up is David Brown.": "David Brown",
            "I'll hand over to Mary.": "Mary",
            "I'll hand it over to Andrew now.": "Andrew",
            "Laura, would you like to start?": "Laura",
            "So, David, do you want to go first?": "David",
        }
        for call, name in cases.items():
            with self.subTest(call=call):
                self.assertEqual(only(speaker_suggestions(handover_case(call)), "s2"),
                                 [(name, None, "passagem", "media")])

    def test_english_invite_with_thanks_is_high(self):
        turns = handover_case("Let's hear from Laura.", thanks="Thank you, Laura. Next item.")
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [("Laura", None, "passagem", "alta")])

    def test_english_invites_that_name_nobody(self):
        for call in (
            "Let's hear from Laura. " + LONG,          # middle of the speech
            "Let's hear from everyone.",
            "Would you like to start?",
            "Next up is the budget.",
        ):
            with self.subTest(call=call):
                self.assertEqual(speaker_suggestions(handover_case(call))["suggestions"], {})
        self.assertEqual(speaker_suggestions(handover_case("Let's hear from Laura.", gap=45))["suggestions"], {})


class CallIdentificationTest(unittest.TestCase):
    def test_identification_at_the_start(self):
        for text, name in (
            ("Alô, aqui é a Renata, da Voz das Mulheres. Vocês me ouvem?", "Renata"),
            ("Boa tarde, aqui é o Dr. Paulo Souza, do sindicato.", "Paulo Souza"),
            ("Quem fala é o Pedro. Estou no carro.", "Pedro"),
            ("Oi, aqui quem fala é Ana Lima, tudo bem?", "Ana Lima"),
            ("Renata falando, pode seguir.", "Renata"),
            ("Laura here. Sorry I'm late.", "Laura"),
            ("Hi, it's Mary from finance.", "Mary"),
        ):
            with self.subTest(text=text):
                turns = [turn(1, "s9", "Vamos começar.", 0), turn(2, "s1", text, 5)]
                self.assertEqual(only(speaker_suggestions(turns), "s1"),
                                 [(name, None, "identificacao", "media")])

    def test_lowercase_transcript(self):
        filler = turn(2, "s2", "ok then we can move on to the next point of the agenda and talk about the budget for the project", 10)
        turns = [turn(1, "s1", "oi quem fala é renata", 1), filler]
        self.assertEqual(only(speaker_suggestions(turns), "s1"), [("Renata", None, "identificacao", "media")])

    def test_not_an_identification(self):
        for text in (
            "This is Crown, the one we're wearing.",                      # "this is X" alone
            "Aqui é o lugar onde a gente testa as peças.",                # a place
            "Vamos lá. Depois de muito tempo, aqui é a Renata, da Voz das Mulheres, que vai falar com vocês sobre a pauta de hoje.",  # not at the start
            "Zoom here. Teams falando.",                                  # products
            "Same here, I agree.",                                        # not a name
            "Everyone here?",
            "Aqui é a Renata que manda nos relatórios.",                  # no "falando" or "da/do"
            "It's Monday from now on.",                                   # a day
        ):
            with self.subTest(text=text):
                turns = [turn(1, "s9", "Vamos começar.", 0), turn(2, "s1", text, 5)]
                self.assertNotIn("s1", speaker_suggestions(turns)["suggestions"])


class FarewellExchangeTest(unittest.TestCase):
    def test_crossed_farewells(self):
        for call, reply, x, y in (
            ("Era isso por hoje. Tchau, Daniel.", "Valeu, Ana, até a próxima.", "Daniel", "Ana"),
            ("Obrigado e até logo, Professor Sérgio.", "Um abraço, Daniel.", "Sérgio", "Daniel"),
            ("That's all. Bye, John.", "See you, Mary.", "John", "Mary"),
            ("Take care, Laura.", "Cheers, Andrew!", "Laura", "Andrew"),
        ):
            with self.subTest(call=call):
                result = speaker_suggestions(greeting_case(call, reply))
                self.assertEqual(only(result, "s2"), [(x, None, "despedida", "media")])
                self.assertEqual(only(result, "s1"), [(y, None, "despedida", "media")])

    def test_farewell_without_a_crossed_reply_names_nobody(self):
        for call, reply in (
            ("Tchau, Daniel.", "Tchau a todos."),
            ("Tchau, Daniel.", "Obrigado pela conversa."),
            ("Até mais, pessoal.", "Tchau, Ana."),
            ("Tchau, Daniel.", "Tchau, Daniel."),
            ("Tchau, Daniel. " + LONG, "Tchau, Ana."),
            ("Tchau, Daniel.", "Tchau, Ana, tchau, Pedro."),
        ):
            with self.subTest(call=call, reply=reply):
                self.assertEqual(speaker_suggestions(greeting_case(call, reply))["suggestions"], {})
        self.assertEqual(speaker_suggestions(greeting_case("Tchau, Daniel.", "Tchau, Ana.", gap=45))["suggestions"], {})

    def test_greeting_and_farewell_agree(self):
        turns = [
            turn(1, "s1", "Boa tarde, Daniel.", 10, end=12),
            turn(2, "s2", "Boa tarde, Ana. Hoje vamos falar de futebol e de muita coisa.", 13, end=60),
            turn(3, "s1", "Foi ótimo. Tchau, Daniel.", 61, end=63),
            turn(4, "s2", "Tchau, Ana.", 64, end=65),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Daniel", None, "cumprimento", "media")])
        self.assertEqual(only(result, "s1"), [("Ana", None, "cumprimento", "media")])
        self.assertEqual(result["conflicts"], [])


class ThirdPersonReferenceTest(unittest.TestCase):
    def test_reference_removes_the_name_from_this_speaker(self):
        for reference in (
            "Como a Renata disse, o prazo é curto.",
            "Concordo com o Dr. Paulo Souza.",
            "Concordo plenamente com a Renata.",
            "O que a Renata falou é importante.",
            "Volto à fala da Renata.",
            "As Renata said, the deadline is short.",
            "I agree with Renata.",
            "That is not what Renata said.",
            "Building on Renata's point, we need more time.",
        ):
            with self.subTest(reference=reference):
                name = "Paulo Souza" if "Paulo" in reference else "Renata"
                turns = [
                    turn(1, "s1", f"Passo a palavra à {name}.", 10, end=12),
                    turn(2, "s2", "Obrigada. " + reference, 13, end=30),
                ]
                result = speaker_suggestions(turns)
                self.assertEqual(result["suggestions"], {})
                (conflict,) = result["conflicts"]
                self.assertEqual(conflict["type"], "referencia")
                self.assertEqual(conflict["speakers"], ["s2"])
                self.assertIn(name.split()[0], conflict["quote"])

    def test_reference_never_creates_a_suggestion(self):
        turns = [turn(1, "s1", "Como a Renata disse, concordo com o Paulo.", 1)]
        result = speaker_suggestions(turns)
        self.assertEqual(result, {"suggestions": {}, "conflicts": []})

    def test_reference_to_someone_else_keeps_the_suggestion(self):
        turns = [
            turn(1, "s1", "Passo a palavra à Renata.", 10, end=12),
            turn(2, "s2", "Obrigada. Como o Paulo disse, o prazo é curto.", 13, end=30),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Renata", None, "passagem", "media")])
        self.assertEqual(result["conflicts"], [])

    def test_reference_by_another_speaker_does_not_count(self):
        turns = [
            turn(1, "s1", "Como a Renata disse antes. Passo a palavra à Renata.", 10, end=12),
            turn(2, "s2", "Obrigada.", 13, end=30),
        ]
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [("Renata", None, "passagem", "media")])


def zh_only(text, speaker="s1"):
    return only(speaker_suggestions([turn(1, speaker, text, 1)]), speaker)


class ChineseNameCutTest(unittest.TestCase):
    def test_self_introductions(self):
        for text, name in (
            ("大家好，我是王磊。今天我们讨论预算。", "王磊"),
            ("我叫李娜，负责这个项目。", "李娜"),
            ("本人张伟，来自技术部。", "张伟"),
            ("我是欧阳娜娜。", "欧阳娜娜"),
            ("我是陈明的，嗯，不对。", "陈明"),          # name followed by 的
            ("大家好我是王老师", "王老师"),
            ("我是小王，刚来的。", "小王"),
            ("我是李总。", "李总"),
            ("我叫David，来自上海。", "David"),            # Chinese and English
            ("大家好，我是劉德華。", "劉德華"),
        ):
            with self.subTest(text=text):
                self.assertEqual(zh_only(text), [(name, None, "autoapresentacao", "alta")])

    def test_false_starts_and_non_names(self):
        for text in (
            "我是说这个方案还不行。",
            "我是觉得预算太高了。",
            "我是不是应该先发言？",
            "我是在想这个问题。",
            "我是想问一下进度。",
            "我是这样理解的。",
            "我是一个比较直接的人。",
            "我是从北京过来的。",
            "我是因为下雨迟到了。",
            "我是家电这块的。",
            "我是否把这个机器进行调整。",
            "我是超市我负责进货。",
            "我叫你来是有事。",
            "谢谢老师。",
            "我是王，嗯，王什么来着我是说。",
        ):
            with self.subTest(text=text):
                self.assertEqual(zh_only(text), [])

    def test_only_mostly_chinese_blocks(self):
        # A Chinese word inside an English sentence does not trigger the rules.
        text = "I think the slide that says 我是王磊 is wrong, we should change the template and the colours."
        self.assertEqual(zh_only(text), [])


class ChineseCuesTest(unittest.TestCase):
    def test_surname_only(self):
        for text, name in (("免贵姓王。", "王"), ("我姓欧阳，欧阳修的欧阳。", "欧阳"), ("我姓李，叫李娜。", "李")):
            with self.subTest(text=text):
                result = speaker_suggestions([turn(1, "s1", text, 1)])
                (item, *rest) = result["suggestions"]["s1"]
                if text.startswith("我姓李"):
                    # 叫李娜 is not 我叫: only the surname.
                    self.assertEqual(only(result, "s1"), [(name, None, "autoapresentacao", "media")])
                self.assertEqual((item["name"], item["confidence"]), (name, "media"))
                self.assertTrue(item["surname_only"])

    def test_roles(self):
        for text, role in (
            ("我是项目经理，今天主持会议。", "Gerente de projeto"),
            ("我是这次的产品经理。", "Gerente de produto"),
            ("我是设计师。", "Designer"),
            ("我是工业设计师。", "Designer industrial"),
            ("我主要负责市场这块。", "Marketing"),
            ("我负责营销的。", "Marketing"),
            ("我是主持人。", "Moderador(a)"),
            ("我是秘书。", "Secretário(a)"),
        ):
            with self.subTest(text=text):
                self.assertEqual(zh_only(text), [(None, role, "autoapresentacao", "alta")])

    def test_roles_that_name_nothing(self):
        for text in ("市场部的人说预算太高。", "我们需要一个设计师。", "主持人刚才说了什么？"):
            with self.subTest(text=text):
                self.assertEqual(zh_only(text), [])

    def test_call_identification(self):
        for text, name in (("喂，我是王磊，听得到吗？", "王磊"), ("我是市场部的李娜，打扰一下。", "李娜")):
            with self.subTest(text=text):
                self.assertEqual(zh_only(text), [(name, None, "identificacao", "media")])

    def test_handovers(self):
        for call, name in (
            ("预算就讲到这里。下面有请王总。", "王总"),
            ("有请李娜。", "李娜"),
            ("好，请张伟发言。", "张伟"),
            ("请王老师来讲一下。", "王老师"),
            ("小王，你来说一下。", "小王"),
            ("该你了，陈明。", "陈明"),
        ):
            with self.subTest(call=call):
                self.assertEqual(only(speaker_suggestions(handover_case(call, "好的。我先说进度。")), "s2"),
                                 [(name, None, "passagem", "media")])

    def test_handovers_that_name_nobody(self):
        long_tail = "下面有请王总。" + "我们还要讨论很多别的事情，比如预算、进度、人员安排、场地、宣传、设备采购和后续的维护计划，这些都要一项一项过。"
        for call in (
            "请大家发言。",
            "请你来讲一下。",
            "王总说过这个问题。",
            long_tail,
        ):
            with self.subTest(call=call):
                self.assertEqual(speaker_suggestions(handover_case(call, "好的。"))["suggestions"], {})
        self.assertEqual(speaker_suggestions(handover_case("有请李娜。", "好的。", gap=45))["suggestions"], {})

    def test_thanks(self):
        for thanks, name in (("谢谢王总的分享。我们继续。", "王总"), ("好的，感谢李娜。", "李娜"), ("谢谢小王。", "小王")):
            with self.subTest(thanks=thanks):
                turns = [turn(1, "s2", "我就说到这里。", 10, end=20), turn(2, "s1", thanks, 22)]
                self.assertEqual(only(speaker_suggestions(turns), "s2"), [(name, None, "agradecimento", "media")])

    def test_thanks_that_name_nobody(self):
        for thanks in ("谢谢大家。", "谢谢你们了。", "感谢老师们的辛苦付出。", "非常感谢。"):
            with self.subTest(thanks=thanks):
                turns = [turn(1, "s2", "我就说到这里。", 10, end=20), turn(2, "s1", thanks, 22)]
                self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_handover_and_thanks_agree(self):
        turns = handover_case("下面有请王总。", "好的。我说一下进度。", thanks="谢谢王总的分享。")
        self.assertEqual(only(speaker_suggestions(turns), "s2"), [("王总", None, "passagem", "alta")])

    def test_reference_blocks_the_name(self):
        for reference in ("刚才王总说预算不够。", "我同意王总的观点。", "正如王总所说，时间很紧。"):
            with self.subTest(reference=reference):
                turns = handover_case("下面有请王总。", "好的。" + reference)
                result = speaker_suggestions(turns)
                self.assertEqual(result["suggestions"], {})
                self.assertEqual(result["conflicts"][0]["type"], "referencia")
                self.assertEqual(result["conflicts"][0]["value"], "王总")

    def test_reference_never_creates(self):
        self.assertEqual(speaker_suggestions([turn(1, "s1", "刚才王总说预算不够。", 1)]),
                         {"suggestions": {}, "conflicts": []})


def ask(call, reply, *, start, asker="s1", answerer="s2", gap=2):
    return [turn(start, asker, call, start, end=start + 3), turn(start + 1, answerer, reply, start + 3 + gap, end=start + 8 + gap)]


class VocativeQuestionTest(unittest.TestCase):
    def test_one_question_names_nobody(self):
        turns = ask("Renata, você concorda com o prazo?", "Sim, concordo.", start=10)
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_two_questions_to_the_same_person_are_low(self):
        for first, second in (
            ("Renata, você concorda com o prazo?", "E o orçamento, Renata?"),
            ("Laura, do you agree?", "And the budget, Laura?"),
        ):
            with self.subTest(first=first):
                turns = ask(first, "Sim, concordo. Acho que dá.", start=10) + ask(second, "Well, I think it works.", start=40)
                self.assertEqual(only(speaker_suggestions(turns), "s2"),
                                 [(first.split(",")[0], None, "pergunta", "baixa")])

    def test_question_confirms_another_cue(self):
        turns = [
            turn(1, "s2", "Era isso que eu tinha.", 1, end=5),
            turn(2, "s1", "Obrigado, Renata. Agora outra coisa. Renata, você pode mandar o relatório?", 6, end=10),
            turn(3, "s2", "Sim, mando hoje.", 11, end=13),
        ]
        result = speaker_suggestions(turns)
        self.assertEqual(only(result, "s2"), [("Renata", None, "agradecimento", "alta")])
        self.assertIn("Renata, você pode mandar", result["suggestions"]["s2"][0]["question_quote"])

    def test_questions_that_name_nobody(self):
        for call, reply, gap in (
            ("Renata e Paulo, vocês concordam?", "Sim.", 2),          # two people
            ("Laura and David, do you agree?", "Yes.", 2),            # two people
            ("Renata, você concorda?", "Sim.", 15),                    # too late
            ("Renata, você concorda?", "Eu queria falar de outra coisa.", 2),  # no answer word
            ("Como disse a Renata, o prazo é curto.", "Sim.", 2),     # not a question
            ("Renata disse isso ontem?", "Não.", 2),                   # no vocative comma
            ("Presidente, posso falar?", "Sim.", 2),                   # a title
        ):
            with self.subTest(call=call):
                turns = ask(call, reply, start=10, gap=gap) + ask(call, reply, start=40, gap=gap)
                self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_questions_to_two_different_names_name_nobody(self):
        turns = ask("Renata, você concorda?", "Sim.", start=10) + ask("Paulo, e você?", "Sim.", start=40)
        turns += ask("Renata, e agora?", "Sim.", start=70) + ask("Paulo, e agora?", "Não.", start=100)
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})


def talk(before, opening, *, gap=2, answers=True):
    """s1 speaks, s2 opens with the text, s1 (or s3) speaks next."""
    turns = [
        turn(1, "s1", before, 0, end=5),
        turn(2, "s2", opening, 5 + gap, end=15 + gap),
        turn(3, "s1" if answers else "s3", "Sim, já aparece no sistema.", 16 + gap, end=20 + gap),
    ]
    return turns


class AddressedQuestionTest(unittest.TestCase):
    OFFER = "Esse é o relatório final. Vocês têm alguma dúvida?"
    PLAIN = "Esse é o relatório final com os números das filiais."

    def test_address_in_an_unpunctuated_transcript(self):
        first = with_words(
            turn(2, "s3", "Marta uma dúvida sobre o relatório de março ele já traz os números de cada filial e também o", 41.2, end=49.5),
            edges=(0, 1, 7),
        )
        turns = [
            with_words(turn(1, "s1", "alguém ficou com alguma dúvida até aqui pessoal", 35.1, end=39.9), edges=(0,)),
            first,
            turn(3, "s3", "total da região norte", 49.5, end=51),
            turn(4, None, "os números do mês passado passado", 51, state="overlap_or_transition", uncertain=True, end=53.6),
            turn(5, "s1", "traz sim vou abrir a segunda página agora", 53.8, end=57.4),
        ]
        once = speaker_suggestions(turns)
        self.assertEqual(only(once, "s1"), [("Marta", None, "duvida", "media")])
        self.assertTrue(once["suggestions"]["s1"][0]["quote"].startswith("Marta uma dúvida"))
        turns += [
            turn(6, "s3", "mais uma pergunta Marta o gráfico final inclui janeiro", 70, end=74),
            turn(7, "s1", "inclui janeiro e fevereiro dos dois anos", 75, end=80),
        ]
        twice = speaker_suggestions(turns)
        self.assertEqual(only(twice, "s1"), [("Marta", None, "duvida", "alta")])
        self.assertEqual(list(twice["suggestions"]), ["s1"])

    def test_forms_that_name_the_previous_speaker(self):
        for opening, name in (
            ("Marta, só uma dúvida: ele inclui março?", "Marta"),
            ("Marta uma dúvida o total inclui março", "Marta"),
            ("Boa tarde, Marta, tenho uma pergunta.", "Marta"),
            ("Dra. Daniele, só uma pergunta: a senhora vai?", "Daniele"),
            ("Tenho uma dúvida, Claude. Isso vale hoje?", "Claude"),
            ("Só mais uma pergunta, Marta, e o gráfico?", "Marta"),
            ("mais uma pergunta Marta o gráfico final", "Marta"),
            ("Marta, posso perguntar uma coisa?", "Marta"),
            ("Marta, deixa eu te perguntar uma coisa.", "Marta"),
            ("Laura, quick question about the budget.", "Laura"),
            ("One more question, Laura. Who pays?", "Laura"),
            ("I have a question for Laura about the budget.", "Laura"),
        ):
            with self.subTest(opening=opening):
                result = speaker_suggestions(talk(self.PLAIN, opening))
                self.assertEqual(only(result, "s1"), [(name, None, "duvida", "media")])
                self.assertNotIn("s2", result["suggestions"])

    def test_name_alone_needs_a_question_before_and_a_known_name(self):
        elsewhere = [turn(9, "s2", "Depois eu falo com a Marta sobre isso.", 90)]
        opening = "Marta, o total inclui março."
        self.assertEqual(
            only(speaker_suggestions(talk(self.OFFER, opening) + elsewhere), "s1"),
            [("Marta", None, "duvida", "media")],
        )
        self.assertEqual(speaker_suggestions(talk(self.OFFER, opening))["suggestions"], {})
        self.assertEqual(speaker_suggestions(talk(self.PLAIN, opening) + elsewhere)["suggestions"], {})

    def test_a_capital_after_a_common_question_is_no_address(self):
        elsewhere = [turn(9, "s2", "The price in Euros is fine.", 90)]
        turns = talk("And how much is that?", "Euros, yep.") + elsewhere
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})
        titled = talk("Está dando certo o plano?", "Deputado Ricardo, tem tudo para dar certo.")
        self.assertEqual(only(speaker_suggestions(titled), "s1"), [("Ricardo", None, "duvida", "media")])

    def test_openings_that_are_no_names(self):
        for opening in (
            "Exatamente, o total inclui março.",
            "Emitimos, mesmo depois da suspensão.",
            "Exatamente, uma dúvida comum.",
            "Tenho uma dúvida sobre o relatório.",
            "Tenho só uma dúvida.",
            "Há uma pergunta que eu faço.",
            "Ah, só uma pergunta.",
            "Presidente, uma dúvida.",
            "Deputada, só uma pergunta.",
            "Uma dúvida, Presidente.",
            "Uma dúvida Quando sai o relatório?",
            "Uma pergunta Marta fez ontem.",
            "Interesting question.",
            "That's a question.",
            "It's just a question of whether we can.",
        ):
            for before in (self.OFFER, self.PLAIN):
                with self.subTest(opening=opening, before=before):
                    self.assertEqual(speaker_suggestions(talk(before, opening))["suggestions"], {})

    def test_who_was_addressed_must_be_clear(self):
        opening = "Marta, só uma dúvida sobre o relatório."
        self.assertEqual(speaker_suggestions(talk(self.OFFER, opening, gap=16))["suggestions"], {})
        # The same speaker goes on.
        same = [turn(1, "s1", self.PLAIN, 0, end=5), turn(2, "s1", opening, 7, end=12)]
        self.assertEqual(speaker_suggestions(same)["suggestions"], {})
        # An unreliable turn of a third speaker in between.
        third = talk(self.OFFER, opening, gap=5)
        third.insert(1, turn(8, "s3", "eu acho que", 6, uncertain=True, end=7))
        self.assertEqual(speaker_suggestions(third)["suggestions"], {})
        # A reliable third speaker in between is the previous speaker.
        third[1] = turn(8, "s3", "Eu acho que está tudo certo por aqui.", 6, end=8)
        self.assertNotIn("s1", speaker_suggestions(third)["suggestions"])
        # "question for X" may be for anyone unless the previous speaker answers.
        asked = talk(self.PLAIN, "I have a question for Laura.", answers=False)
        self.assertEqual(speaker_suggestions(asked)["suggestions"], {})

    def test_uncertain_turn_mostly_of_the_previous_speaker(self):
        opening = with_words(turn(2, "s2", "Marta, só uma dúvida sobre o total de março", 7, end=12), overlap=(7, 8))
        turns = [turn(1, "s1", self.OFFER, 0, end=5), opening]
        self.assertEqual(only(speaker_suggestions(turns), "s1"), [("Marta", None, "duvida", "media")])
        for word in opening["words"][:6]:
            word["speaker_id"] = "s1"
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def test_other_cues_win(self):
        opening = "Marta, só uma dúvida sobre o relatório."
        own = speaker_suggestions(talk("Eu me chamo Renata. " + self.OFFER, opening))
        self.assertEqual([s["name"] for s in own["suggestions"]["s1"]], ["Renata"])
        other = talk(self.OFFER, opening) + [turn(4, "s4", "Eu me chamo Marta.", 60)]
        result = speaker_suggestions(other)
        self.assertNotIn("s1", result["suggestions"])
        self.assertEqual([s["name"] for s in result["suggestions"]["s4"]], ["Marta"])


class GenderTest(unittest.TestCase):
    FEMININE = "Muito obrigada. Eu estou cansada, mas fiquei preocupada com isso. Eu mesma vi."
    MASCULINE = "Muito obrigado. Eu estou cansado, mas fiquei preocupado com isso. Eu mesmo vi."

    def handover(self, call, reply):
        return [turn(1, "s1", call, 10, end=12), turn(2, "s2", reply, 13, end=30)]

    def test_matching_gender_keeps_the_suggestion(self):
        result = speaker_suggestions(self.handover("Passo a palavra à Dra. Renata.", self.FEMININE))
        (item,) = result["suggestions"]["s2"]
        self.assertEqual((item["name"], item["confidence"]), ("Renata", "media"))
        self.assertNotIn("gender_mismatch", item)

    def test_mismatch_lowers_but_keeps_the_suggestion(self):
        for call, reply in (
            ("Passo a palavra à Dra. Renata.", self.MASCULINE),
            ("Passo a palavra ao Sr. Antônio.", self.FEMININE),
            ("Com a palavra, o senhor Gustavo.", self.FEMININE),
        ):
            with self.subTest(call=call):
                (item,) = speaker_suggestions(self.handover(call, reply))["suggestions"]["s2"]
                self.assertEqual(item["confidence"], "media")
                self.assertTrue(item["gender_mismatch"])

    def test_high_confidence_drops_to_medium(self):
        turns = self.handover("Passo a palavra à Renata.", self.MASCULINE)
        turns.append(turn(3, "s1", "Muito obrigado, Renata.", 31))
        (item,) = speaker_suggestions(turns)["suggestions"]["s2"]
        self.assertEqual((item["kind"], item["confidence"], item["gender_mismatch"]), ("passagem", "media", True))

    def test_gender_is_not_known_without_enough_forms(self):
        for reply in (
            "Muito obrigado. Estou cansado.",                       # only 2 forms
            "Obrigado. Estou cansada. Fiquei preocupada. Eu mesma.",  # forms disagree
            "Thank you, I am tired.",                                 # not Portuguese
        ):
            with self.subTest(reply=reply):
                (item,) = speaker_suggestions(self.handover("Passo a palavra à Dra. Renata.", reply))["suggestions"]["s2"]
                self.assertNotIn("gender_mismatch", item)

    def test_name_alone_says_nothing_about_gender(self):
        # No article or title before the name: the name is never used to guess.
        (item,) = speaker_suggestions(self.handover("Renata, a palavra é sua.", self.MASCULINE))["suggestions"]["s2"]
        self.assertNotIn("gender_mismatch", item)

    def test_preposition_a_after_palavra_is_not_an_article(self):
        (item,) = speaker_suggestions(self.handover("Concedo a palavra a Antônio.", self.MASCULINE))["suggestions"]["s2"]
        self.assertNotIn("gender_mismatch", item)

    def test_gender_never_creates_a_suggestion(self):
        self.assertEqual(speaker_suggestions([turn(1, "s1", self.FEMININE, 1)]),
                         {"suggestions": {}, "conflicts": []})


class NextPatchTest(unittest.TestCase):
    """Names from several cues, chair calls, article-less intros,
    unpunctuated Chinese, name-first greetings and origins after a name."""

    def names(self, result, speaker):
        return [s["name"] for s in result["suggestions"].get(speaker, [])]

    # 1. One speaker, two names ---------------------------------------------
    def test_two_names_for_one_speaker_give_a_conflict(self):
        result = speaker_suggestions([
            turn(1, "s3", "I'm Kiran. This is my first call with the group.", 70),
            turn(2, "s1", "Welcome.", 75),
            turn(3, "s3", "I'm Tomas. I was also on the call last month.", 115),
        ])
        self.assertNotIn("s3", result["suggestions"])
        (conflict,) = result["conflicts"]
        self.assertEqual((conflict["type"], conflict["value"], conflict["speakers"]),
                         ("nomes", "Kiran / Tomas", ["s3"]))
        self.assertEqual(len(conflict["quotes"]), 2)
        self.assertTrue(all(q.startswith("I'm") for q in conflict["quotes"]))

    def test_names_from_different_cues_also_conflict(self):
        result = speaker_suggestions([
            turn(1, "s1", "Passo a palavra à Renata.", 0),
            turn(2, "s2", "Bom dia. Meu nome é Paula.", 5),
        ])
        self.assertNotIn("s2", result["suggestions"])
        self.assertEqual(result["conflicts"][0]["type"], "nomes")

    def test_a_single_role_stays_when_names_conflict(self):
        result = speaker_suggestions([
            turn(1, "s1", "I'm Laura, the project manager.", 0),
            turn(2, "s2", "Hello.", 5),
            turn(3, "s1", "I'm Bia, by the way.", 10),
        ])
        self.assertEqual(only(result, "s1"), [(None, "Gerente de projeto", "autoapresentacao", "alta")])

    def test_the_same_person_twice_is_no_conflict(self):
        result = speaker_suggestions([
            turn(1, "s1", "I'm Laura.", 0),
            turn(2, "s2", "Hello.", 5),
            turn(3, "s1", "My name is Laura Silva.", 10),
        ])
        self.assertEqual(self.names(result, "s1"), ["Laura"])
        self.assertEqual(result["conflicts"], [])

    # 2. Calls of the chair ---------------------------------------------------
    REPLY = "Presidenta, boa tarde. Quero falar sobre a pauta de hoje."

    def call(self, text, reply=None, gap=3):
        return [turn(1, "s1", text, 0), turn(2, "s2", reply or self.REPLY, 2 + gap)]

    def test_call_verbs(self):
        for text, name in (
            ("Obrigada, deputado Reginaldo. Chamo agora o deputado Rogério Correia.", "Rogério Correia"),
            ("Eu vou chamar o deputado Carlos Jordy.", "Carlos Jordy"),
            ("Convido agora a deputada Erika Kokay.", "Erika Kokay"),
            ("Próximo orador inscrito é o deputado Ivan Valente.", "Ivan Valente"),
            ("O próximo orador inscrito, deputado Ivan Valente.".replace(",", ""), "Ivan Valente"),
            ("A próxima oradora é a deputada Alice Portugal.", "Alice Portugal"),
            ("A próxima inscrita é a Sandra.", "Sandra"),
            ("Agora passa a palavra para o deputado Mauro Benevides.", "Mauro Benevides"),
            ("Chamamos a deputada Perpétua Almeida.", "Perpétua Almeida"),
        ):
            with self.subTest(text=text):
                self.assertEqual(only(speaker_suggestions(self.call(text)), "s2"),
                                 [(name, None, "passagem", "media")])

    def test_call_and_thanks_give_high_confidence(self):
        turns = self.call("Chamo agora o deputado Paulo Teixeira.") + [
            turn(3, "s1", "Obrigada, deputado Paulo Teixeira. Chamo o deputado Ayrton.", 20)
        ]
        self.assertEqual(only(speaker_suggestions(turns), "s2"),
                         [("Paulo Teixeira", None, "passagem", "alta")])

    def test_announcer_after_the_call_gets_no_name(self):
        reply = ("assumindo a presidência dos trabalhos dessas breves comunicações deputado Hildo "
                 "Rocha vamos continuar acompanhando esta sessão")
        self.assertEqual(speaker_suggestions(self.call("Chamo agora o deputado Ayrton Faleiro.", reply))["suggestions"], {})

    def test_calls_that_give_no_name(self):
        for text, gap in (
            ("Convido a deputada Alice Portugal, ou desculpa, Perpétua Almeida.", 3),  # self-correction
            ("Chamo a atenção de todos para o horário.", 3),                           # no name
            ("Chamo a Comissão de Saúde a se manifestar.", 3),                         # not a person
            ("Chamo agora o deputado Ivan Valente.", 45),                              # answer too late
            ("Chamo o deputado Ivan Valente e depois a deputada Erika Kokay.", 3),     # two people
            ("Chamo o deputado Ivan Valente. " + "Antes disso, quero lembrar a todos das regras. " * 8, 3),
        ):
            with self.subTest(text=text[:50]):
                self.assertEqual(speaker_suggestions(self.call(text, gap=gap))["suggestions"], {})

    def test_origin_is_cut_from_a_called_name(self):
        for text, name in (
            ("Agora convido a deputada Maria do Rosário do Rio Grande do Sul.", "Maria do Rosário"),
            ("Passo a palavra ao deputado Gervásio Maia da Paraíba.", "Gervásio Maia"),
            ("Passo a palavra ao deputado Vicentinho de São Paulo.", "Vicentinho de São Paulo"),  # one name word
            ("Passo a palavra à Ana Maria de Souza.", "Ana Maria de Souza"),                      # not a state
        ):
            with self.subTest(text=text):
                self.assertEqual(self.names(speaker_suggestions(self.call(text)), "s2"), [name])

    # 3. "Eu sou X" without article ---------------------------------------------
    def test_article_less_introductions(self):
        for text, expected in (
            ("Bom dia. Eu sou Fabrício Rocha, eu sou jornalista, apresentador da TV Câmara.",
             [("Fabrício Rocha", None, "autoapresentacao", "alta")]),
            ("Sou Ana, relatora desta comissão.", [("Ana", "Relatora", "autoapresentacao", "alta")]),
        ):
            with self.subTest(text=text):
                self.assertEqual(only(speaker_suggestions([turn(1, "s1", text, 0)]), "s1"), expected)

    def test_article_less_words_that_are_no_names(self):
        for text in (
            "Eu sou Jornalista há vinte anos.",
            "Eu sou Professor da universidade.",
            "eu sou jornalista e apresentador.",
            "Eu sou Flamengo desde criança.",
            "Sou Paulista, de Campinas.",
            "Eu sou Presidente desta comissão.",
        ):
            with self.subTest(text=text):
                names = [s["name"] for s in speaker_suggestions([turn(1, "s1", text, 0)])["suggestions"].get("s1", [])]
                self.assertEqual([n for n in names if n], [])

    # 4. Chinese without punctuation ---------------------------------------------
    def test_unpunctuated_chinese_names(self):
        for text, name in (
            ("大家好我叫周子涵来自深圳研发部门", "周子涵"),
            ("我是王明在北京工作", "王明"),
            ("本人李娜负责测试", "李娜"),
            ("我叫张伟今天给大家分享", "张伟"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.names(speaker_suggestions([turn(1, "s1", text, 0)]), "s1"), [name])

    def test_unpunctuated_chinese_without_a_name(self):
        for text in ("我是说来自深圳的方案", "我是从深圳来的", "我叫来自深圳", "我是负责测试的"):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 0)])["suggestions"], {})

    def test_false_start_blocks_the_whole_sentence(self):
        for text in (
            "我是说来自公司的方案",
            "我是说来自公司的方案。",
            "我是说市场部的方明",
            "我是说，我是王明的同事",
            "我是觉得我叫什么不重要",
        ):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 0)])["suggestions"], {})

    def test_common_words_after_a_surname_are_not_names(self):
        for text in (
            "我是方案的负责人",
            "我是方面的代表",
            "我叫方法论",
            "我是市场部的方案",
            "我是高兴的",
            "我是周末来的",
            "谢谢方案。",
        ):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 0)])["suggestions"], {})

    def test_name_starts_right_after_the_cue(self):
        for text in ("今天我是方明", "这个项目我叫王明", "他说我是李娜"):
            with self.subTest(text=text):
                self.assertEqual(speaker_suggestions([turn(1, "s1", text, 0)])["suggestions"], {})

    def test_fang_names_still_found(self):
        for text, name in (
            ("我是方明", "方明"),
            ("大家好，我是方晓雯。", "方晓雯"),
            ("你好我叫方晓雯来自深圳", "方晓雯"),
            ("我是市场部的方明，打扰一下。", "方明"),
            ("好的 大家好我叫方晓雯来自深圳", "方晓雯"),     # parts joined by a space
        ):
            with self.subTest(text=text):
                self.assertEqual(self.names(speaker_suggestions([turn(1, "s1", text, 0)]), "s1"), [name])

    # 5. Name before the greeting ------------------------------------------------
    def test_name_first_greeting_in_the_call(self):
        result = speaker_suggestions([
            turn(1, "s1", "Conosco o Marcelo Aragão, do Tribunal de Contas. Marcelo, tudo bem? Bom dia.", 0),
            turn(2, "s2", "Como vai? Bom dia. Bom dia, Fabrício. Prazer estar aqui.", 4),
        ])
        self.assertEqual(only(result, "s2"), [("Marcelo", None, "cumprimento", "media")])
        self.assertEqual(only(result, "s1"), [("Fabrício", None, "cumprimento", "media")])

    def test_name_first_greeting_in_the_reply(self):
        result = speaker_suggestions([
            turn(1, "s1", "Vamos ouvir a Sandra. Bom dia, Sandra.", 0),
            turn(2, "s2", "Fabrício, bom dia. Obrigada pelo convite.", 4),
        ])
        self.assertEqual(self.names(result, "s2"), ["Sandra"])
        self.assertEqual(self.names(result, "s1"), ["Fabrício"])

    def test_reply_greeting_several_people_names_only_the_replier(self):
        result = speaker_suggestions([
            turn(1, "s1", "Representa o Ministério Público. Sandra, muito bem-vinda aqui. Bom dia.", 0),
            turn(2, "s2", "Bom dia, deputada Carmen Zanotto, deputado Roberto Lucena, que preside. Obrigada.", 4),
        ])
        self.assertEqual(self.names(result, "s2"), ["Sandra"])
        self.assertNotIn("s1", result["suggestions"])

    def test_name_first_greeting_needs_a_person(self):
        for call in ("Gente, bom dia.", "Presidente, bom dia.", "Brasil, bom dia."):
            with self.subTest(call=call):
                result = speaker_suggestions([
                    turn(1, "s1", "Começamos agora. " + call, 0),
                    turn(2, "s2", "Bom dia, Fabrício.", 4),
                ])
                self.assertNotIn("s2", result["suggestions"])


def nobody(index, text, start, end=None):
    return {
        "segment_id": f"sv1-{index:04d}",
        "speaker_id": None,
        "speaker_state": "overlap_or_transition",
        "attribution_uncertain": True,
        "text": text,
        "start_seconds": start,
        "end_seconds": start + 1 if end is None else end,
    }


class ShortRepliesAndCamaraFormsTest(unittest.TestCase):
    """Patch 0028: short replies between a call and the speech, and the forms
    measured in 206 PublicHearingBR Câmara hearings."""

    SPEECH = (
        "Presidenta, eu quero tratar de três assuntos nesse momento importante da vida "
        "do povo brasileiro. O primeiro deles é o Fundeb."
    )

    def names(self, result, speaker):
        return [s["name"] for s in result["suggestions"].get(speaker, []) if s["name"]]

    def rogerio(self, reply_uncertain=True, middle=None, speech=None, reply="Pois não, presidenta."):
        turns = [
            turn(1, "s2", "Família e também o número de beneficiados. Viva o povo brasileiro! Estamos juntos na luta.", 292, end=298.5),
            turn(2, "s1", "Obrigada, deputado Reginaldo. Chamo agora o deputado Rogério Correia. Vossa Excelência tem "
                          "três minutos. Eu quero lembrar os parlamentares que,", 298.9, end=306.2),
            turn(3, "s1", "ainda que possam vir para o plenário...", 306.4, end=309.4, uncertain=True),
            turn(4, "s1", "Deputado Rogério,", 310.2, end=311.3, uncertain=True),
            nobody(5, "está...", 311.4, 312.2),
            turn(6, "s2", reply, 312.2, end=313.5, uncertain=reply_uncertain),
            nobody(7, "Boa tarde, deputado.", 314.0, 315.1),
        ]
        if middle:
            turns.append(middle)
        turns.append(turn(9, "s3", speech or self.SPEECH, 315.9, end=323.5))
        return turns

    def test_the_rogerio_correia_case(self):
        result = speaker_suggestions(self.rogerio())
        (item,) = result["suggestions"]["s3"]
        self.assertEqual((item["name"], item["kind"], item["confidence"]), ("Rogério Correia", "passagem", "media"))
        self.assertEqual(item["skipped_reply_speakers"], ["s2"])
        self.assertEqual(self.names(result, "s2"), ["Reginaldo"])

    def test_a_trusted_short_reply_is_skipped_and_gets_nothing(self):
        result = speaker_suggestions(self.rogerio(reply_uncertain=False))
        self.assertEqual(self.names(result, "s3"), ["Rogério Correia"])
        self.assertNotIn("Rogério Correia", self.names(result, "s2"))

    def test_a_substantive_uncertain_turn_of_a_third_speaker_still_cancels(self):
        middle = turn(8, "s4", "Senhora presidenta, eu peço a palavra pela ordem para uma questão rápida.", 314.5,
                      end=315.5, uncertain=True)
        result = speaker_suggestions(self.rogerio(middle=middle))
        self.assertNotIn("s3", result["suggestions"])

    def test_a_short_reply_with_a_name_is_not_skipped(self):
        result = speaker_suggestions(self.rogerio(reply="Obrigado, deputado Reginaldo.", reply_uncertain=False))
        self.assertNotIn("Rogério Correia", self.names(result, "s3"))

    def test_past_a_reply_the_speech_must_address_the_chair(self):
        speech = "Eu quero tratar de três assuntos nesse momento importante da vida do povo brasileiro."
        result = speaker_suggestions(self.rogerio(speech=speech))
        self.assertNotIn("s3", result["suggestions"])

    def test_someone_else_called_later_takes_the_floor(self):
        result = speaker_suggestions([
            turn(1, "s1", "Chamo agora o deputado Rogério Correia.", 0, end=3),
            turn(2, "s2", "Pois não, presidenta.", 4, end=5),
            turn(3, "s1", "O deputado Rogério não está. Chamo o deputado Paulo Teixeira.", 6, end=10),
            turn(4, "s3", self.SPEECH, 11, end=20),
        ])
        self.assertEqual(self.names(result, "s3"), ["Paulo Teixeira"])
        self.assertNotIn("Rogério Correia", self.names(result, "s2"))

    def test_a_short_vocative_renews_a_call_far_from_the_end(self):
        filler = "Eu quero lembrar aos parlamentares que o tempo é de três minutos e que o painel está aberto. " * 4
        result = speaker_suggestions([
            turn(1, "s1", "Chamo agora o deputado Rogério Correia. " + filler + "Deputado Rogério,", 0, end=30),
            turn(2, "s2", self.SPEECH, 32, end=40),
        ])
        self.assertEqual(self.names(result, "s2"), ["Rogério Correia"])

    def test_a_vocative_of_someone_else_does_not_renew(self):
        filler = "Eu quero lembrar aos parlamentares que o tempo é de três minutos e que o painel está aberto. " * 4
        for tail in ("Deputado Paulo,", "do Sr. Rogério."):
            with self.subTest(tail=tail):
                result = speaker_suggestions([
                    turn(1, "s1", "Chamo agora o deputado Rogério Correia. " + filler + "Depois, a vez " + tail, 0, end=30),
                    turn(2, "s2", self.SPEECH, 32, end=40),
                ])
                self.assertNotIn("s2", result["suggestions"])

    def test_vexa_dispoe_de_minutos_closes_a_call(self):
        for text in (
            "Por favor, Deputada Bia Kicis, V.Exa. tem 3 minutos.",
            "Deputada Bia Kicis, Vossa Excelência dispõe de três minutos.",
        ):
            with self.subTest(text=text):
                result = speaker_suggestions([
                    turn(1, "s1", text, 0),
                    turn(2, "s2", "Obrigada, presidente. Quero tratar da pauta.", 4),
                ])
                self.assertEqual(self.names(result, "s2"), ["Bia Kicis"])

    def test_absent_or_swapped_names_are_no_call(self):
        for text in (
            "Com a palavra o Deputado Guilherme Boulos. (Pausa.) Ausente.",
            "Passo a palavra ao Deputado Guilherme Boulos, que não está presente.",
            "Tem a palavra o Deputado Guilherme Boulos, que permutou com o Deputado Ivan.",
        ):
            with self.subTest(text=text):
                result = speaker_suggestions([
                    turn(1, "s1", text, 0),
                    turn(2, "s2", "Presidente, boa tarde. Quero tratar da pauta.", 4),
                ])
                self.assertNotIn("Guilherme Boulos", self.names(result, "s2"))

    def test_a_stand_in_gets_no_name(self):
        result = speaker_suggestions([
            turn(1, "s1", "Com a palavra o Deputado Josenildo.", 0),
            turn(2, "s2", "O Deputado Guilherme pediu para substituí-lo na fala, Presidente.", 4),
        ])
        self.assertNotIn("s2", result["suggestions"])

    def test_titles_and_offices_are_never_names(self):
        for opening, name in (
            ("Muito obrigado, Presidente.", None),
            ("Obrigado, Ministro.", None),
            ("Obrigada, Tenente-Coronel.", None),
            ("Obrigado, Sr. Presidente, Deputado Romero.", "Romero"),
            ("Muito obrigado, Exmo. Sr. Deputado Federal Aureo Ribeiro.", "Aureo Ribeiro"),
            ("Muito obrigado, Vice-Prefeito Rufino.", "Rufino"),
        ):
            with self.subTest(opening=opening):
                result = speaker_suggestions([
                    turn(1, "s1", "Era isso o que eu tinha a dizer.", 0),
                    turn(2, "s2", opening + " Vamos adiante.", 4),
                ])
                self.assertEqual(self.names(result, "s1"), [name] if name else [])

    def test_offices_after_eu_sou_are_no_names(self):
        for text in ("Eu sou Vice-Presidente da Comissão.", "Eu sou Reitora de universidade federal."):
            with self.subTest(text=text):
                self.assertEqual(self.names(speaker_suggestions([turn(1, "s1", text, 0)]), "s1"), [])

    def test_thanks_to_the_one_the_previous_speaker_addressed(self):
        result = speaker_suggestions([
            turn(1, "s1", "Deputado Aureo, nós estamos regularizando todos os contratos.", 0),
            turn(2, "s2", "Obrigada, Deputado Aureo. Tem a palavra o Deputado Evair.", 4),
        ])
        self.assertNotIn("s1", result["suggestions"])

    def test_requests_before_por_favor_are_no_names(self):
        for text in ("Conclua, por favor.", "Descreva, por favor, o caminho dos recursos.", "Diga-nos, por favor."):
            with self.subTest(text=text):
                result = speaker_suggestions([
                    turn(1, "s1", text, 0),
                    turn(2, "s2", "Presidente, boa tarde. Vou concluir agora.", 3),
                ])
                self.assertNotIn("s2", result["suggestions"])


class VocativeTest(unittest.TestCase):
    """The measured forms of address: right side, wrong side, commas."""

    LONG = "Era isso que eu queria dizer sobre o orçamento deste ano."
    ANSWER = "O orçamento foi aprovado ontem e segue para a direção."

    def after(self, opening, before=LONG):
        """s1 speaks, s2 opens with the text, s3 goes on."""
        return speaker_suggestions(talk(before, opening, answers=False))

    def before(self, text, reply=ANSWER, gap=1):
        """s1 says the text, s2 speaks next."""
        return speaker_suggestions([turn(1, "s1", text, 0, end=9), turn(2, "s2", reply, 9 + gap, end=20 + gap)])

    def test_openings_that_name_who_spoke_before(self):
        for opening in (
            "Nós é que agradecemos, Dra. Marina. Vamos seguir.",
            "Eu que lhe agradeço, Dra. Marina.",
            "Agradeço, Dra. Marina.",
            "Pois não, Dra. Marina.",
            "Perfeito, Dra. Marina. Então seguimos assim.",
            "Exatamente, Dra. Marina.",
            "Sim, Dra. Marina. Vamos por partes.",
            "Excelente, Dra. Marina. Isso ajuda muito.",
            "Muito bem, Dra. Marina!",
            "Parabéns, Dra. Marina, pela apresentação.",
            "Dra. Marina, parabéns pela apresentação.",
            "Dra. Marina, muito obrigado pelas palavras.",
        ):
            with self.subTest(opening=opening):
                result = self.after(opening)
                self.assertEqual(only(result, "s1"), [("Marina", None, "resposta", "media")])
                self.assertEqual(list(result["suggestions"]), ["s1"])

    def test_calls_and_questions_that_name_who_speaks_next(self):
        for text in (
            "Vamos seguir a pauta. Dra. Marina, V.Sa. tem a palavra.",
            "Vamos seguir a pauta. Dra. Marina, a senhora quer falar?",
            "Vamos seguir a pauta. Dra. Marina, pode continuar.",
            "Dra. Marina, quer falar sobre isso?",
            "Dra. Marina, a senhora está com a palavra.",
            "Vamos seguir a pauta. Dra. Marina, qual foi o valor aprovado?",
            "Dra. Marina, qual foi o valor aprovado?",
            "Vamos seguir a pauta. Dra. Marina, prossiga.",
            "Vamos seguir a pauta. Pois não, Dra. Marina.",
            "Vamos ouvir a próxima. Está pronta para começar, Dra. Marina?",
            "Temos mais uma convidada. Seja bem-vinda, Dra. Marina.",
            "Temos mais uma convidada. Boa tarde, Dra. Marina.",
        ):
            with self.subTest(text=text):
                result = self.before(text)
                self.assertEqual(only(result, "s2"), [("Marina", None, "vocativo", "media")])
                self.assertEqual(list(result["suggestions"]), ["s2"])

    def test_forms_that_hold_without_punctuation(self):
        for text in (
            "vamos seguir a pauta então pois não Dra. Marina",
            "vamos seguir a pauta então por favor Dra. Marina",
            "temos mais uma convidada na sala boa tarde Dra. Marina",
            "Dra. Marina V.Sa. está com a palavra",
        ):
            with self.subTest(text=text):
                self.assertEqual(only(self.before(text), "s2"), [("Marina", None, "vocativo", "media")])

    def test_forms_that_need_the_comma(self):
        for opening in (
            "Perfeito Dra. Marina então seguimos assim",
            "Sim Dra. Marina falou disso",
            "Excelente Dra. Marina isso ajuda",
            "Nós é que agradecemos Dra. Marina vamos seguir",
            "Dra. Marina muito obrigado pelas palavras",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(self.after(opening)["suggestions"], {})
        self.assertEqual(self.before("Vamos seguir. Dra. Marina qual foi o valor?")["suggestions"], {})

    def test_ambiguous_vocatives_name_nobody(self):
        for text in (
            "O valor subiu, Dra. Marina, e depois caiu bastante. Agora vamos seguir com a pauta do dia.",
            "Isso é importante, não é, Dra. Marina? Depois a direção decidiu outra coisa.",
            "Encerramos esta parte. Obrigado, Dra. Marina.",
            "Encerramos esta parte. Dra. Marina.",
            "Dra. Marina.",
            "Boa tarde, Dra. Marina, Dr. Paulo e Dr. Pedro.",
            "Boa tarde, Dra. Marina.",
            "Dra. Marina, o valor subiu bastante neste ano.",
            "Vamos seguir a pauta. Dra. Marina, da direção, tem a palavra na lei.",
            "Falamos com a relatora, Dra. Marina, que tem a palavra final.",
            "Vamos seguir. Alguém quer falar, Dr. Paulo, Dra. Marina?",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.before(text)["suggestions"], {})
                self.assertEqual(speaker_suggestions(talk(self.LONG, text, answers=False))["suggestions"], {})

    def test_absent_late_or_other_person(self):
        text = "Vamos seguir a pauta. Dra. Marina, qual foi o valor aprovado?"
        self.assertEqual(self.before(text, gap=15)["suggestions"], {})
        self.assertEqual(self.before(text, "Dra. Marina, posso responder primeiro.")["suggestions"], {})
        self.assertEqual(self.after("Perfeito, Dra. Marina.", "Dra. Marina, esse é o valor.")["suggestions"], {})
        self.assertEqual(self.after("Perfeito, Então. Seguimos assim.")["suggestions"], {})

    def test_an_untitled_name_must_be_seen_elsewhere(self):
        opening = talk(self.LONG, "Perfeito, Marina. Seguimos assim.", answers=False)
        self.assertEqual(speaker_suggestions(opening)["suggestions"], {})
        elsewhere = [turn(9, "s2", "Depois eu falo com a Marina sobre isso.", 90)]
        self.assertEqual(only(speaker_suggestions(opening + elsewhere), "s1"), [("Marina", None, "resposta", "media")])

    def test_english_is_left_out(self):
        turns = [turn(1, "s1", "We moved on to the next one. Dr. Laura, what is the budget of this?", 0, end=5),
                 turn(2, "s2", "The budget is the same as last year.", 6)]
        self.assertEqual(speaker_suggestions(turns)["suggestions"], {})

    def twice(self, first, second):
        return speaker_suggestions(
            talk(self.LONG, first, answers=False)
            + [turn(4, "s1", self.ANSWER, 30, end=35), turn(5, "s2", second, 36, end=40)]
        )

    def test_repeated_sure_forms_give_high_confidence(self):
        result = self.twice("Perfeito, Dra. Marina.", "Excelente, Dra. Marina.")
        self.assertEqual(only(result, "s1"), [("Marina", None, "resposta", "alta")])
        result = self.twice("Dra. Marina, muito obrigado.", "Dra. Marina, muito obrigado.")
        self.assertEqual(only(result, "s1"), [("Marina", None, "resposta", "media")])
        self.assertNotIn("s1", self.twice("Perfeito, Dra. Marina.", "Perfeito, Dra. Renata.")["suggestions"])

    def test_reinforcement_only_confirms(self):
        alone = self.twice("Boa tarde, Dra. Marina.", "Dra. Marina, o valor subiu bastante.")
        self.assertNotIn("s1", alone["suggestions"])
        for opening in ("Boa tarde, Dra. Marina.", "Dra. Marina, o valor subiu bastante."):
            with self.subTest(opening=opening):
                result = self.twice("Muito obrigado, Dra. Marina.", opening)
                self.assertEqual(only(result, "s1"), [("Marina", None, "agradecimento", "alta")])
                other = self.twice("Muito obrigado, Dra. Marina.", opening.replace("Marina", "Renata"))
                self.assertEqual(only(other, "s1"), [("Marina", None, "agradecimento", "media")])


class ShortAndFullNameTest(unittest.TestCase):
    def thanked(self, first, second, *more):
        return speaker_suggestions([
            turn(1, "s1", "Era isso que eu queria dizer.", 0),
            turn(2, "s2", f"Obrigado, Deputado {first}.", 3),
            turn(3, "s1", "O valor foi aprovado ontem.", 10),
            turn(4, "s2", f"Obrigado, Deputado {second}.", 13),
            *more,
        ])

    def test_surname_and_full_name_are_one_person(self):
        for pair in (("Lippi", "Vitor Lippi"), ("Vitor Lippi", "Lippi"), ("Vitor", "Vitor Lippi")):
            with self.subTest(pair=pair):
                result = self.thanked(*pair)
                self.assertEqual([s["name"] for s in result["suggestions"]["s1"]], ["Vitor Lippi"])
                self.assertEqual(result["conflicts"], [])

    def test_whole_words_only(self):
        result = self.thanked("Lima", "Ana Colima")
        self.assertEqual(result["suggestions"], {})
        self.assertEqual(result["conflicts"][0]["value"], "Ana Colima / Lima")

    def test_a_surname_of_two_people_is_not_joined(self):
        other = turn(9, "s3", "Ontem o Deputado Pedro Silva falou disso.", 60)
        self.assertEqual(self.thanked("Silva", "Ana Silva", other)["suggestions"], {})
        self.assertEqual(self.thanked("Silva", "Ana Silva")["suggestions"]["s1"][0]["name"], "Ana Silva")
