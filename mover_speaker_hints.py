"""Suggest names and roles for anonymous speakers from what they say.

Deterministic, no model. A suggestion needs a literal cue in the transcript:
the speaker introduces themself ("I'm Laura", "eu sou a relatora"), the
previous speaker explicitly hands over the floor at the end of their speech
("passo a palavra à Renata") and this speaker starts within HANDOVER_SECONDS,
or the next speaker opens with a thanks by name ("Muito obrigado, Antônio")
right after this speaker stops. A handover and a thanks that agree give high
confidence; one cue alone gives medium; a handover and a thanks with
different names give nothing and a conflict. A title before the name
("Dr.", "deputada") is not part of the suggested name. Being addressed by a
role ("como designer, você vai...") or greeted ("Boa tarde, Renata") never
names the speaker by itself, because that is attribution by proximity. Only a
crossed greeting exchange counts: speaker A closes their speech greeting X
and the next reliable speaker B, within HANDOVER_SECONDS, opens greeting Y
("...meu Boa Tarde, Professor Serginho." / "Boa Tarde, craque Daniel"). Then
B may be X and A may be Y, both with medium confidence, and a name from
another cue that disagrees drops the greeting and gives a conflict. A
suggestion is never applied on its own: the user confirms it.

Other cues work the same way. A nickname ("pode me chamar de Zé") names the
speaker; a role or title ("Eu sou o Presidente") is never a name. Informal
and English calls ("Fala, Daniel.", "Deputado X, V.Exa. tem a palavra.",
"Let's hear from Laura.", "Laura, would you like to start?") count as a
handover, and "Thanks, X" as a thanks. A roll call ("Renata?" closing a
speech, answered within ROLL_CALL_SECONDS only with "Presente."/"Here.")
names who answers, with high confidence when a meeting has
ROLL_CALL_MANY of them. The time of a suggestion is the start of the turn
where its quote starts.

A question addressed by name points back: "Marta, uma dúvida" or "mais uma
pergunta, Marta" opening a speech names the reliable speaker who stopped
within ADDRESSED_SECONDS, and so does "Marta, ..." right after that speaker
asked or offered something ("alguma dúvida?").

Other vocatives in Portuguese follow the same logic ("Vocatives in
Portuguese" below): "Perfeito, X" opening a speech names who spoke before, and
"X, V.Exa. quer falar?" closing one names who speaks next. They only name a
speaker no other cue names, or raise the confidence of the same name.

A surname and the full name are one person ("Lippi", "Vitor Lippi"), unless
the surname fits two people of the meeting.

Some transcripts come out all lowercase. Only in such a meeting a lowercase
word after a strong cue ("my name is", "i'm") can be a name, outside a long
list of common words, and it is suggested with medium confidence. Stops the
ASR puts inside a role ("I'm the. The industrial. Designer.") are ignored
when matching, and the quote stays literal.
"""

import re
import unicodedata

from mover_product import edge_words_removed

QUOTE_LIMIT = 200
HANDOVER_SECONDS = 30
# A handover must close the caller's speech: at most this much text after the
# name, unless what follows is only courtesy ("Seja bem-vinda.").
HANDOVER_TAIL = 250
# Text allowed between "passo a palavra" and "ao/à/para o ...".
HANDOVER_GAP = 80
NAME_CAPITALS = 4
ROLE_LOOKAHEAD = 2

# Capitalized words that start sentences or fill speech, never names.
BLOCKED = {
    word.casefold()
    for word in (
        "I", "OK", "Okay", "Sorry", "Here", "Just", "Not", "Going", "Sure",
        "Fine", "Glad", "Happy", "Afraid", "Also", "So", "The", "A", "An",
        "Um", "Uh", "Yeah", "Yes", "No", "Hi", "Hello", "Well", "Now", "Right",
        "Alright", "Please", "Thanks", "Thank", "Oh", "But", "And", "Then",
        "Great", "Good", "Cool", "Perfect", "Everyone", "Everybody", "Guys",
        "Bem", "Aqui", "Só", "Muito", "Também", "Então", "Bom", "Boa", "Agora",
        "Mas", "E", "Por", "Obrigado", "Obrigada", "Sim", "Não", "Certo",
        "Pois", "Olá", "Oi", "Gente", "Pessoal", "Senhor", "Senhora",
        "Senhores", "Senhoras", "Isso", "Ele", "Ela", "Eu", "Você", "O", "Os",
        "As", "Um", "Uma", "Dr", "Dra", "Sr", "Sra", "Doutor", "Doutora",
        "Deputado", "Deputada", "Professor", "Professora", "Mr", "Mrs", "Ms",
        "Sir", "Madam", "Chair", "Chairman", "Chairwoman", "Excelência",
        # Titles and offices used for people in the Câmara's hearings
        # ("Obrigado, Presidente.", "Muito obrigado, Exmo. Sr. Deputado X",
        # "eu sou Reitora", "Vice-Prefeito Rufino"): never a name.
        "Presidente", "Presidenta", "Ministro", "Ministra", "Vereador", "Vereadora",
        "Senador", "Senadora", "Relator", "Relatora", "Líder", "Parlamentar",
        "Parlamentares", "Deputados", "Deputadas", "Chefe", "Vice", "Reitor", "Reitora",
        "Exmo", "Exma", "Excelentíssimo", "Excelentíssima", "Prof", "Profa", "Prefeito",
        "Prefeita", "Governador", "Governadora", "Secretário", "Secretária",
        "Coordenador", "Coordenadora", "Diretor", "Diretora", "Conselheiro",
        "Conselheira", "Delegado", "Delegada", "Coronel", "Tenente", "Capitão", "Major",
        "General", "Pastor", "Pastora", "Padre", "Frei", "Irmã", "Desembargador",
        "Desembargadora", "Juiz", "Juíza", "Promotor", "Promotora", "Procurador",
        "Procuradora", "Defensor", "Defensora", "Embaixador", "Embaixadora", "Federal",
        "Estadual", "Colegas", "Companheiro", "Companheira",
        # Requests of the chair before "por favor": "Conclua, por favor."
        "Conclua", "Descreva", "Continue", "Prossiga", "Aguarde", "Fale", "Explique",
        "Responda", "Termine", "Finalize", "Complete", "Repita", "Estou", "Estamos",
        # Words of an office that follow its title: "Secretário Executivo".
        "Executivo", "Executiva", "Adjunto", "Adjunta", "Geral", "Especial",
    )
}
PARTICLES = {"da", "das", "de", "do", "dos", "e", "van", "von", "del"}
CAPITALIZED = re.compile(r"[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ'’-]+")

# Closed list of roles, longest first, with the Portuguese display label.
ROLES = (
    ("user interface designer", "Designer de interface"),
    ("user interface", "Designer de interface"),
    ("industrial designer", "Designer industrial"),
    ("interface designer", "Designer de interface"),
    ("project manager", "Gerente de projeto"),
    ("gerente de projetos", "Gerente de projeto"),
    ("gerente de projeto", "Gerente de projeto"),
    ("marketing expert", "Marketing"),
    ("marketing", "Marketing"),
    ("presidente", "Presidente"),
    ("relatora", "Relatora"),
    ("relator", "Relator"),
    ("secretária", "Secretária"),
    ("secretário", "Secretário"),
    ("coordenadora", "Coordenadora"),
    ("coordenador", "Coordenador"),
    ("moderadora", "Moderadora"),
    ("moderador", "Moderador"),
    ("facilitadora", "Facilitadora"),
    ("facilitador", "Facilitador"),
    ("diretora", "Diretora"),
    ("diretor", "Diretor"),
    ("gerente", "Gerente"),
    ("designer", "Designer"),
)
ROLE_LABELS = dict(ROLES)
ROLE = r"(?P<role>" + "|".join(re.escape(role) for role, _ in ROLES) + r")(?![\w-])"
ARTICLE = r"(?:(?:the|your|our|a|an|o|a)\s+)?"
I_AM = r"(?:i'm|i’m|i am)"

NAME_INTRO = re.compile(
    r"(?<![\w'’])(?:" + I_AM + r"|my name is|my name's|my name’s|eu sou (?:o|a)"
    r"|meu nome é|me chamo)\s+",
    re.IGNORECASE,
)
# "Eu sou Fabrício Rocha", "Sou Ana": no article, so the word after "sou"
# must be a capitalized name outside SOU_NOT_NAMES ("Sou Jornalista",
# "eu sou Flamengo", "sou Paulista" are no names).
SOU_INTRO = re.compile(r"(?<![\w'’])(?i:(?:eu\s+)?sou)\s+(?=[A-ZÀ-ÖØ-Þ])")
SOU_NOT_NAMES = {
    "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).casefold()
    for word in """
    jornalista apresentador apresentadora repórter reporter radialista advogado advogada
    engenheiro engenheira médico médica enfermeiro enfermeira estudante aluno aluna
    servidor servidora funcionário funcionária empresário empresária economista
    contador contadora técnico técnica analista consultor consultora assessor assessora
    pesquisador pesquisadora cientista policial delegado delegada juiz juíza promotor
    promotora procurador procuradora auditor auditora fiscal militar bombeiro padre
    pastor pastora agricultor agricultora produtor produtora trabalhador trabalhadora
    sindicalista vereador vereadora prefeito prefeita governador governadora senador
    senadora candidato candidata líder membro integrante representante cidadão cidadã
    brasileiro brasileira paulista carioca mineiro mineira gaúcho gaúcha baiano baiana
    nordestino nordestina paraense goiano goiana capixaba cearense pernambucano
    pernambucana paraibano paraibana amazonense catarinense paranaense maranhense
    piauiense potiguar alagoano alagoana sergipano sergipana tocantinense
    cristão cristã católico católica evangélico evangélica espírita
    flamengo corinthians palmeiras vasco fluminense botafogo grêmio gremio internacional
    cruzeiro atlético santos são sport bahia vitória fortaleza
    deus mãe pai filho filha avô avó tio tia mulher homem negro negra branco branca
    favorável contrário contrária autor autora dono dona sócio sócia fã eu ele ela
    """.split()
}

# "This is Crown, the one we're wearing" is about a microphone: "this is X"
# and "aqui é X" only name the speaker with "speaking"/"falando" after X.
SPEAKING = re.compile(r"(?<![\w'’])(?:this is|aqui é(?: (?:o|a))?)\s+", re.IGNORECASE)
SPEAKING_AFTER = re.compile(r"\s*,?\s+(?:speaking|falando)(?![\w-])", re.IGNORECASE)
ROLE_INTRO = re.compile(
    r"(?<![\w'’])(?:"
    + I_AM
    + r"\s+(?:supposed to be\s+|going to be\s+)?"
    + ARTICLE
    + r"|i'll be\s+(?:the\s+)?|i’ll be\s+(?:the\s+)?|i will be\s+(?:the\s+)?"
    r"|my role is\s+(?:(?:the|a|an)\s+)?"
    r"|eu sou (?:o|a)\s+|sou (?:o|a)\s+)"
    + ROLE,
    re.IGNORECASE,
)
ROLE_AS = re.compile(r"(?<![\w'’])como\s+" + ROLE + r",\s*eu\b", re.IGNORECASE)
# "as a marketing expert", "being as the designer": only when the speaker
# talks about themself in the same sentence (I, I'm, I'll, me, my).
ROLE_SELF = re.compile(
    r"(?<![\w'’])(?:being\s+(?:as\s+)?|as\s+)(?:(?:the|a|an)\s+)?" + ROLE,
    re.IGNORECASE,
)
SELF = re.compile(r"(?<![\w'’])(?:i|i'm|i’m|i'll|i’ll|me|my)(?![\w'’])", re.IGNORECASE)
SELF_WINDOW = 80
# Words a stop of the ASR may cut from the rest of a role phrase.
JOINERS = {"the", "a", "an", "our", "your", "o", "user", "interface", "industrial", "project", "gerente"}
# A role right after the name: "Laura, and I'm the project manager", "Renata, relatora".
ROLE_AFTER_NAME = re.compile(
    r"\s*,?\s*(?:(?:and|e)\s+)?(?:(?:" + I_AM + r"|eu sou|sou)\s+)?"
    r"(?:supposed to be\s+|going to be\s+)?" + ARTICLE + ROLE,
    re.IGNORECASE,
)
# "I'm Laura, and I'm" with the role in the speaker's next turn.
DANGLING = re.compile(
    r"\s*,?\s*(?:and|e)\s+(?:" + I_AM + r"|sou|eu sou)\s*(?:the|o|a)?\s*[.,…-]*\s*$",
    re.IGNORECASE,
)
ROLE_AT_START = re.compile(r"\s*" + ARTICLE + ROLE, re.IGNORECASE)

# Titles before a name; never part of the suggested name.
TITLE = (
    r"(?:(?i:dra?|sra?|profa?|mrs?|ms|exm[oa])\.?|(?i:doutora?|senhora?|dona"
    r"|deputad[oa](?:\s+(?:federal|estadual|distrital))?|professora?"
    r"|vereadora?|senadora?|ministr[oa]|presidente|presidenta|excelentíssim[oa]"
    r"|vice-[a-zà-ÿ]+|prefeit[oa]|governadora?|secretári[oa]|relatora?|líder|delegad[oa]"
    r"|coronel|tenente(?:-coronel)?|general|capitão|major|pastora?|padre|frei|irmã"
    r"|conselheir[oa]|desembargadora?|juíza?|juiz|promotora?|procuradora?"
    r"|defensora?(?:\s+pública)?|embaixadora?|reitora?)(?![\w'’-]))"
)
# Titles before a name, also with a comma: "Presidente, Deputado Rodrigo".
TITLES = re.compile(r"(?:" + TITLE + r",?\s+)*")
TITLED_NAME = re.compile(r"(?<![\w'’])" + TITLE + r"\s+[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]")
PASS_CUE = re.compile(
    r"(?<![\w'’])(?:passo|passa|passamos|concedo|concedemos|vou passar|vou conceder|passarei"
    r"|concederei)\s+a\s+palavra(?![\w'’])",
    re.IGNORECASE,
)
# Calls of the chair: "Chamo agora o deputado X", "vou chamar a X",
# "convido o X", "chamamos a X", "próximo orador inscrito é o X",
# "a próxima inscrita é a X". The name follows right after.
CALL_VERB = re.compile(
    r"(?<![\w'’])(?:(?:chamo|vou chamar|chamamos|convido)(?:\s+agora)?"
    r"|(?:(?:o|a)\s+)?(?:próximo\s+orador(?:\s+inscrito)?|próxima\s+oradora(?:\s+inscrita)?"
    r"|próximo\s+inscrito|próxima\s+inscrita)(?:\s+é)?)"
    r"\s+(?:(?:o|a)\s+)?(?=\S)",
    re.IGNORECASE,
)
# After a CALL_VERB call, the one who answers opens addressing the chair or
# the room ("Presidenta, boa tarde", "Senhores deputados", "me ouve?"). A TV
# announcer between the call and the speech ("assumindo a presidência dos
# trabalhos, deputado X...") does not, and gets no name.
ADDRESS = re.compile(
    r"(?<![\w'’])(?i:president[ea]s?|presidenta|senhor(?:a|es|as)?|sr\.?|sra\.?|boa tarde|bom dia"
    r"|boa noite|obrigad[oa]s?|agradeço|colegas|deputad[oa]s|parlamentares|cumprimento"
    r"|saúdo|ouvindo|me ouve|olá|oi)(?![\w'’])"
)
ADDRESS_OPENING = 150
# The caller corrects themself right after the name: "a Alice, ou melhor, a
# Perpétua", "Alice Portugal ou desculpa Perpétua Almeida". No suggestion.
SELF_CORRECTION = re.compile(
    r"\s*[,.]?\s*(?i:ou|desculp\w*|perdão|aliás|quer dizer|digo|ou melhor)(?![\w'’])"
)
# The called person is absent or swapped: "Deputado X? (Pausa.) Não está.",
# "o Deputado X não se encontra", "permutou com o Deputado X". In the
# Câmara hearings only 9% of such names spoke next. No suggestion.
ABSENT_AFTER = re.compile(
    r"[^.!?]{0,40}?[.!?]?\s*(?:\((?i:pausa|ausente)\.?\)"
    r"|(?:(?i:que|infelizmente|ainda|ele|ela)\s+)?(?i:não\s+(?:está|se encontra|esteve)"
    r"(?:\s+(?:presente|aqui|conectad[oa]|on-?line|na sala|no plenário))?\s*(?:[.!,;]|$)"
    r"|não\s+(?:pôde|pode vir|compareceu|conseguiu (?:vir|chegar|se conectar)|chegou)"
    r"|está\s+ausente|ausente|se ausentou|teve que sair|precisou sair"
    r"|(?:que\s+)?(?:permutou|trocou|cedeu)\s+(?:a\s+(?:sua\s+)?(?:vez|inscrição)\s+)?com))"
)
SWAP_BEFORE = re.compile(
    r"(?i:permut\w*|troc\w+|invert\w+)\s+(?:[^.!?]{0,30}?\s+)?(?i:com)\s+(?:\S+\s+){0,3}$"
)
# Origins said after the name in a call: "Maria do Rosário do Rio Grande do
# Sul". A state name, or the start of one, after a particle is cut off when
# at least two name words come before it.
STATES = (
    "Acre", "Alagoas", "Amapá", "Amazonas", "Bahia", "Ceará", "Distrito Federal",
    "Espírito Santo", "Goiás", "Maranhão", "Mato Grosso", "Mato Grosso do Sul",
    "Minas Gerais", "Pará", "Paraíba", "Paraná", "Pernambuco", "Piauí", "Rio de Janeiro",
    "Rio Grande do Norte", "Rio Grande do Sul", "Rondônia", "Roraima", "Santa Catarina",
    "São Paulo", "Sergipe", "Tocantins",
)
# What leads to the name after PASS_CUE and up to HANDOVER_GAP characters
# without a sentence end: "ao", "à", "para o", "com a"...
PASS_TO = re.compile(
    r"(?<![\w'’])(?:à|ao|a|para(?:\s+(?:o|a))?|com\s+(?:o|a))\s+", re.IGNORECASE
)
# Name right after the cue: "com a palavra, a Renata", "a palavra está com o Dr. X".
HANDOVER_BEFORE = re.compile(
    r"(?<![\w'’])(?:com a palavra(?:,\s*|\s+(?:o|a)\s+)(?:(?:o|a)\s+)?"
    r"|a palavra (?:está|fica) com (?:o|a)\s+|over to you,?\s+"
    r"|tem a palavra(?:,\s*|\s+)(?:(?:o|a)\s+)?"
    r"|let's hear from\s+|let’s hear from\s+|let us hear from\s+|next up is\s+"
    r"|i'll hand (?:it )?over to\s+|i’ll hand (?:it )?over to\s+|i will hand (?:it )?over to\s+)",
    re.IGNORECASE,
)
INFORMAL_CALL = re.compile(
    r"(?:^|(?<=[.!?…])\s+|(?<=[.!?…]))(?:(?i:então|bom|ok|beleza|agora)[,]?\s+)?"
    r"(?i:fala|pode falar|diga|sua vez|vai lá),\s*"
)
CONVIDO = re.compile(r"(?<![\w'’])convido\s+(?:(?:o|a)\s+)?", re.IGNORECASE)
CONVIDO_AFTER = re.compile(
    r"[^.!?]{0,60}?(?<![\w'’])(?:a|para)\s+(?:falar|fazer uso da palavra|usar a palavra|se manifestar)(?![\w'’])",
    re.IGNORECASE,
)
# Name before the cue: "Renata, pode falar", "Renata, a palavra está contigo".
HANDOVER_AFTER = re.compile(
    r"\s*,\s*(?:a palavra é sua|a palavra (?:está|fica) (?:contigo|com você|com (?:o senhor|a senhora))"
    r"|pode falar|por favor|go ahead|your turn"
    r"|(?:v\.\s?exa\.|vossa excelência|o senhor|a senhora|você)\s+tem a palavra"
    # Câmara hearings: 30 of 31 named "X, V.Exa. dispõe de N minutos" were
    # answered by X (survey of PublicHearingBR hearings).
    r"|(?:v\.\s?exa\.|vossa excelência|o senhor|a senhora|você)\s+(?:dispõe|disporá|tem|terá)"
    r"\s+(?:de\s+)?(?:até\s+)?\S+\s+minutos"
    r"|(?:would you like|do you want) to (?:start|begin|go first))(?![\w'’])",
    re.IGNORECASE,
)
NAME_BEFORE = re.compile(
    r"(?<![\w'’])((?:[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ'’-]+\s+(?:(?:da|das|de|do|dos|e)\s+)?){0,3}"
    r"[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ'’-]+)$"
)
# A second person in the same call: "ao Dr. X e, na sequência, à Dra. Y".
SECOND_NAME = re.compile(
    r"[^.!?]{0,80}?(?<![\w'’])(?:e|depois|em seguida|na sequência)(?![\w'’])[^.!?]{0,40}?"
    r"(?<![\w'’])(?:à|ao|a|o|para(?:\s+(?:o|a))?)\s+(?:" + TITLE + r"\s+)*(?=[A-ZÀ-ÖØ-Þ])",
    re.IGNORECASE,
)
# Words that follow "à"/"ao" in a call and are never a person.
NOT_PEOPLE = {
    "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).casefold()
    for word in (
        "Comissão", "Câmara", "Mesa", "Casa", "Presidência", "Plenário",
        "Senado", "Congresso", "Assembleia", "Conselho", "Ministério",
    )
}
# "Renata e Silvia": two people.
AND_NAME = re.compile(r"\s+(?:e|and)\s+(?:" + TITLE + r"\s+)*[A-ZÀ-ÖØ-Þ]")
# Sentences that may follow a handover: "Seja bem-vinda.", "Por favor."
COURTESY = re.compile(
    r"(?i:seja bem[- ]vind[oa]s?|bem[- ]vind[oa]s?|por favor|fique à vontade"
    r"|pode começar|pode falar|tem a palavra|a palavra é sua|a palavra está contigo"
    r"|(?:muito )?obrigad[oa]|boa tarde|bom dia|boa noite)"
)
# Thanks by name at the start of the next speech: "Muito obrigado, Antônio",
# "Bem, muito obrigado, Orlando Silva", "Eu que agradeço, doutor Gustavo".
THANKS = re.compile(
    r"\s*(?:(?:bem|bom|então|olha|ok|okay|sim|well|great|right|alright|yes|yeah)[,.!]?\s+)?"
    r"(?:(?:muito\s+)?obrigad[oa][.!]?\s+)*"
    r"(?:(?:muito\s+)?obrigad[oa],?|eu (?:é )?que agradeço,?"
    r"|(?:thanks|thank you)(?:\s+(?:so|very)\s+much|\s+a\s+lot)?,?)\s+",
    re.IGNORECASE,
)


# "Pode me chamar de Zé", "sou conhecido como Tião": the speaker's own name.
NICKNAME = re.compile(
    r"(?<![\w'’])(?:pode me chamar de|podem me chamar de|me chamam de"
    r"|sou conhecid[oa] como|sou conhecid[oa] por)\s+",
    re.IGNORECASE,
)
NOT_NICKNAMES = {
    "chato", "chata", "louco", "louca", "maluco", "maluca", "doido", "doida",
    "burro", "burra", "bobo", "boba", "você", "voce", "qualquer", "como",
    "senhor", "senhora", "amigo", "amiga", "querido", "querida",
}
# Roll call: the caller's speech ends with a bare name and "?" ("Renata?",
# "Ana. Dr. Paulo?"), and the next speaker answers only with presence.
ROLL_CALL = re.compile(r"(?:^|(?<=[.!?…])\s*)(?P<call>[A-ZÀ-ÖØ-Þ][^.!?…]{0,60}?)\s*\?\s*$")
PRESENCE = re.compile(
    r"(?i:(?:(?:sim|yes|yeah)[,!.]?\s+)?(?:presente|aqui|estou aqui|tô aqui|aqui estou"
    r"|pronto|pronta|here|present|i'm here|i’m here|i am here)"
    r"(?:[,!]?\s+(?:sim|yes|presidente|senhor presidente|senhora presidenta?"
    r"|deputad[oa]|professora?|sir|madam))?)"
)
ROLL_CALL_SECONDS = 10
ROLL_CALL_MANY = 3
# Roles and titles are never names: "Eu sou o Presidente" gives a role.
NOT_NAMES = {
    word
    for role in ROLE_LABELS
    for word in role.split()
} | {"presidente", "presidenta", "vice-presidente", "deputado", "deputada", "senador",
     "senadora", "vereador", "vereadora", "ministro", "ministra", "doutor", "doutora"}
SOU_NOT_NAMES |= {
    "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).casefold()
    for word in NOT_NAMES
}


# Greetings that may carry a name: "Boa tarde, Professor Serginho", "Hi John".
GREETING = re.compile(
    r"(?<![\w'’])(?:boa tarde|bom dia|boa noite|olá|oi|e aí|good morning|good afternoon"
    r"|good evening|hi|hello|welcome)(?![\w'’])[ \t]*,?[ \t]*",
    re.IGNORECASE,
)
# Epithets between the greeting and the name; never part of the name.
EPITHETS = re.compile(
    r"(?:(?i:meu|minha|querid[oa]|car[oa]|amig[oa]|craque|professora?|dr\.?|dra\.?"
    r"|doutora?|sra?\.?|seu|dona)\s+)*"
)
# Capitalized words after a greeting that greet a group, not a person.
GREETED_GROUPS = {
    "brasil", "galera", "turma", "time", "todos", "todas", "everyone", "everybody",
    "folks", "ouvinte", "ouvintes", "amigos", "amigas", "back",
}
# The greeting that closes A's speech and the one that opens B's.
GREETING_OPENING = 150
# Farewells, exchanged the same way: "Tchau, Daniel." / "Valeu, Ana, até mais."
FAREWELL = re.compile(
    r"(?<![\w'’])(?:obrigad[oa] e até (?:logo|mais|a próxima)|tchau|valeu|até mais|até a próxima"
    r"|até logo|um abraço|abraço|bye|goodbye|good bye|see you|take care|cheers)"
    r"(?![\w'’])[ \t]*,?[ \t]*",
    re.IGNORECASE,
)

# Identification on a call, at the start of the speaker's own speech:
# "Alô, aqui é a Renata, da Voz das Mulheres", "Quem fala é o Pedro",
# "Renata falando", "Laura here.", "Hi, it's Mary from finance".
CALL_LEAD = re.compile(
    r"(?:(?i:alô|alo|oi|olá|ola|bom dia|boa tarde|boa noite|hi|hello|hey|good morning"
    r"|good afternoon|good evening|pessoal|gente|everyone|everybody|all|ok|okay|tudo bem)"
    r"[,.!?]*\s+)*"
)
CALL_BEFORE = re.compile(
    r"(?i:(?:aqui\s+)?quem fala é(?:\s+(?:o|a))?|aqui é(?:\s+(?:o|a))?|it's|it’s|it is)\s+"
)
# What must follow the name for each cue.
CALL_AFTER = {
    "aqui é": re.compile(r"\s*,?\s+(?i:falando)(?![\w'’])|\s*,\s*(?:da|do|de|das|dos)\s"),
    "it's": re.compile(r"\s+(?i:from)\s"),
    "quem fala é": re.compile(r"(?=[\s,.!?…]|$)"),
}
NAME_FIRST_AFTER = re.compile(r"\s*,?\s+(?i:falando)(?![\w'’])|\s+(?i:here)\s*[.!,]")
# Capitalized words that are never who is on the line.
NOT_CALLERS = {
    "zoom", "teams", "google", "meet", "microsoft", "skype", "whatsapp", "apple",
    "samsung", "alexa", "siri", "crown", "brasil", "nobody", "somebody", "someone",
    "anyone", "everything", "nothing", "same", "me", "us", "you", "we", "all",
    "lugar", "aqui",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "today", "tomorrow",
    "segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo",
    "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
    "setembro", "outubro", "novembro", "dezembro", "hoje", "amanhã",
}
LOWER_CALL = re.compile(
    r"(?:aqui\s+)?quem fala é(?:\s+(?:o|a))?\s+(?P<name>[a-zß-öø-ÿ][a-zß-öø-ÿ'’-]*[a-zß-öø-ÿ])"
    r"(?=\s*[,.;!?…]|\s*$)",
    re.IGNORECASE,
)
CALL_OPENING = 60

# The speaker talks about X in the third person: X is not this speaker.
REFERENCES = (
    (re.compile(r"(?<![\w'’])(?i:como|conforme)\s+(?:(?i:o|a)\s+)?"),
     re.compile(r"\s+(?i:disse|falou|comentou|colocou|mencionou|explicou|lembrou)(?![\w'’])")),
    (re.compile(r"(?<![\w'’])(?i:concordo)\s+(?:(?i:plenamente|totalmente)\s+)?(?i:com)\s+(?:(?i:o|a)\s+)?"), None),
    (re.compile(r"(?<![\w'’])(?i:o que)\s+(?:(?i:o|a)\s+)?"),
     re.compile(r"\s+(?i:falou|disse|colocou|comentou)(?![\w'’])")),
    (re.compile(r"(?<![\w'’])(?i:fala)\s+(?i:d[oa])\s+"), None),
    (re.compile(r"(?<![\w'’])(?i:as)\s+"),
     re.compile(r"\s+(?i:said|mentioned|noted|pointed out)(?![\w'’])")),
    (re.compile(r"(?<![\w'’])(?i:i)\s+(?i:agree)\s+(?i:with)\s+"), None),
    (re.compile(r"(?<![\w'’])(?i:what)\s+"), re.compile(r"\s+(?i:said)(?![\w'’])")),
    (re.compile(r"(?<![\w'’])(?i:building)\s+(?i:on)\s+"), re.compile(r"['’]s\s+(?i:point)(?![\w'’])")),
)


# Lowercase transcripts: common English and Portuguese words that follow
# "i'm" or "my name is" and are never names.
COMMON_WORDS = frozenset(
    """
    a about above absolutely across actually adding afraid after again against
    ago ahead all almost alone along already alright also always am amazed
    an and angry another answering any anyway anything are around as asking at
    available aware away awful back bad based basically be because been before
    behind being believe best better between big bit blind both bored bound
    brief busy but by calling can capable careful certain checking clear close
    coming completely concerned confident confused considering constantly
    continuing convinced could curious currently dead dealing definitely did
    different do doing done double down drawing due during each eager easy
    either else employed english enjoying enough entirely equally especially
    even ever every everything exactly excited exhausted expecting explaining
    extremely fair fairly familiar far fast feeling few fine finished finishing
    first focused following fond for fortunate free from frustrated full fully
    funny generally getting giving glad going gonna good got gotta grateful great
    guessing had half happy hard has have having he hearing her here hers him
    his hoping how however hungry i ill impressed in including indeed interested
    into is it its itself joking just keen keeping kidding kind kinda late later
    leaving less like likely listening literally little living looking lost
    lucky made mainly making many may maybe me meant mentioning merely might
    mine more most mostly moving much must my myself near nearly necessarily
    need needed neither nervous never new next nice no nobody none nor normally
    not nothing now obviously of off often oh ok okay old on once one only open
    or other our ours ourselves out over overly own part partly perfectly
    perhaps personally planning playing pleased possibly pretty probably proud
    pulling putting quite rather ready real really reasonably relieved
    reminded right running sad same saying scared second seeing seriously
    several shall she short should showing sick simply since sitting slightly
    so some somebody someone something sometimes somewhat soon sorry speaking
    standing starting still stuck such suggesting supposed sure surprised
    taking talking telling than thankful that the their them themselves then
    there these they thinking this those though through thrilled tired to too
    totally trying two uh um under unsure until up upset us used using usually
    very waiting walking wanting was we well were what whatever when where
    whether which while who whole why will willing with within without
    wondering working worried would wrong yeah yes yet you your yours yourself
    able across aim allowed already alright anxious ashamed assuming asked
    becoming beginning bringing building buying call came certainly choosing
    coming considering cool correct counting creating cutting deciding doing
    driving eating ending entering expecting facing falling feeding fixing
    getting gonna guess handling heading helping holding hope imagining
    informed joining just kinda knowing leading learning letting losing loving
    meeting missing needing noticing ok offering opening ordering paying
    picking preparing presenting pretty pushing reading reaching recording
    referring remembering responsible saying sending setting sharing
    showing sitting staying supposed switching testing thanks thank there
    trying turning typing understanding wanna wearing whatever writing
    eu você voce ele ela nós nos vocês eles elas o a os as um uma uns umas de
    da do das dos em no na nos nas por para pra pro com sem sobre entre até
    que quem qual quando onde como porque porquê se não nao sim já ja ainda
    também tambem só so muito muita pouco mais menos bem mal aqui ali lá la
    agora hoje ontem amanhã sempre nunca talvez então entao mas ou e é sou
    estou está esta estava era foi fui ser estar ter tenho tem vou vai indo
    fazendo falando dizendo pensando querendo achando tentando trabalhando
    chegando saindo voltando ficando olhando vendo esperando procurando
    certo certa claro feliz contente cansado cansada pronto pronta aberto
    novo nova velho velha bom boa grande pequeno pequena meio meia isso isto
    aquilo esse essa este aquele aquela meu minha seu sua nosso nossa tudo
    nada algo alguém ninguém todo toda todos todas cada outro outra mesmo
    mesma assim tipo né ne obrigado obrigada desculpa desculpe ok okay oi olá
    ola tchau gente pessoal senhor senhora responsável responsavel
    encarregado encarregada contra desde durante perto longe dentro fora
    """.split()
)
LOWER_NAME_CUE = re.compile(
    r"(?<![\w'’])(?i:my name is|my name's|my name’s|" + I_AM[3:-1]
    + r"|meu nome é|me chamo)\s+(?P<name>[a-zß-öø-ÿ][a-zß-öø-ÿ'’-]*[a-zß-öø-ÿ])"
    r"(?=\s*[,.;!?…]|\s+(?i:and|e)(?![\w'’])|\s+(?i:" + I_AM[3:-1] + r")(?![\w'’])|\s*$)"
)
LOWERCASE_SHARE = 0.01
LOWERCASE_MIN_WORDS = 20
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def lowercase_transcript(turns):
    """True when under LOWERCASE_SHARE of all words start with a capital letter,
    over at least LOWERCASE_MIN_WORDS words. Sentence starts and the pronoun I
    count too: mid-sentence capitals are rare in any English transcript, so
    only a transcript without capitals even there is "all lowercase"."""
    capitals = total = 0
    for turn in turns:
        text = turn.get("text")
        if not isinstance(text, str):
            continue
        for match in WORD.finditer(text):
            total += 1
            capitals += match.group()[0].isupper()
    return total >= LOWERCASE_MIN_WORDS and capitals / total < LOWERCASE_SHARE


def normalized(text):
    """(text without ASR stops inside a role phrase, map to positions in text).

    "I'm the. The industrial. Designer." gives "I'm the industrial Designer.":
    a stop or comma after a JOINERS word goes, and the word repeated right
    after it ("the. The") counts once. map[i] is the position in text of
    character i; the spaces between words map to the character before them."""
    tokens = list(re.finditer(r"\S+", text))
    out, where, previous = [], [], None
    for index, token in enumerate(tokens):
        word, start = token.group(), token.start()
        bare = word.rstrip(".,")
        core = bare.casefold()
        if previous in JOINERS and core == previous:
            continue
        if core in JOINERS and len(word) - len(bare) == 1 and index + 1 < len(tokens):
            word = bare
        if out:
            out.append(" ")
            where.append(start - 1)
        out.append(word)
        where.extend(range(start, start + len(word)))
        previous = core
    return "".join(out), where


def original_span(where, start, end):
    return where[start], where[end - 1] + 1


def speaks_of_self(text, start, end):
    """True when I, I'm, I'll, me or my is in the sentence around [start, end)."""
    left = max(text.rfind(c, 0, start) for c in ".!?…") + 1
    left = max(left, start - SELF_WINDOW)
    rights = [i for i in (text.find(c, end) for c in ".!?…") if i != -1]
    right = min([len(text), end + SELF_WINDOW, *rights])
    return bool(SELF.search(text[left:start]) or SELF.search(text[end:right]))


def lowercase_name(word):
    """A lowercase word after a strong cue, as a capitalized name, or None."""
    folded = word.casefold()
    if (
        len(folded) < 2
        or folded in COMMON_WORDS
        or folded in BLOCKED
        or folded in PARTICLES
        or any(folded == role or folded in role.split() for role in ROLE_LABELS)
    ):
        return None
    return word[0].upper() + word[1:]


# "Vice-Presidente", "Tenente-Coronel" split by the word pattern, and verbs
# with a pronoun ("Diga-nos", "Explique-me"): never names.
CLITIC = re.compile(r"-(?:me|te|se|nos|vos|lhe|lhes|o|a|os|as|lo|la|los|las)$", re.IGNORECASE)


def blocked(word):
    return (
        word.casefold() in BLOCKED
        or word.rstrip("-").casefold() in BLOCKED
        or bool(CLITIC.search(word))
    )


def proper_name(text, start, *, leading_blocked_ok=False, capitals=None):
    """Up to three words (particles count) at text[start:], or None.

    With capitals, up to that many capitalized words plus the particles
    between them. Case-sensitive."""
    words, position = [], start
    while (
        len(words) < 3
        if capitals is None
        else sum(not word.islower() for word in words) < capitals
    ):
        match = CAPITALIZED.match(text, position)
        if not match:
            break
        words.append(match.group())
        position = match.end()
        gap = re.match(r" (?:(?:da|das|de|do|dos|e) )?", text[position:])
        if not gap or not CAPITALIZED.match(text, position + gap.end()):
            break
        if gap.group().strip():
            words.append(gap.group().strip())
        position += gap.end()
    while words and leading_blocked_ok and blocked(words[0]):
        words.pop(0)
    while words and words[-1].casefold() in PARTICLES:
        words.pop()
    if not words or blocked(words[0]):
        return None, start
    kept = []
    for word in words:
        if blocked(word):
            break
        kept.append(word)
    while kept and kept[-1].casefold() in PARTICLES:
        kept.pop()
    if not kept:
        return None, start
    name = " ".join(kept)
    return name, text.index(name, start) + len(name)


def quote_around(text, start, end):
    """A literal excerpt of at most QUOTE_LIMIT characters around a cue."""
    room = max(0, QUOTE_LIMIT - (end - start))
    left = max(0, start - room // 2)
    right = min(len(text), end + (room - (start - left)))
    if left > 0:
        space = text.find(" ", left, start)
        left = space + 1 if space != -1 else left
    if right < len(text):
        space = text.rfind(" ", end, right)
        right = space if space != -1 else right
    return text[left:right].strip()[:QUOTE_LIMIT]


def word_span(word):
    span = word.get("characters")
    if isinstance(span, str):
        span = span.split()
    try:
        start, end = (int(value) for value in span)
    except (TypeError, ValueError):
        return None
    return start, end


def edge_spans(turn, speaker):
    """Character spans of tolerated edge words, or None if the turn is unusable.

    A turn marked uncertain is still usable when its only doubt is a few words
    the diarizer partly covered at a turn edge: the rule and limits of
    mover_product.edge_words_removed, which the minutes use for evidence.
    Overlap, a speaker change or a missing word position keep it out."""
    if not turn.get("attribution_uncertain"):
        return []
    words = turn.get("words") or []
    rows = {
        str(word.get("source_segment_id") or index): word
        for index, word in enumerate(words)
    }
    ids = list(rows)
    kept = edge_words_removed(ids, rows)
    if not ids or kept == ids:
        return None
    if any(rows[i].get("speaker_id") != speaker for i in kept):
        return None
    spans = [word_span(rows[i]) for i in ids if i not in kept]
    return None if None in spans else spans


def mostly_own(turn):
    """True when most words of an uncertain turn are of the turn's speaker."""
    speaker, words = turn.get("speaker_id"), turn.get("words") or []
    if (
        not speaker
        or turn.get("speaker_state") != "assigned"
        or str(turn.get("segment_id") or "").startswith("import-")
    ):
        return False
    return 2 * sum(word.get("speaker_id") == speaker for word in words) > len(words)


def blocks(turns):
    """Join consecutive turns of one speaker. Uncertain turns break a block."""
    result = []
    for turn in turns:
        speaker = turn.get("speaker_id")
        text = turn.get("text")
        segment = str(turn.get("segment_id") or "")
        eligible = (
            bool(speaker)
            and isinstance(text, str)
            and turn.get("speaker_state") == "assigned"
            and not segment.startswith("import-")
        )
        edges = edge_spans(turn, speaker) if eligible else None
        eligible = eligible and edges is not None
        stripped = text.strip() if isinstance(text, str) else ""
        lead = len(text) - len(text.lstrip()) if isinstance(text, str) else 0
        previous = result[-1] if result else None
        if (
            eligible
            and previous
            and previous["eligible"]
            and previous["speaker_id"] == speaker
        ):
            joined = previous["text"].rstrip()
            offset = len(joined) + 1 - lead
            previous["text"] = joined + " " + stripped
            previous["edges"].extend((s + offset, e + offset) for s, e in edges)
            previous["segment_ids"].append(segment)
            previous["turn_starts"].append((len(joined) + 1, turn.get("start_seconds")))
            if turn.get("end_seconds") is not None:
                previous["end_seconds"] = turn["end_seconds"]
            continue
        result.append(
            {
                "speaker_id": speaker,
                "eligible": eligible,
                "mostly_own": eligible or mostly_own(turn),
                "text": stripped,
                "edges": [(s - lead, e - lead) for s, e in edges or []],
                "segment_ids": [segment],
                "turn_starts": [(0, turn.get("start_seconds"))],
                "start_seconds": turn.get("start_seconds"),
                "end_seconds": turn.get("end_seconds"),
            }
        )
    return result


def time_at(block, position):
    """Start of the turn holding block text position, else the block start."""
    found = block["start_seconds"]
    for offset, seconds in block.get("turn_starts") or []:
        if offset > position:
            break
        if seconds is not None:
            found = seconds
    return found


def on_edge(block, start, end):
    """True when a name or role at block text [start, end) touches an edge word."""
    return any(s < end and e > start for s, e in block["edges"])


def suggestion(name, role, kind, block, start, end, extra_ids=(), confidence=None):
    if not name and not role:
        return None
    quote = quote_around(block["text"], start, end)
    if not quote or quote not in block["text"]:
        return None
    left = block["text"].find(quote, max(0, start - QUOTE_LIMIT))
    return {
        "name": name,
        "role": ROLE_LABELS[role.casefold()] if role else None,
        "kind": kind,
        "confidence": confidence or ("alta" if kind == "autoapresentacao" else "media"),
        "quote": quote,
        "segment_ids": list(dict.fromkeys([*block["segment_ids"], *extra_ids])),
        "start_seconds": time_at(block, left if left >= 0 else start),
    }


def role_later(all_blocks, index):
    """The role that opens one of the speaker's next ROLE_LOOKAHEAD blocks."""
    speaker, seen = all_blocks[index]["speaker_id"], 0
    for later in all_blocks[index + 1 :]:
        if later["speaker_id"] != speaker or not later["eligible"]:
            continue
        seen += 1
        match = ROLE_AT_START.match(later["text"])
        if match:
            if on_edge(later, match.start("role"), match.end("role")):
                return None, None
            return match["role"], later
        if seen >= ROLE_LOOKAHEAD:
            break
    return None, None


def named(all_blocks, index, name, cue_start, end, confidence=None):
    """A name found at block text [end - len(name), end), with a role after it."""
    block = all_blocks[index]
    text = block["text"]
    role, role_end, extra = None, end, ()
    after = ROLE_AFTER_NAME.match(text, end)
    if after:
        role, role_end = after["role"], after.end()
        if on_edge(block, after.start("role"), after.end("role")):
            role = None
    elif DANGLING.match(text, end):
        role, later = role_later(all_blocks, index)
        extra = later["segment_ids"] if later else ()
    if on_edge(block, end - len(name), end):
        name = None
    return suggestion(
        name, role, "autoapresentacao", block, cue_start, role_end, extra, confidence
    )


def introductions(all_blocks, index, lowercase=False):
    block = all_blocks[index]
    text, found = block["text"], []
    for cue in NAME_INTRO.finditer(text):
        name, end = proper_name(text, cue.end())
        if name and folded(name)[0] not in NOT_NAMES:
            found.append(named(all_blocks, index, name, cue.start(), end))
    for cue in SOU_INTRO.finditer(text):
        name, end = proper_name(text, cue.end())
        if name and folded(name)[0] not in NOT_NAMES | SOU_NOT_NAMES:
            found.append(named(all_blocks, index, name, cue.start(), end))
    if mostly_cjk(text):
        found.extend(zh_introductions(block))
    for cue in NICKNAME.finditer(text):
        name, end = person(text, cue.end())
        if name and folded(name)[0] not in NOT_NICKNAMES | NOT_NAMES:
            found.append(named(all_blocks, index, name, cue.start(), end))
    for cue in SPEAKING.finditer(text):
        name, end = proper_name(text, cue.end())
        if name and SPEAKING_AFTER.match(text, end):
            found.append(named(all_blocks, index, name, cue.start(), end))
    if lowercase:
        for cue in LOWER_NAME_CUE.finditer(text):
            name = lowercase_name(cue["name"])
            if name:
                found.append(
                    named(all_blocks, index, name, cue.start(), cue.end("name"), "media")
                )
    plain, where = normalized(text)
    for pattern in (ROLE_INTRO, ROLE_AS, ROLE_SELF):
        for cue in pattern.finditer(plain):
            start, end = original_span(where, cue.start(), cue.end())
            if pattern is ROLE_SELF and not speaks_of_self(text, start, end):
                continue
            role_start, role_end = original_span(where, cue.start("role"), cue.end("role"))
            if on_edge(block, role_start, role_end):
                continue
            found.append(
                suggestion(None, cue["role"], "autoapresentacao", block, start, end)
            )
    return [item for item in found if item]


def folded(name):
    """Name words without case or accents, for comparing two mentions."""
    plain = unicodedata.normalize("NFKD", name)
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return plain.casefold().split()


def same_person(a, b):
    """"Luiz Fabiano" and "Luiz Fabiano Costa" name the same person, and so do
    "Lippi" and "Vitor Lippi": the short form starts or ends the long one, in
    whole words."""
    a, b = folded(a), folded(b)
    short, long = sorted((a, b), key=len)
    return bool(short) and short in (long[: len(short)], long[-len(short) :])


def same_start(a, b):
    """The narrower test for one name on two speakers: there "Leite" and
    "Ricardo Leite" are kept, each for the user to check."""
    a, b = folded(a), folded(b)
    return bool(a and b) and a[: len(b)] == b[: len(a)]


def person_matcher(names):
    """same_person for one meeting, given the names heard in it.

    A surname that fits two different people of the meeting ("Silva" with
    "Ana Silva" and "Pedro Silva") is neither of them. The first name keeps
    joining: the cues of one speaker already say which "Ana" it is."""
    full = {tuple(folded(name)) for name in names}
    full = [name for name in full if len(name) > 1]
    unclear = {}

    def ambiguous(short):
        if short not in unclear:
            fits = [
                name for name in full
                if len(name) > len(short) and short in (name[: len(short)], name[-len(short) :])
            ]
            unclear[short] = any(
                not same_person(" ".join(one), " ".join(other))
                for i, one in enumerate(fits) for other in fits[i + 1 :]
            )
        return unclear[short]

    def match(a, b):
        if not same_person(a, b):
            return False
        a, b = sorted((tuple(folded(a)), tuple(folded(b))), key=len)
        return b[: len(a)] == a or not ambiguous(a)

    return match


def names_heard(all_blocks):
    """The names said after a title anywhere in the meeting."""
    for block in all_blocks:
        for cue in TITLED_NAME.finditer(block["text"] or ""):
            name, _ = person(block["text"], cue.start())
            if name:
                yield name


# Between a call and the speech it calls there may be short replies of
# other speakers ("Pois não, presidenta.", "Boa tarde, deputado.", "Estou
# aqui."), often a piece of the called person that the diarizer gave to
# someone else. For a substantive speech (SUBSTANTIVE_WORDS words, or more
# than SHORT_REPLY_WORDS and SUBSTANTIVE_SECONDS long) they are skipped, and
# the short reply itself gets nothing.
SHORT_REPLY_WORDS = 6
SUBSTANTIVE_WORDS = 8
SUBSTANTIVE_SECONDS = 3


def word_count(text):
    return len(WORD.findall(text or ""))


def short_reply(block):
    return word_count(block["text"]) <= SHORT_REPLY_WORDS


def substantive(block):
    words = word_count(block["text"])
    if words >= SUBSTANTIVE_WORDS:
        return True
    begins, ends = block["start_seconds"], block["end_seconds"]
    return (
        words > SHORT_REPLY_WORDS
        and begins is not None
        and ends is not None
        and ends - begins >= SUBSTANTIVE_SECONDS
    )


# A name in the short block ("inscrito deputado Ildo Rocha", "Estou aqui,
# Vanessa") makes it part of a call, never a reply to skip.
NAMED_IN_REPLY = re.compile(r"(?<=[^\s.!?…])\s+[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]")


def acknowledgement(block):
    """A short reply with no call and no name in it.

    The caller's own short blocks ("Deputado Rogério,") may be skipped while
    looking for the caller; window() then keeps them in the speech."""
    text = block["text"]
    return (
        short_reply(block)
        and not TITLED_NAME.search(text)
        and not NAMED_IN_REPLY.search(text)
        and not handover_names(text)
        and not call_verb_names(text)
    )


def window(all_blocks, index, skip_short=False):
    """The speech of the caller before all_blocks[index], or None.

    all_blocks[index] must be an eligible block. Going back, unreliable blocks
    of nobody or of this speaker are skipped; the first eligible block is the
    caller's. Before it, the caller's speech goes on through their own blocks,
    eligible or not, and unreliable ones of nobody or of this speaker (a short
    "Olá" before the caller's "Boa tarde"), up to another speaker. The
    window ends with the caller's last eligible block. An unreliable block of
    a third speaker after it gives None.

    With skip_short and a substantive block at index, short replies of other
    speakers (eligible or not, without a call of their own) are skipped too;
    "replies" lists the skipped ones that are not the caller's, and the
    caller's own short blocks among them ("Deputado Rogério,") end the window."""
    target = all_blocks[index]["speaker_id"]
    skip = skip_short and substantive(all_blocks[index])
    position, skipped = index - 1, []
    while position >= 0:
        block = all_blocks[position]
        if not block["eligible"] and block["speaker_id"] in (None, target):
            position -= 1
            continue
        if skip and block["speaker_id"] != target and (not block["eligible"] or short_reply(block)):
            skipped.append(position)
            position -= 1
            continue
        if not block["eligible"]:
            return None
        break
    if position < 0 or all_blocks[position]["speaker_id"] == target:
        return window(all_blocks, index) if skipped else None
    caller, last = all_blocks[position]["speaker_id"], position
    replies = [i for i in skipped if all_blocks[i]["speaker_id"] != caller]
    own = [i for i in skipped if all_blocks[i]["speaker_id"] == caller]
    # Only plain acknowledgements of others are skipped; a block of another
    # speaker that is long, or has a name or a call in it, keeps the old window.
    if any(not acknowledgement(all_blocks[i]) for i in replies):
        return window(all_blocks, index)
    if own:
        last = max(own)
    first = position
    while first > 0:
        previous = all_blocks[first - 1]
        if previous["speaker_id"] == caller or (
            previous["speaker_id"] in (None, target) and not previous["eligible"]
        ):
            first -= 1
            continue
        break
    parts, offset = [], 0
    for block in all_blocks[first : last + 1]:
        parts.append((block, offset))
        offset += len(block["text"]) + 1
    ends = [b["end_seconds"] for b in all_blocks[first : last + 1] if b["end_seconds"] is not None]
    return {
        "caller": caller,
        "parts": parts,
        "text": " ".join(block["text"] for block, _ in parts),
        "end_seconds": max(ends) if ends else all_blocks[last]["start_seconds"],
        "first": first,
        "replies": replies or [],
    }


def trusted(win, start, end):
    """The caller's eligible block holding text [start, end) off its edges."""
    for block, offset in win["parts"]:
        if offset <= start and end <= offset + len(block["text"]):
            if (
                block["eligible"]
                and block["speaker_id"] == win["caller"]
                and not on_edge(block, start - offset, end - offset)
            ):
                return block
            return None
    return None


def closes_speech(text, end):
    """True when the call at text[:end] ends the caller's speech."""
    tail = text[end:].strip()
    if len(tail) <= HANDOVER_TAIL:
        return True
    pieces = [piece.strip() for piece in re.split(r"[.!?,;…]+", tail)]
    return all(not piece or COURTESY.fullmatch(piece) for piece in pieces)


def person(text, start, *, leading_blocked_ok=False):
    """A name at text[start:] after optional titles, or (None, start)."""
    start = TITLES.match(text, start).end()
    name, end = proper_name(
        text, start, leading_blocked_ok=leading_blocked_ok, capitals=NAME_CAPITALS
    )
    if not name or folded(name)[0] in NOT_PEOPLE or AND_NAME.match(text, end):
        return None, start
    return name, end


def handover_names(text):
    """(name, cue start, name end) for every handover call in text."""
    found = []
    for cue in PASS_CUE.finditer(text):
        limit = cue.end() + HANDOVER_GAP
        stop = re.search(r"[.!?]", text[cue.end() :])
        if stop:
            limit = min(limit, cue.end() + stop.start())
        for to in PASS_TO.finditer(text, cue.end()):
            if to.start() > limit:
                break
            name, end = person(text, to.end())
            if name:
                found.append((name, cue.start(), end))
                break
    for cue in HANDOVER_BEFORE.finditer(text):
        name, end = person(text, cue.end())
        if name:
            found.append((name, cue.start(), end))
    for cue in INFORMAL_CALL.finditer(text):
        name, end = person(text, cue.end())
        if name:
            found.append((name, cue.start(), end))
    for cue in CONVIDO.finditer(text):
        name, end = person(text, cue.end())
        if name and CONVIDO_AFTER.match(text, end):
            found.append((name, cue.start(), end))
    for cue in HANDOVER_AFTER.finditer(text):
        match = NAME_BEFORE.search(text[: cue.start()])
        if not match:
            continue
        name, end = person(text, match.start(), leading_blocked_ok=True)
        if name:
            found.append((name, match.start(), cue.end()))
    return single_calls(text, found)


def call_verb_names(text):
    """(name, cue start, name end) for the chair's calls ("chamo o deputado X")."""
    found = []
    for cue in CALL_VERB.finditer(text):
        name, end = person(text, cue.end())
        if name and folded(name)[0] not in NOT_CALLERS | NOT_NAMES:
            found.append((name, cue.start(), end))
    return single_calls(text, found)


def single_calls(text, found):
    """Calls of one person only, without a self-correction after the name
    and without the person being absent or swapped."""
    kept = []
    for name, start, end in found:
        second = SECOND_NAME.match(text, end)
        if second and person(text, second.end())[0]:
            continue
        if SELF_CORRECTION.match(text, end) or ABSENT_AFTER.match(text, end):
            continue
        name_start = text.rfind(name, start, end)
        if SWAP_BEFORE.search(text[max(0, name_start - 60) : max(0, name_start)]):
            continue
        kept.append((name, start, end))
    return kept


def without_origin(name):
    """"Maria do Rosário do Rio Grande" -> "Maria do Rosário"; else the name."""
    words = name.split()
    for index, word in enumerate(words):
        if word.casefold() not in PARTICLES - {"e"} or index < 2:
            continue
        rest = folded(" ".join(words[index + 1 :]))
        if not rest:
            continue
        if any(folded(state)[: len(rest)] == rest for state in STATES):
            kept = words[:index]
            if sum(w.casefold() not in PARTICLES for w in kept) >= 2:
                return " ".join(kept)
    return name


def window_suggestion(name, kind, win, start, end):
    text = win["text"]
    quote = quote_around(text, start, end)
    if not quote:
        return None
    left = text.find(quote, max(0, start - QUOTE_LIMIT))
    ids, begins = [], None
    for block, offset in win["parts"]:
        if offset < left + len(quote) and left < offset + len(block["text"]):
            ids.extend(block["segment_ids"])
            if begins is None and offset + len(block["text"]) > left:
                begins = time_at(block, max(0, left - offset))
    return {
        "name": name,
        "role": None,
        "kind": kind,
        "confidence": "media",
        "quote": quote,
        "segment_ids": list(dict.fromkeys(ids)),
        "start_seconds": begins,
    }


# Sentence ends, not the dot of "Sr." or "Dra.".
SENTENCE_END = re.compile(
    r"(?<!\bSr\.)(?<!\bSra\.)(?<!\bDr\.)(?<!\bDra\.)(?<!\bProf\.)(?<!\bProfa\.)"
    r"(?<!\bExmo\.)(?<!\bExma\.)(?<!\bExa\.)(?<!\bSa\.)(?<!\bSrs\.)(?<=[.!?…;])\s+"
)


STAND_IN = re.compile(
    r"(?i:substitu(?:í|i)\w*|no lugar d[eoa]|em nome d[oa] deputad[oa]|representando o deputado"
    r"|representando a deputada|permutei|permutou)"
)


def renewed(win, name, end):
    """True when the caller ends with a short vocative of the same person
    after the call ("Chamo o deputado Rogério Correia. [...] Deputado
    Rogério,"): the call is renewed at the end of the speech."""
    text = win["text"]
    tail = text[end:].rstrip()
    if not tail:
        return False
    piece = SENTENCE_END.split(tail)[-1]
    piece_start = len(text[: end + len(tail)]) - len(piece)
    core = piece.rstrip(" ,.!?…;:")
    if not core or word_count(core) > 4:
        return False
    found, found_end = person(core, 0)
    if not found or found_end != len(core) or not same_person(found, name.split()[0]):
        return False
    return any(
        block["speaker_id"] == win["caller"] and offset <= piece_start < offset + len(block["text"]) + 1
        for block, offset in win["parts"]
    )


def passed_on(all_blocks, index):
    """True when this block is a short acknowledgement ("Pois não,
    presidenta.") and a substantive speech of another speaker starts within
    HANDOVER_SECONDS after it: a short reply is never the one called."""
    block = all_blocks[index]
    if not acknowledgement(block) or block["end_seconds"] is None:
        return False
    for other in all_blocks[index + 1 : index + 8]:
        if other["start_seconds"] is not None and (
            other["start_seconds"] - block["end_seconds"] > HANDOVER_SECONDS
        ):
            return False
        if other["eligible"] and other["speaker_id"] != block["speaker_id"] and substantive(other):
            return True
    return False


def handovers(all_blocks, index):
    """Names the previous speaker gave this eligible block's speaker."""
    if passed_on(all_blocks, index):
        return []
    win = window(all_blocks, index, skip_short=True)
    block = all_blocks[index]
    begins = block["start_seconds"]
    if (
        not win
        or win["end_seconds"] is None
        or begins is None
        or not 0 <= begins - win["end_seconds"] <= HANDOVER_SECONDS
    ):
        return []
    # "O Deputado Guilherme pediu para substituí-lo": someone else speaks
    # in the called person's place.
    if STAND_IN.search(block["text"][:ADDRESS_OPENING]):
        return []
    addressed = bool(ADDRESS.search(block["text"][:ADDRESS_OPENING]))
    # Past a short reply of someone else, the speech must open addressing
    # the chair or the room ("Presidenta, eu quero tratar...").
    if win["replies"] and not addressed:
        return []
    text, items = win["text"], []
    chinese = mostly_cjk(text)
    calls = handover_names(text) + (zh_handover_names(text) if chinese else [])
    if addressed:
        calls += call_verb_names(text)
    for name, start, end in calls:
        name_start = text.rindex(name, start, end)
        if not trusted(win, name_start, name_start + len(name)):
            continue
        if chinese and len(text[end:].strip()) > ZH_TAIL:
            continue
        name_end = max(end, name_start + len(name))
        if not closes_speech(text, name_end) and not renewed(win, name, name_end):
            continue
        item = window_suggestion(without_origin(name), "passagem", win, start, end)
        if item and win["replies"]:
            item["skipped_reply_speakers"] = sorted(
                {all_blocks[i]["speaker_id"] for i in win["replies"]}
            )
        items.append(item)
    return [item for item in items if item]


THANKS_ADDRESSEE_OPENING = 60


def thanks(all_blocks, index):
    """(previous speaker, suggestion) when this block opens thanking them by name."""
    block = all_blocks[index]
    position = index - 1
    others = set()
    while position >= 0 and not all_blocks[position]["eligible"]:
        others.add(all_blocks[position]["speaker_id"])
        position -= 1
    # Unreliable turns in between may be nobody's, the thanker's or the
    # previous speaker's; one of a third speaker makes the thanks unclear.
    if position >= 0 and others - {None, block["speaker_id"], all_blocks[position]["speaker_id"]}:
        return None, None
    if position < 0:
        return None, None
    previous = all_blocks[position]
    if previous["speaker_id"] == block["speaker_id"]:
        return None, None
    ended, begins = previous["end_seconds"], block["start_seconds"]
    if ended is None or begins is None or not 0 <= begins - ended <= HANDOVER_SECONDS:
        return None, None
    cue = THANKS.match(block["text"])
    name = None
    if cue:
        cue_start = cue.start()
        name, end = person(block["text"], cue.end())
    if not name and mostly_cjk(block["text"]):
        zh = zh_thanks_name(block["text"])
        if zh:
            name, cue_start, end = zh
    if not name:
        return None, None
    start = block["text"].rindex(name, 0, end)
    if on_edge(block, start, start + len(name)):
        return None, None
    # The previous speaker opened talking to that name ("Deputado Aureo,
    # nós estamos..."): the thanks goes to the one asked, not to them.
    opening = folded(re.sub(r"[^\w\s]", " ", previous["text"][:THANKS_ADDRESSEE_OPENING]))
    if folded(name)[0] in opening:
        return None, None
    win = {"text": block["text"], "parts": [(block, 0)]}
    return previous["speaker_id"], window_suggestion(name, "agradecimento", win, cue_start, end)


def roll_call(all_blocks, index):
    """The roll-call suggestion for this eligible block's speaker, or None."""
    block = all_blocks[index]
    first = re.split(r"(?<=[.!?…])\s+", block["text"].strip(), maxsplit=1)[0]
    if not PRESENCE.fullmatch(first.rstrip(".!…").strip()):
        return None
    if block["edges"]:
        return None
    win = window(all_blocks, index)
    begins = block["start_seconds"]
    if (
        not win
        or win["end_seconds"] is None
        or begins is None
        or not 0 <= begins - win["end_seconds"] <= ROLL_CALL_SECONDS
    ):
        return None
    text = win["text"].rstrip()
    cue = ROLL_CALL.search(text)
    if not cue:
        return None
    name, end = person(text, cue.start("call"))
    if not name or end != cue.end("call") or folded(name)[0] in NOT_NAMES:
        return None
    name_start = text.rindex(name, cue.start("call"), end)
    if not trusted(win, name_start, name_start + len(name)):
        return None
    return window_suggestion(name, "chamada", win, cue.start("call"), end)


def identifications(block, lowercase=False):
    """Names the speaker gives themself at the start of their speech on a call."""
    text = block["text"]
    lead = CALL_LEAD.match(text).end()
    if lead > CALL_OPENING:
        return []
    found = []
    cue = CALL_BEFORE.match(text, lead)
    if cue:
        word = cue.group().casefold()
        key = "aqui é" if word.startswith("aqui é") else "it's" if word.startswith("it") else "quem fala é"
        name, end = person(text, cue.end())
        if name and CALL_AFTER[key].match(text, end):
            found.append((name, cue.start(), end))
        elif lowercase and key == "quem fala é":
            low = LOWER_CALL.match(text, lead)
            name = low and lowercase_name(low["name"])
            if name:
                found.append((name, low.start(), low.end("name")))
    else:
        name, end = person(text, lead)
        if name and NAME_FIRST_AFTER.match(text, end):
            found.append((name, lead, end))
    items = []
    for name, start, end in found:
        if folded(name)[0] in NOT_CALLERS | NOT_NAMES:
            continue
        if on_edge(block, end - len(name), end):
            continue
        items.append(suggestion(name, None, "identificacao", block, start, end, confidence="media"))
    return [item for item in items if item]


def references(block):
    """[(name, quote)] for people this speaker talks about in the third person."""
    text, found = block["text"], []
    for before, after in REFERENCES:
        for cue in before.finditer(text):
            name, end = person(text, cue.end())
            if name and name.endswith(("'s", "’s")):
                name, end = name[:-2], end - 2
            if not name or (after and not after.match(text, end)):
                continue
            found.append((name, quote_around(text, cue.start(), end)))
    if mostly_cjk(text):
        found.extend(zh_references(text))
    return found


def greeted(text, *, before=None, cue_pattern=GREETING):
    """[(name, greeting start, name end)] for greetings to one person in text,
    starting before the position given."""
    found = []
    for cue in cue_pattern.finditer(text):
        if before is not None and cue.start() >= before:
            break
        start = EPITHETS.match(text, cue.end()).end()
        name, end = person(text, start)
        if name and folded(name)[0] not in GREETED_GROUPS:
            found.append((name, cue.start(), end))
    if cue_pattern is GREETING:
        found.extend(greeted_first(text, before))
        found.sort(key=lambda item: item[1])
    return found


# The name before the greeting: "Marcelo, tudo bem? Bom dia.", "Sandra, muito
# bem-vinda aqui. Bom dia.", "Fabrício, bom dia". The name starts a sentence
# or a clause.
NAME_FIRST_GREETING = re.compile(
    r"\s*,\s*(?:(?i:tudo bem|como vai|(?:muito\s+)?bem[- ]vind[oa]s?(?:\s+aqui)?)\s*[?.!,]\s*)?"
    r"(?i:boa tarde|bom dia|boa noite|good morning|good afternoon|good evening)(?![\w'’])"
)
CLAUSE_START = re.compile(r"(?:^|(?<=[.!?…,;])\s*)(?=[A-ZÀ-ÖØ-Þ])")


def greeted_first(text, before=None):
    found = []
    for start in CLAUSE_START.finditer(text):
        if before is not None and start.end() >= before:
            break
        name, end = person(text, start.end())
        if not name or folded(name)[0] in GREETED_GROUPS | NOT_NAMES | NOT_CALLERS:
            continue
        greeting = NAME_FIRST_GREETING.match(text, end)
        if greeting:
            found.append((name, start.end(), greeting.end()))
    return found


def one_person(found):
    """The single person greeted in found, or None for nobody or two people."""
    if not found:
        return None
    first = found[0]
    if any(not same_person(first[0], other[0]) for other in found[1:]):
        return None
    return max(found, key=lambda item: len(item[0]))


def greetings(all_blocks, index, cue_pattern=GREETING, kind="cumprimento"):
    """[(speaker, suggestion), ...] from a crossed greeting (or farewell) exchange.

    The previous speaker A closes their speech greeting X, and this eligible
    block of B opens greeting Y: B may be X and A may be Y."""
    block = all_blocks[index]
    win = window(all_blocks, index)
    begins = block["start_seconds"]
    if (
        not win
        or win["end_seconds"] is None
        or begins is None
        or not 0 <= begins - win["end_seconds"] <= HANDOVER_SECONDS
    ):
        return []
    reply = one_person(greeted(block["text"], before=GREETING_OPENING, cue_pattern=cue_pattern))
    if not reply:
        return []
    name_y, start_y, end_y = reply
    name_start = block["text"].rindex(name_y, start_y, end_y)
    if on_edge(block, name_start, name_start + len(name_y)):
        return []
    # "Bom dia, deputada Carmen, …, deputado Roberto, que preside": B greets
    # more than one person, so Y says nothing about A. B may still be X.
    sentence = re.split(r"[.!?…]", block["text"][end_y:], maxsplit=1)[0]
    several = bool(TITLED_NAME.search(sentence))
    text = win["text"]
    calls = [
        (name, start, end)
        for name, start, end in greeted(text, cue_pattern=cue_pattern)
        if closes_speech(text, end)
    ]
    call = one_person(calls)
    if not call:
        return []
    name_x, start_x, end_x = call
    name_start = text.rindex(name_x, start_x, end_x)
    if not trusted(win, name_start, name_start + len(name_x)):
        return []
    if same_person(name_x, name_y):
        return []
    own = {"text": block["text"], "parts": [(block, 0)]}
    items = [(block["speaker_id"], window_suggestion(name_x, kind, win, start_x, end_x))]
    if not several:
        items.append((win["caller"], window_suggestion(name_y, kind, own, start_y, end_y)))
    return [(speaker, item) for speaker, item in items if item]


def greeting_names(items, others, match=same_person):
    """Greeting suggestions of one speaker against their other names.

    Returns (kept, clash). A name another cue already gives wins; a different
    one drops the greeting and comes back as a conflict, as do two greetings
    with different names."""
    if not items:
        return [], None
    names = [item["name"] for item in others if item["name"]]
    for item in items:
        names_off = [n for n in names if not match(n, item["name"])]
        if names_off:
            return [], " / ".join(sorted({max(names_off, key=len), item["name"]}))
    if names:
        return [], None
    first = items[0]
    off = [i["name"] for i in items if not match(i["name"], first["name"])]
    if off:
        return [], " / ".join(sorted({first["name"], *off}))
    return [max(items, key=lambda item: len(item["name"]))], None


def floor_names(items, match=same_person):
    """Combine handover and thanks suggestions of one speaker.

    The same person in a handover and a thanks gives one high-confidence
    suggestion with the longest form of the name. Two different people give
    nothing, and the names come back as a conflict."""
    if not items:
        return [], None
    groups = []
    for item in items:
        for group in groups:
            if any(match(item["name"], other["name"]) for other in group):
                group.append(item)
                break
        else:
            groups.append([item])
    if len(groups) > 1:
        names = sorted({max((i["name"] for i in group), key=len) for group in groups})
        return [], " / ".join(names)
    (group,) = groups
    kinds = {item["kind"] for item in group}
    best = next(
        (i for kind in ("passagem", "chamada") for i in group if i["kind"] == kind), group[0]
    )
    combined = dict(best)
    if any(item["confidence"] == "alta" for item in group):
        combined["confidence"] = "alta"
    combined["name"] = max((i["name"] for i in group), key=len)
    combined["segment_ids"] = list(dict.fromkeys(x for i in group for x in i["segment_ids"]))
    if {"passagem", "agradecimento"} <= kinds:
        combined["confidence"] = "alta"
        confirmation = next(i for i in group if i["kind"] == "agradecimento")
        combined["confirmation_quote"] = confirmation["quote"]
    return [combined], None


def deduplicated(items, match=same_person):
    items = sorted(
        items, key=lambda item: (item["kind"] != "autoapresentacao", item["start_seconds"] or 0)
    )
    kept, seen = [], set()
    for item in items:
        key = (item["name"], item["role"])
        if key in seen or (item["name"] is None and item["role"] is None):
            continue
        if item["role"] is None and any(
            other["name"] and match(other["name"], item["name"]) for other in kept
        ):
            continue
        seen.add(key)
        kept.append(item)
    names_with_role = {item["name"] for item in kept if item["name"] and item["role"]}
    roles_with_name = {item["role"] for item in kept if item["name"] and item["role"]}
    return [
        item
        for item in kept
        if not (item["role"] is None and item["name"] in names_with_role)
        and not (item["name"] is None and item["role"] in roles_with_name)
    ]

# ---------------------------------------------------------------------------
# Chinese. No spaces and no capitals: a name is a common surname, then one or
# two given characters up to a stop, a particle or the end ("我是王磊。");
# a surname and a title as one name ("王老师", "李总"); or 小/老 and a
# surname ("小王"). Only blocks whose text is mostly CJK use these rules.

ZH_SURNAMES_2 = ("欧阳", "司马", "诸葛", "上官", "歐陽", "司馬", "諸葛")
ZH_SURNAMES = set(
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡"
    "余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯"
    "龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
    "張劉陳楊黃趙吳孫馬鄭謝許韓馮鄧蕭葉蘇呂盧鍾譚陸範賈韋鄒閆龍賀顧龔萬錢嚴湯羅"
)
ZH_TITLES = (
    "老师", "经理", "主任", "博士", "教授", "院长", "书记", "局长", "处长", "部长", "主席",
    "老師", "經理", "書記", "處長", "總", "总", "工",
)
ZH_STOPS = set("，。！？、,.!?；;：:…“”\"'（）() \t\n") | set("的了呢吧啊呀哈嘛")
# Characters that never are part of a given name right after a surname.
ZH_NOT_GIVEN = set(
    "是在说們们个個一不这這那就也都和跟要会會能有我你他她它来來去到给給对對把被让讓叫姓"
    "说說的了呢吧啊呀哈嘛个么麼吗嗎还還很太再又才"
)
ZH_PARTICLE_AFTER_NAME = set("的了呢吧啊呀哈嘛")
ZH_FALSE_STARTS = (
    "说", "說", "觉得", "覺得", "不是", "在", "想", "这样", "這樣", "一个", "一個", "从", "從",
    "因为", "因為", "真", "要", "那个", "那個", "这个", "這個", "做", "负责", "負責",
)
# Surname + given characters that are everyday words, not names: "方案",
# "高兴", "周末". A candidate equal to one of these, or starting with one
# ("方法论"), is not a name.
ZH_COMMON_WORDS = set(
    "方案 方面 方法 方向 方便 方式 方针 方才 方圆 方位 方言 方形 方块 方程 方格 "
    "高兴 高度 高级 高校 高效 高速 高手 高层 高峰 高中 高温 高考 高端 高价 "
    "王国 王者 王牌 金额 金融 金钱 金子 金牌 周期 周末 周围 周到 周边 周年 周一 周二 周三 "
    "周四 周五 周六 周日 万一 万元 万能 万岁 张开 张贴 张口 李子 黄金 黄色 黄瓜 白色 白天 白板 "
    "白菜 白白 江湖 江南 石头 石油 毛病 毛巾 马上 马路 马虎 程序 程度 林业 罗列 钱包 段落 "
    "任务 任何 任意 史上 余额 余下 叶子 钟头 钟表 陆续 陆地 范围 夏天 夏季 付款 付出 熊猫 "
    "雷达 龙头 陶瓷 黎明 贺卡 顾客 顾问 严格 严重 武器 莫名 向前 向上 向下 向后 曾经 田地 "
    "董事 于是 何时 何况 郑重 谢谢 许多 许可 陈述 陈列 孙子 胡说 朱红 常常 宋体 唐突 "
    "方塊 高層 高峰 王國 金額 金錢 週期 週末 周圍 萬一 萬元 張開 張貼 黃金 黃色 白板 "
    "毛巾 馬上 馬路 程序 錢包 任務 鐘頭 鐘錶 陸續 範圍 顧客 顧問 嚴格 嚴重 謝謝 許多 陳述 "
    "孫子 董事 段落".split()
)
# The ASR often leaves no stop after a name: "\u5927\u5bb6\u597d\u6211\u53eb\u5468\u5b50\u6db5\u6765\u81ea\u6df1\u5733". After
# \u6211\u53eb/\u6211\u662f/\u672c\u4eba, the name may also end where one of these words starts.
ZH_INTRO_FOLLOWERS = (
    "\u6765\u81ea", "\u4f86\u81ea", "\u4ece", "\u5f9e", "\u5728", "\u662f", "\u8d1f\u8d23", "\u8ca0\u8cac", "\u4eca\u5929", "\u5927\u5bb6", "\u7684", "\u548c", "\u8ddf",
    "\u6211", "\u73b0\u5728", "\u73fe\u5728", "\u8fd9\u8fb9", "\u9019\u908a", "\u90a3", "\u4e3b\u8981",
)
CJK = re.compile(r"[\u3400-\u9fff]")
LATIN = re.compile(r"[A-Za-zÀ-ÿ]")

# Closed list of roles in Chinese, longest first.
ZH_ROLES = (
    ("工业设计师", "Designer industrial"), ("工業設計師", "Designer industrial"),
    ("工业设计", "Designer industrial"), ("工業設計", "Designer industrial"),
    ("项目经理", "Gerente de projeto"), ("項目經理", "Gerente de projeto"),
    ("产品经理", "Gerente de produto"), ("產品經理", "Gerente de produto"),
    ("设计师", "Designer"), ("設計師", "Designer"),
    ("主持人", "Moderador(a)"),
    ("市场", "Marketing"), ("市場", "Marketing"), ("营销", "Marketing"), ("營銷", "Marketing"),
    ("主席", "Presidente"), ("秘书", "Secretário(a)"), ("秘書", "Secretário(a)"),
)
ROLE_LABELS.update({role: label for role, label in ZH_ROLES})
ZH_ROLE = (
    "(?P<role>" + "|".join(re.escape(role) for role, _ in ZH_ROLES) + ")"
    "(?![部组組司中团團处處科])"
)
ZH_ROLE_INTROS = (
    re.compile(r"我是(?:这次的|這次的|本次的|今天的)?" + ZH_ROLE),
    re.compile(r"我(?:主要)?(?:负责|負責)" + ZH_ROLE + r"(?:的|这块|這塊|方面|工作)"),
)
# Z1: 我是X / 我叫X / 大家好，我是X / 本人X.
ZH_NAME_INTRO = re.compile(r"(?:我是|我叫|本人)")
# Z2: 我姓X / 免贵姓X: only the surname.
ZH_SURNAME_INTRO = re.compile(r"(?:免贵姓|免貴姓|我姓)")
# Before 我是/我叫/本人 in its clause there may be only greetings and
# fillers ("大家好，我是王磊", "喂，我是…"), never other words.
ZH_INTRO_LEAD = re.compile(
    r"(?:大家好|大家|各位好|各位|你们好|你們好|你好|您好|嗯|呃|啊|哦|喂|那|好的|好|OK|ok"
    r"|[，,。！？!?；;：:、\s])*"
)
ZH_CLAUSE_STOPS = set("，,。！？!?；;：: \t\n")  # joined parts are split by spaces
ZH_SENTENCE_STOPS = set("。！？!?；;\n")
# Z7: on a call, at the start: 喂，我是X / 我是X部的Y.
ZH_CALL_LEAD = re.compile(r"(?:[嗯呃啊哦喂]+[，,。!！\s]*)*")
ZH_DEPARTMENT = re.compile(r"我是(?P<unit>[\u3400-\u9fff]{1,8}?)(?:部|组|組|公司|中心|团队|團隊|处|處|科)的")
# Words that never are part of a department name ("我是说来自公司的…").
ZH_NOT_UNIT = ("说", "說", "来自", "來自", "从", "從", "在", "觉得", "覺得", "想", "是", "不", "我")
# Z4: handover at the end of the caller's speech.
ZH_HANDOVER_BEFORE = re.compile(r"(?:下面有请|下面有請|有请|有請|该你了[，,]?|該你了[，,]?|请|請)")
ZH_HANDOVER_AFTER_REQUEST = re.compile(r"(?:发言|發言|来讲一下|來講一下|讲一下|講一下|说一下|說一下|来说一下|來說一下|来说|來說)")
ZH_REQUEST_WORDS = ("发言", "發言", "来讲", "來講", "讲一下", "講一下", "说一下", "說一下", "来说", "來說")
ZH_HANDOVER_AFTER_NAME = re.compile(r"[，,]?\s*你(?:来|來)?(?:说|說|讲|講)(?:一下|吧)?")
ZH_TAIL = 40
# Z5: thanks at the start of the next speech.
ZH_THANKS = re.compile(r"(?:(?:好的?|嗯|那|OK|ok)[，,。\s]*)?(?:谢谢|謝謝|感谢|感謝)")
# Z8: the speaker talks about X in the third person.
ZH_REFERENCES = (
    (re.compile(r"(?:刚才|剛才)"), re.compile(r"(?:说|說|讲|講|提到)"), ("说", "說", "讲", "講", "提到")),
    (re.compile(r"我同意"), re.compile(r"的(?:观点|觀點|看法|意见|意見)"), ()),
    (re.compile(r"正如"), re.compile(r"所(?:说|說)"), ("所说", "所說")),
    (re.compile(r"像"), re.compile(r"(?:说|說)的"), ("说的", "說的")),
)


def mostly_cjk(text):
    """True when CJK characters outnumber Latin letters in text."""
    cjk = len(CJK.findall(text))
    return cjk > 0 and cjk > len(LATIN.findall(text))


def zh_stop_at(text, position, followers=()):
    return (
        position >= len(text)
        or text[position] in ZH_STOPS
        or not CJK.match(text[position])
        or text.startswith(tuple(followers), position)
    )


def zh_name(text, start, followers=()):
    """(name, end) for a Chinese name at text[start:], or (None, start)."""
    if text.startswith(("小", "老"), start) and start + 1 < len(text):
        surname = text[start + 1]
        if surname in ZH_SURNAMES and zh_stop_at(text, start + 2, followers):
            return text[start : start + 2], start + 2
    surname = next((s for s in ZH_SURNAMES_2 if text.startswith(s, start)), None)
    if surname is None and start < len(text) and text[start] in ZH_SURNAMES:
        surname = text[start]
    if surname is None or text.startswith(tuple(ZH_COMMON_WORDS), start):
        return None, start
    after = start + len(surname)
    for title in sorted(ZH_TITLES, key=len, reverse=True):
        if text.startswith(title, after) and zh_stop_at(text, after + len(title), followers):
            return text[start : after + len(title)], after + len(title)
    for size in (2, 1):
        given = text[after : after + size]
        if (
            len(given) == size
            and all(CJK.match(c) and c not in ZH_NOT_GIVEN for c in given)
            and zh_stop_at(text, after + size, followers)
        ):
            return text[start : after + size], after + size
    return None, start


def zh_span(text, position, stops):
    """[start, end) of the clause or sentence of text around position."""
    start = position
    while start > 0 and text[start - 1] not in stops:
        start -= 1
    end = position
    while end < len(text) and text[end] not in stops:
        end += 1
    return start, end


def zh_blocked_sentences(text):
    """Sentences where 我是 opens a false start ("我是说…"): no introduction there."""
    return [
        zh_span(text, cue.start(), ZH_SENTENCE_STOPS)
        for cue in re.finditer("我是", text)
        if text[cue.end():].startswith(ZH_FALSE_STARTS)
    ]


def zh_introductions(block):
    """Z1, Z2, Z3 and Z7 in a mostly Chinese block."""
    text, found = block["text"], []
    lead = ZH_CALL_LEAD.match(text).end()
    call = text[:lead].strip().startswith("喂")
    blocked = zh_blocked_sentences(text)

    def in_blocked(position):
        return any(start <= position < end for start, end in blocked)

    for cue in ZH_NAME_INTRO.finditer(text):
        if in_blocked(cue.start()):
            continue
        clause_start, _ = zh_span(text, cue.start(), ZH_CLAUSE_STOPS)
        if ZH_INTRO_LEAD.fullmatch(text, clause_start, cue.start()) is None:
            continue
        after = text[cue.end():]
        if LATIN.match(after[:1] or " "):
            name, end = proper_name(text, cue.end(), capitals=NAME_CAPITALS)
        else:
            name, end = zh_name(text, cue.end(), ZH_INTRO_FOLLOWERS)
        if not name:
            continue
        if call and cue.start() <= lead + 2:
            found.append(suggestion(name, None, "identificacao", block, cue.start(), end, confidence="media"))
        else:
            found.append(named_zh(block, name, cue.start(), end, "autoapresentacao", "alta"))
    department = ZH_DEPARTMENT.match(text, lead)
    if department and not in_blocked(department.start()) and not any(
        word in department["unit"] for word in ZH_NOT_UNIT
    ):
        name, end = zh_name(text, department.end())
        if name:
            found.append(named_zh(block, name, department.start(), end, "identificacao", "media"))
    for cue in ZH_SURNAME_INTRO.finditer(text):
        if in_blocked(cue.start()):
            continue
        position = cue.end()
        surname = next((s for s in ZH_SURNAMES_2 if text.startswith(s, position)), None)
        if surname is None and position < len(text) and text[position] in ZH_SURNAMES:
            surname = text[position]
        if surname and zh_stop_at(text, position + len(surname)) or (
            surname and text[position + len(surname) : position + len(surname) + 1] in ("名", "叫")
        ):
            item = named_zh(block, surname, cue.start(), position + len(surname), "autoapresentacao", "media")
            if item:
                item["surname_only"] = True
            found.append(item)
    for cue in (cue for pattern in ZH_ROLE_INTROS for cue in pattern.finditer(text)):
        if in_blocked(cue.start()) or on_edge(block, cue.start("role"), cue.end("role")):
            continue
        found.append(suggestion(None, cue["role"], "autoapresentacao", block, cue.start(), cue.end()))
    return [item for item in found if item]


def named_zh(block, name, start, end, kind, confidence):
    if on_edge(block, end - len(name), end):
        return None
    return suggestion(name, None, kind, block, start, end, confidence=confidence)


def zh_handover_names(text):
    """(name, cue start, name end) for Chinese handover calls in text."""
    found = []
    for cue in ZH_HANDOVER_BEFORE.finditer(text):
        name, end = zh_name(text, cue.end(), ZH_REQUEST_WORDS)
        if not name:
            continue
        if cue.group().startswith(("请", "請")) and not ZH_HANDOVER_AFTER_REQUEST.match(text, end):
            continue
        found.append((name, cue.start(), end))
    for match in re.finditer(r"(?:^|(?<=[，,。！？!?\s]))", text):
        name, end = zh_name(text, match.end(), ("你",))
        if name and ZH_HANDOVER_AFTER_NAME.match(text, end):
            found.append((name, match.end(), ZH_HANDOVER_AFTER_NAME.match(text, end).end()))
    return found


def zh_thanks_name(text):
    """(name, cue start, name end) when text opens thanking someone by name."""
    cue = ZH_THANKS.match(text)
    if not cue:
        return None
    name, end = zh_name(text, cue.end())
    if not name:
        return None
    return name, cue.start(), end


def zh_references(text):
    found = []
    for before, after, followers in ZH_REFERENCES:
        for cue in before.finditer(text):
            name, end = zh_name(text, cue.end(), followers)
            if name and after.match(text, end):
                found.append((name, quote_around(text, cue.start(), end)))
    return found

# ---------------------------------------------------------------------------
# Questions with a vocative: "Renata, você concorda?" or "…, Renata?" closing
# a speech, and the next speaker answers within QUESTION_SECONDS starting
# with an answer word. Low confidence: shown only when the same name goes to
# the same speaker QUESTION_MANY times, or when it confirms another cue.

QUESTION_SECONDS = 10
QUESTION_MANY = 2
SENTENCES = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÀ-ÖØ-Þ¿¡])")
VOCATIVE_LEAD = re.compile(r"(?:(?i:e|então|bom|ok|and|so)[,]?\s+)?")
VOCATIVE_TAIL = re.compile(r",\s*(?:" + TITLE + r"\s+)*(?=[A-ZÀ-ÖØ-Þ][^,?]*\?\s*$)")
ANSWER = re.compile(
    r"\s*(?i:sim|não|nao|concordo|então|olha|acho que|é|bom|yes|no|i think|well|sure|so)(?![\w'’])"
)


def vocative(text):
    """The one person a question closing text is addressed to, or None."""
    text = text.rstrip()
    if not text.endswith("?"):
        return None
    sentence = SENTENCES.split(text)[-1]
    offset = len(text) - len(sentence)
    found = []
    lead = VOCATIVE_LEAD.match(sentence).end()
    name, end = person(sentence, lead)
    if name and re.match(r"\s*,", sentence[end:]):
        found.append((name, offset + lead, offset + end))
    for cue in VOCATIVE_TAIL.finditer(sentence):
        name, end = person(sentence, cue.end())
        if name and re.fullmatch(r"\s*\?\s*", sentence[end:]):
            found.append((name, offset + cue.start(), offset + end))
    return one_person(found)


def question(all_blocks, index):
    """The vocative-question suggestion for this eligible block's speaker."""
    block = all_blocks[index]
    if not ANSWER.match(block["text"]) or mostly_cjk(block["text"]):
        return None
    win = window(all_blocks, index)
    begins = block["start_seconds"]
    if (
        not win
        or win["end_seconds"] is None
        or begins is None
        or not 0 <= begins - win["end_seconds"] <= QUESTION_SECONDS
    ):
        return None
    found = vocative(win["text"])
    if not found:
        return None
    name, start, end = found
    if folded(name)[0] in NOT_NAMES:
        return None
    name_start = win["text"].rindex(name, start, end)
    if not trusted(win, name_start, name_start + len(name)):
        return None
    item = window_suggestion(name, "pergunta", win, start, end)
    if item:
        item["confidence"] = "baixa"
    return item


def questions_into(found, asked, match=same_person):
    """Add repeated vocative questions; let one confirm another cue."""
    for speaker, items in asked.items():
        groups = []
        for item in items:
            for group in groups:
                if match(group[0]["name"], item["name"]):
                    group.append(item)
                    break
            else:
                groups.append([item])
        own = found.setdefault(speaker, [])
        for group in groups:
            same = [i for i in own if i["name"] and match(i["name"], group[0]["name"])]
            if same:
                for other in same:
                    if other["confidence"] == "media":
                        other["confidence"] = "alta"
                    other.setdefault("question_quote", group[0]["quote"])
                continue
            if any(i["name"] for i in own) or len(groups) > 1:
                continue
            if len(group) >= QUESTION_MANY:
                best = dict(max(group, key=lambda i: len(i["name"])))
                best["segment_ids"] = list(dict.fromkeys(x for i in group for x in i["segment_ids"]))
                own.append(best)


# ---------------------------------------------------------------------------
# A question addressed by name to who has just spoken: "Marta, uma dúvida",
# "mais uma pergunta, Marta", "Laura, quick question", or "Marta, ..." right
# after a question or an offer ("alguma dúvida?"). The name goes to the
# previous reliable speaker. A name alone with no question before it names
# nobody: in the Câmara's hearings one in four goes to someone else.

ADDRESSED_SECONDS = 15
ADDRESSED_MANY = 2
ADDRESSED_LEAD = re.compile(
    r"\s*(?:(?i:bom dia|boa tarde|boa noite|tudo bem|good morning|good afternoon|(?:muito )?obrigad[oa]"
    r"|thank you|thanks|bom|bem|então|ok|okay|olha|sim|não|ah|é|e|mas|oi|olá|perfeito|certo|tá|tá bom"
    r"|legal|desculpa|desculpe|só|so|well|yeah|yes|no|and|but|right|oh|um|uh|hi|hey|hello|sorry|great)"
    r"(?![\w'’-])\s*[,.!?…]*\s*)*"
)
DOUBT = r"(?:dúvida|pergunta|questão|perguntinha|duvidazinha)(?![\w'’-])"
# After the name: "[,] só uma dúvida", "[,] mais uma pergunta". English needs
# the comma: "Interesting question", "It's just a question" name nobody.
DOUBT_AFTER = re.compile(
    r"(?:\s*,)?\s+(?i:(?:(?:eu\s+)?(?:só\s+)?(?:tenho|queria tirar|queria fazer|vou fazer|faço)\s+)?"
    r"(?:(?:só|apenas|mais|tenho)\s+)*(?:uma|outra)\s+(?:(?:outra|última|rápida|pequena)\s+)?" + DOUBT + r")"
    r"|\s*,\s*(?i:(?:(?:i have|i've got|i’ve got|just|one more|another|a|one)\s+)*(?:quick\s+)?question(?![\w'’-]))"
)
DOUBT_ASK = re.compile(
    r"\s*,\s*(?i:(?:eu\s+)?(?:só\s+)?(?:posso|poderia|queria)\s+(?:só\s+)?(?:te\s+|lhe\s+)?"
    r"(?:perguntar|fazer uma pergunta|tirar uma dúvida)|deixa?\s+eu\s+(?:só\s+)?(?:te\s+|lhe\s+)?perguntar"
    r"|(?:can|could|may)\s+i\s+(?:just\s+)?ask|let\s+me\s+ask)(?![\w'’-])"
)
# Before the name: "tenho uma dúvida, ", "mais uma pergunta ", "question for ".
DOUBT_BEFORE = re.compile(
    r"(?i:(?:(?:eu\s+)?(?:tenho|queria tirar|queria fazer|vou fazer)\s+)?(?:(?:só|apenas|mais|tenho)\s+)*"
    r"(?:(?:uma|outra)\s+(?:(?:outra|última|rápida|pequena)\s+)?)?" + DOUBT
    + r"|(?:(?:i have|i've got|i’ve got|just|one more|another|a|one)\s+)*(?:quick\s+)?question(?P<to>\s+for)?)"
    r"\s*,?\s+"
)
# "uma pergunta Marta fez": the name is of who asked, not of who is asked.
ASKED_BY = re.compile(r"\s+(?i:fez|faz|fazia|perguntou|trouxe|levantou|colocou|had|has|asked|raised)(?![\w'’-])")
OFFER = re.compile(
    r"(?i:(?:alguma|mais|outra) (?:dúvida|pergunta|questão)|dúvidas|ficou claro|deu para entender"
    r"|any (?:other |more )?(?:questions?|comments?)|anything else|does that make sense|is that clear)"
)
OFFER_TAIL = 120
# "Deputado X, V.Exa. quer falar?": X is called, not answered.
CALLS_AFTER = re.compile(
    r"\s*,?\s*(?i:v\.\s?exa\.|vossa excelência|o senhor|a senhora|você|you|do you|would you|can you|could you)"
    r"\s+(?i:quer|gostaria|tem|terá|pode|poderia|dispõe|want|like|go)(?![\w'’-])"
)
# Capitalized openings that are no names, besides BLOCKED and COMMON_WORDS.
NOT_ADDRESSED = {
    word
    for word in """
    tenho faço há houve existe surgiu ficou fica resta restou repito repete seria será era foi
    tira tirar deixa deixe surge vem veio cabe segue apenas exato exata correto correta incorreto
    incorretos perfeito perfeita positivo negativo verdade beleza legal show ótimo ótima excelente
    maravilha tranquilo valeu primeiro primeira segundo segunda terceiro terceira último última
    enfim aliás inclusive porém contudo todavia portanto logo assim quanto quantos quantas qual quais
    cadê será queria gostaria posso poderia pode podemos temos vamos opa ei eita nossa caramba
    colega colegas amigo amiga chefe moço moça querido querida alguém outra mais sobre
    exactly correct absolutely sure perfect wait actually question quick another final last first
    """.split()
}
NOT_ADDRESSED_ENDING = re.compile(r"(?:mente|[aei]mos|ndo-se|['’](?:s|m|re|ll|ve|t|d))$")


def addressable(text, start, name, titled):
    """The name filter for a word that opens a sentence with a capital."""
    word = name.split()[0].casefold()
    if folded(name)[0] in NOT_NAMES | NOT_CALLERS | GREETED_GROUPS:
        return False
    if titled:
        return True
    return not (word in COMMON_WORDS or word in NOT_ADDRESSED or NOT_ADDRESSED_ENDING.search(word))


def seen_as_name(all_blocks, index, name):
    """True when another block has the name after a title or, mid-sentence, with
    its capital: "Exatamente" opens sentences, "Marta" also shows up inside."""
    inside = re.compile(
        r"(?:(?<=[a-zß-öø-ÿ]\s)|(?<=,\s)|(?<![\w'’])" + TITLE + r"\s+)"
        + re.escape(name.split()[0]) + r"(?![\w'’-])"
    )
    return any(i != index and inside.search(b["text"]) for i, b in enumerate(all_blocks))


def address_names(text, before, known):
    """(name, start, end, needs_answer) of who the opening of text asks, or None.

    before is what the previous speaker said. A name with only a comma after it
    ("X, ...") needs a question before it when it has a title, and without one
    an offer of questions, a known name and the previous speaker's answer:
    after any other question "Informatics, we could" is no address."""
    tail = before.rstrip()[-OFFER_TAIL:]
    offered = bool(OFFER.search(tail))
    lead = ADDRESSED_LEAD.match(text).end()
    # The lead may stop inside a title ("Só" in "Só, Dr. X"): person() skips titles.
    name, end = person(text, lead)
    if name:
        titled = text[lead:end] != name
        if addressable(text, lead, name, titled):
            cue = DOUBT_AFTER.match(text, end) or DOUBT_ASK.match(text, end)
            if cue:
                return name, lead, cue.end(), False
            if (
                re.match(r"\s*,", text[end:])
                and not CALLS_AFTER.match(text, end)
                and ((offered or tail.endswith("?")) if titled else (offered and known(name)))
            ):
                return name, lead, end, not titled
    cue = DOUBT_BEFORE.match(text, lead)
    # The lead takes "Só" and "Mais" may open the sentence: both are in the cue.
    if cue:
        name, end = person(text, cue.end())
        if (
            name
            and addressable(text, cue.end(), name, text[cue.end():end] != name)
            and not ASKED_BY.match(text, end)
        ):
            return name, cue.start(), end, bool(cue["to"])
    return None


def addressed(all_blocks, index, lowercase=False):
    """(previous speaker, suggestion, they speak next) for this block, or None."""
    block = all_blocks[index]
    if not block["mostly_own"] or mostly_cjk(block["text"]):
        return None
    asker, previous = block["speaker_id"], previous_speaker(all_blocks, index)
    if not previous:
        return None
    ended, begins = previous["end_seconds"], block["start_seconds"]
    if ended is None or begins is None or not 0 <= begins - ended <= ADDRESSED_SECONDS:
        return None
    # In a transcript without capitals, a capital is already a sign of a name.
    found = address_names(
        block["text"],
        previous["text"],
        lambda name: lowercase or seen_as_name(all_blocks, index, name),
    )
    if not found:
        return None
    name, start, end, needs_answer = found
    opening = folded(re.sub(r"[^\w\s]", " ", previous["text"][:THANKS_ADDRESSEE_OPENING]))
    if folded(name)[0] in opening:
        return None
    following = next(
        (b for b in all_blocks[index + 1 :] if b["eligible"] and b["speaker_id"] != asker), None
    )
    answers = bool(following) and following["speaker_id"] == previous["speaker_id"]
    if needs_answer and not answers:
        return None
    item = suggestion(name, None, "duvida", block, start, end, confidence="media")
    return (previous["speaker_id"], item, answers) if item else None


def addressed_into(found, addresses, match=same_person):
    """Add the names of addressed questions where no other cue has a say.

    addresses: {speaker: [(asker, item, answers)]}. Two names for one speaker,
    or a name that another cue gives to someone else, give nothing. High
    confidence when the same asker does it ADDRESSED_MANY times and the
    speaker answers each time."""
    for speaker, rows in addresses.items():
        items = [item for _, item, _ in rows]
        own = found.setdefault(speaker, [])
        if any(item["name"] for item in own):
            continue
        if any(not match(items[0]["name"], item["name"]) for item in items):
            continue
        if any(
            item["name"] and match(item["name"], items[0]["name"])
            for other, theirs in found.items()
            if other != speaker
            for item in theirs
        ):
            continue
        best = dict(items[0])
        best["name"] = max((item["name"] for item in items), key=len)
        best["segment_ids"] = list(dict.fromkeys(x for item in items for x in item["segment_ids"]))
        askers = [asker for asker, _, answers in rows if answers]
        if any(askers.count(asker) >= ADDRESSED_MANY for asker in askers):
            best["confidence"] = "alta"
        own.append(best)


# ---------------------------------------------------------------------------
# Vocatives in Portuguese, by where the name is and what the sentence does
# (5,350 of them in 206 PublicHearingBR hearings). A name in the first
# sentence of a speech is of who spoke before ("Perfeito, X", "Nós é que
# agradecemos, X"), unless the sentence calls or asks X, who then speaks next;
# a name in the last sentence is of who speaks next. A name in the middle of
# a speech, "Obrigado, X." closing it, a name alone and lists name nobody.
# These only name a speaker no other cue names, or confirm the same name.

VOCATIVE_SURE = 0.95
# Measured share of right names for each form. Forms under 0.9 never create a
# suggestion: they only confirm one.
VOCATIVE_FORMS = {
    "chamada no fim": 0.98, "agradeço no início": 0.97, "resposta no início": 0.99,
    "elogio no início": 0.97, "chamada no início": 0.95, "pergunta no fim": 0.96,
    "pedido no fim": 0.96, "pois não no fim": 0.99, "nome e ? no fim": 0.99,
    "cumprimento no fim": 0.99, "pergunta no início": 0.91, "X, obrigado no início": 0.90,
    "por favor X no fim": 0.90, "por favor, X no fim": 0.85, "cumprimento no início": 0.86, "X, no início": 0.79,
}
VOCATIVE_CREATES = 0.9
VOCATIVE_BREAK = re.compile(r"\s*(?:[,;:!?.…–—-]|$)")
# "o Relator, Deputado X", "nosso convidado, Dr. X": who X is, not a call.
APPOSITION = re.compile(
    r"(?<![\w'’])(?i:o|a|os|as|ao|à|do|da|pelo|pela|no|na|nosso|nossa|meu|minha|seu|sua|um|uma|com)"
    r"\s+(?:[\w'’]+[- ]?){1,6},\s*$"
)
# "X, Y e Z", and "X, da Defensoria", "X, que está aqui": X is talked about.
LISTED = re.compile(
    r"\s*,\s*(?:" + TITLE + r"\s+)*[A-ZÀ-ÖØ-Þ][a-zß-öø-ÿ]+[^.!?]{0,60}?(?:,|\s(?i:e)\s)"
    r"|\s*,\s*" + TITLE + r"\s+[A-ZÀ-ÖØ-Þ]"
)
TALKED_ABOUT = re.compile(
    r"\s*,\s*(?i:que(?!r)|d[aoe]s?|president[ea]|diretora?|secretári|representante|coordenadora?"
    r"|autora?|relatora?|líder|professora?|doutora?)(?![\w'’-])"
)
CALLED = re.compile(
    r"(?<![\w'’])(?i:(?<!peço )(?<!pedir )(?<!usar )(?<!pedi )(?:a|da|fazer uso da) palavra(?!\s+(?:ao?|à|para|est[áa] garantida)(?![\w'’]))"
    r"|pode(?:ria)? (?:falar|começar|iniciar|prosseguir|continuar)"
    r"|(?:dispõe|disporá|terá|tem)\s+(?:de\s+)?(?:até\s+|mais\s+)?\S+\s+minutos?"
    r"|(?:quer|gostaria de|deseja) (?:falar|responder|usar|fazer|comentar|complementar|acrescentar)"
    r"|está (?:nos|me) ouvindo|(?:nos|me) ouve|está on-?line|está conectad[oa])(?![\w'’])"
)
# Also without the comma: "Deputado X V.Exa. tem a palavra".
CALLED_AFTER = re.compile(
    r"\s+(?i:o senhor|a senhora|v\.?\s?(?:exa|sa)\.?|vossa excelência|você)\s+(?i:tem|terá|dispõe|disporá|está)"
    r"\s+(?i:a palavra|com a palavra|(?:de\s+)?(?:até\s+|mais\s+)?\S+\s+minutos?)(?![\w'’])"
)
REQUESTED = re.compile(r"\s*,\s*(?i:por favor|por gentileza|prossiga|continue|pode seguir)(?![\w'’])")
SAID_THANKS = re.compile(r"(?i:obrigad[oa]|agrade[çc])")
WE_THANK = re.compile(
    r"\s*(?:[\w'’]+[,.!]\s+)?(?i:(?:(?:eu|nós|a gente)\s+)?(?:é\s+)?(?:que\s+|quem\s+)?(?:(?:lhe|te|também|já)\s+)*"
    r"agrade(?:ço|cemos|ce))(?:\s+(?i:muito|demais|também|desde já))?\s*,\s*"
)
THANKED_AFTER = re.compile(r"\W*(?:[\w'’]+\W+){0,3}?(?i:obrigad[oa])(?![\w'’])")
SAID_GREETING = re.compile(
    r"(?<![\w'’])(?i:bom dia|boa tarde|boa noite|olá|oi|(?:muito\s+)?bem[- ]vind[oa]|cumpriment\w+|saúdo|saudar)(?![\w'’])"
)
CLOSING_GREETING = re.compile(
    r"\s*(?i:bom dia|boa tarde|boa noite|(?:sejam?\s+)?(?:muito\s+)?bem[- ]vind[oa])(?:\s*,)?\s+"
)
SAID_ATTENTION = re.compile(
    r"(?<![\w'’])(?i:por favor|por gentileza|conclu(?:a|ir|indo)|um (?:minuto|minutinho|instante|segundo)"
    r"|calma|silêncio|tempo|pela ordem|questão de ordem|peço|microfone)(?![\w'’])"
)
PRAISED = re.compile(
    r"\s*(?i:(?:meus\s+)?parabéns|excelente|(?:está\s+)?ótimo|muito bem|brilhante|maravilha|bravo)"
    r"(?:\s+(?:[\w'’]+\s+){0,2}[\w'’]+)?\s*[,!]\s*"
)
PRAISED_AFTER = re.compile(r"\s*,\s*(?:[\w'’]+,?\s+){0,6}?(?i:parabéns|parabeniz\w+)(?![\w'’])")
AGREED = re.compile(
    r"\s*(?i:sim|não|exatamente|exato|isso(?: mesmo)?|concordo|perfeito|certo|claro|correto|pois não"
    r"|ok|o\.k\.|(?:é\s+)?verdade|com certeza|está (?:bem|bom|certo)|tá (?:bom|certo)|combinado|sem dúvida|de acordo)"
    r"\s*[,!]\s*"
)
LAST_COMMA = re.compile(r",\s*(?=[^,?]*\?\s*$)")
AT_YOUR_SERVICE = re.compile(r"\s*(?i:pois não|por favor)\s*,?\s*")
PORTUGUESE = {
    "que", "não", "de", "uma", "um", "para", "é", "eu", "você", "senhor", "senhora", "está", "tem",
    "o", "e", "do", "da", "em", "com", "isso", "mais", "pode", "quer", "seu", "sua", "se", "ao",
}

ENGLISH = {"the", "and", "you", "is", "of", "to", "it", "that", "in", "we"}


def portuguese(text, otherwise=False):
    """True when the text has more Portuguese than English small words; a
    text with as many of each ("Excelente, Marina.") follows otherwise."""
    words = [word.casefold() for word in WORD.findall(text)]
    ours = sum(word in PORTUGUESE for word in words)
    theirs = sum(word in ENGLISH for word in words)
    return otherwise if ours == theirs else ours > theirs


def sentence_spans(text):
    """[(start, end)] of the sentences of text."""
    spans, start = [], 0
    for stop in SENTENCE_END.finditer(text):
        if text[start : stop.start()].strip():
            spans.append((start, stop.start()))
        start = stop.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def vocative_at(text, start, end, known):
    """(name, from, to, titled) of the person that text[start:end] opens
    talking to, after at most four words and a comma, or None."""
    sentence = text[start:end]
    places = [0]
    for comma in re.finditer(r"[,!—–]\s+", sentence):
        if len(sentence[: comma.start()].split()) > 4:
            break
        places.append(comma.end())
    for place in places:
        name, to = person(sentence, place)
        if not name:
            continue
        titled = sentence[place:to] != name
        if not addressable(sentence, place, name, titled) or not (titled or known(name)):
            continue
        rest = sentence[to:]
        if LISTED.match(rest) or TALKED_ABOUT.match(rest) or APPOSITION.search(sentence[:place]):
            return None
        return name, place, to, titled
    return None


def named_after(sentence, cue, known):
    """The vocative right after a cue such as "Perfeito, "."""
    if not cue:
        return None
    name, to = person(sentence, cue.end())
    if (
        not name
        or not VOCATIVE_BREAK.match(sentence, to)
        or LISTED.match(sentence, to)
        or TALKED_ABOUT.match(sentence, to)
    ):
        return None
    titled = sentence[cue.end() : to] != name
    if not addressable(sentence, cue.end(), name, titled) or not (titled or known(name)):
        return None
    return name, to


def opening_vocative(text, known):
    """(form, points back, name, start, end) for the first sentence, or None."""
    spans = sentence_spans(text)
    if not spans:
        return None
    start, end = spans[0]
    sentence = text[start:end]
    asks = sentence.rstrip().endswith("?")

    def result(form, back, name, left, right):
        return form, back, name, start + left, start + right

    if SAID_THANKS.search(sentence):
        found = named_after(sentence, WE_THANK.match(sentence), known)
        if found:
            return result("agradeço no início", True, found[0], 0, found[1])
        found = vocative_at(text, start, end, known)
        if found and sentence[found[2] :].lstrip()[:1] in (",", "!") and THANKED_AFTER.match(sentence, found[2]):
            return result("X, obrigado no início", True, found[0], found[1], found[2])
        return None
    if SAID_GREETING.search(sentence):
        hits = greeted(sentence)
        hit = one_person(hits)
        if hit and not LISTED.match(sentence, hit[2]) and len(hits) == 1:
            return result("cumprimento no início", True, *hit)
        return None
    found = vocative_at(text, start, end, known)
    if found:
        name, left, right, titled = found
        rest = sentence[right:]
        if (rest.lstrip()[:1] == "," and CALLED.search(rest)) or CALLED_AFTER.match(rest):
            return result("chamada no início", False, name, left, right)
    if SAID_ATTENTION.search(sentence) or DOUBT_BEFORE.search(sentence):
        return None
    praise = named_after(sentence, PRAISED.match(sentence), known)
    if praise:
        return result("elogio no início", True, praise[0], 0, praise[1])
    if found and PRAISED_AFTER.match(rest):
        return result("elogio no início", True, name, left, right)
    if asks:
        if found and rest.lstrip()[:1] == ",":
            return result("pergunta no início", False, name, left, right)
        return None
    agreed = named_after(sentence, AGREED.match(sentence), known)
    if agreed:
        return result("resposta no início", True, agreed[0], 0, agreed[1])
    if found and left == 0 and rest.lstrip()[:1] == ",":
        return result("X, no início", True, name, left, right)
    return None


def closing_vocative(text, known):
    """(form, name, start, end) for the last sentence of a speech, or None."""
    spans = sentence_spans(text)
    if len(spans) < 2:
        # Without punctuation the end of the speech is its last words.
        for cue in re.finditer(r"(?<![\w'’])(?i:pois não|por favor|bom dia|boa tarde|boa noite)\s+", text):
            name, to = person(text, cue.end())
            if cue.start() and name and to == len(text.rstrip(" .")) and text[: cue.start()].rstrip()[-1:] not in ",":
                if addressable(text, cue.end(), name, text[cue.end() : to] != name):
                    form = "pois não no fim" if cue.group().casefold().startswith("pois") else (
                        "por favor X no fim" if cue.group().casefold().startswith("por") else "cumprimento no fim")
                    return form, name, cue.start(), to
        return None
    start, end = spans[-1]
    sentence = text[start:end]
    if SAID_THANKS.search(sentence):
        return None
    for pattern, form in ((AT_YOUR_SERVICE, "pois não no fim"), (CLOSING_GREETING, "cumprimento no fim")):
        cue = pattern.match(sentence)
        found = named_after(sentence, cue, known)
        if found and not sentence[found[1] :].strip(" .!"):
            if sentence.lstrip()[:3].casefold() == "por":
                form = "por favor, X no fim" if "," in cue.group() else "por favor X no fim"
            return form, found[0], start, start + found[1]
    found = vocative_at(text, start, end, known)
    if found:
        name, left, right, titled = found
        rest = sentence[right:]
        if (rest.lstrip()[:1] == "," and CALLED.search(rest)) or CALLED_AFTER.match(rest):
            return "chamada no fim", name, start + left, start + right
        if REQUESTED.match(rest):
            return "pedido no fim", name, start + left, start + right
        if rest.lstrip()[:1] == "," and sentence.rstrip().endswith("?"):
            return "pergunta no fim", name, start + left, start + right
    for cue in LAST_COMMA.finditer(sentence):
        found = named_after(sentence, cue, known)
        if found and re.fullmatch(r"\s*\?\s*", sentence[found[1] :]) and not APPOSITION.search(sentence[: cue.end()]) and not TITLED_NAME.search(sentence[: cue.start()]):
            return "nome e ? no fim", found[0], start + cue.start(), start + found[1]
    return None


INSIDE = re.compile(
    r"(?:(?<=[a-zß-öø-ÿ]\s)|(?<=,\s)|(?<![\w'’])" + TITLE + r"\s+)([A-ZÀ-ÖØ-Þ][\w'’-]*)"
)


def names_inside(all_blocks):
    """{capitalized word: blocks that have it after a title or mid-sentence},
    what seen_as_name() looks for, once for the whole meeting."""
    seen = {}
    for index, block in enumerate(all_blocks):
        for cue in INSIDE.finditer(block["text"] or ""):
            seen.setdefault(cue[1], set()).add(index)
    return seen


def opens_talking_to(text, name):
    opening = folded(re.sub(r"[^\w\s]", " ", text[:THANKS_ADDRESSEE_OPENING]))
    return folded(name)[0] in opening


def vocatives(all_blocks, index, inside, lowercase=False, local=True):
    """[(speaker, suggestion)] from the vocatives around this block: its first
    sentence names who spoke before, and the first or last sentence of the
    speech before it may name this block's speaker. inside: names_inside();
    local: the meeting is in Portuguese."""
    block, items = all_blocks[index], []
    if mostly_cjk(block["text"]):
        return []

    def keep(speaker, item, form):
        if item:
            item["form"] = form
            items.append((speaker, item))

    def known(at):
        return lambda name: lowercase or bool(inside.get(name.split()[0], set()) - {at})

    previous, begins = previous_speaker(all_blocks, index), block["start_seconds"]
    if previous and block["mostly_own"] and portuguese(block["text"], local):
        opening = opening_vocative(block["text"], known(index))
        ended = previous["end_seconds"]
        if (
            opening and opening[1]
            and ended is not None and begins is not None and 0 <= begins - ended <= ADDRESSED_SECONDS
            and not opens_talking_to(previous["text"], opening[2])
        ):
            form, _, name, start, end = opening
            keep(previous["speaker_id"], suggestion(name, None, "resposta", block, start, end, confidence="media"), form)
    if not block["eligible"] or passed_on(all_blocks, index):
        return items
    win = window(all_blocks, index)
    if (
        not win or win["end_seconds"] is None or begins is None or not portuguese(win["text"], local)
        or not 0 <= begins - win["end_seconds"] <= HANDOVER_SECONDS
    ):
        return items
    text, names = win["text"], known(win["first"])
    calls = []
    closing = closing_vocative(text, names)
    if closing:
        calls.append(closing)
    opening = opening_vocative(text, names)
    if opening and not opening[1] and closes_speech(text, opening[4]):
        calls.append((opening[0], *opening[2:]))
    for form, name, start, end in calls:
        asks = form in ("pergunta no fim", "pergunta no início", "nome e ? no fim")
        name_start = text.rindex(name, start, end)
        if (
            asks and begins - win["end_seconds"] > QUESTION_SECONDS
            or not trusted(win, name_start, name_start + len(name))
            or ABSENT_AFTER.match(text, end)
            or STAND_IN.search(block["text"][:ADDRESS_OPENING])
            or opens_talking_to(block["text"], name)
        ):
            continue
        keep(block["speaker_id"], window_suggestion(name, "vocativo", win, start, end), form)
    return items


def previous_speaker(all_blocks, index):
    """The last reliable block before this one, when it is of someone else and
    nothing of a third person is in between; else None."""
    asker, position, others = all_blocks[index]["speaker_id"], index - 1, set()
    while position >= 0 and not all_blocks[position]["eligible"]:
        others.add(all_blocks[position]["speaker_id"])
        position -= 1
    if position < 0:
        return None
    previous = all_blocks[position]
    if previous["speaker_id"] == asker or others - {None, asker, previous["speaker_id"]}:
        return None
    return previous


def vocatives_into(found, called, match=same_person):
    """Name speakers no other cue names, and confirm the names others give.

    A form measured at VOCATIVE_CREATES or more names with medium confidence;
    at VOCATIVE_SURE or more and heard twice, with high. A vocative of the
    same name in another speech raises the confidence of another cue."""
    for speaker, items in called.items():
        own = [item for item in found.get(speaker, []) if item["name"]]
        if own:
            for item in own:
                agree = [
                    v for v in items
                    if match(v["name"], item["name"]) and not set(v["segment_ids"]) & set(item["segment_ids"])
                ]
                if agree and item["confidence"] != "alta":
                    item["confidence"] = "alta" if item["confidence"] == "media" else "media"
                    item["vocative_quote"] = agree[0]["quote"]
            continue
        items = [v for v in items if VOCATIVE_FORMS[v["form"]] >= VOCATIVE_CREATES]
        if not items or any(not match(items[0]["name"], v["name"]) for v in items):
            continue
        if any(
            item["name"] and match(item["name"], items[0]["name"])
            for other, theirs in found.items() if other != speaker for item in theirs
        ):
            continue
        items.sort(key=lambda v: -VOCATIVE_FORMS[v["form"]])
        best = dict(items[0])
        best["name"] = max((v["name"] for v in items), key=len)
        sure = [v for v in items if VOCATIVE_FORMS[v["form"]] >= VOCATIVE_SURE]
        if len({tuple(v["segment_ids"]) for v in sure}) >= 2:
            best["confidence"] = "alta"
        found.setdefault(speaker, []).append(best)


# ---------------------------------------------------------------------------
# Grammatical gender in Portuguese: never creates or removes a suggestion.
# (8) The speaker's own first-person forms ("obrigada", "estou cansada",
# "eu mesma"): a gender when GENDER_MIN agree and none disagrees.
# (9) The article or title used when calling the name ("a Dra. Renata",
# "ao Antônio"). When both are known and differ, the suggestion drops to
# medium and is marked so the user checks it by listening.

GENDER_MIN = 3
GENDER_STEMS = (
    "cansad|preocupad|formad|pront|convidad|encarregad|acostumad|animad|emocionad|honrad"
    "|satisfeit|surpres|chatead|nervos|ansios|agradecid|interessad|curios|sozinh|casad"
    "|aposentad|lesionad|acidentad|afastad|demitid|contratad|nascid|criad|obrigad|apaixonad"
    "|decepcionad|assustad|ocupad|atrasad|perdid|confus|sentad|conectad|tranquil"
)
FIRST_PERSON = (
    re.compile(r"(?<![\w])(?i:obrigad)(?P<g>[oa])s?(?![\w])"),
    re.compile(r"(?<![\w])(?i:eu\s+mesm)(?P<g>[oa])(?![\w])"),
    re.compile(
        r"(?<![\w])(?i:estou|tô|to|estava|estive|fiquei|fico|sou|fui|ando|me sinto|me senti|me sentia)"
        r"\s+(?:(?i:muito|bem|super|tão|meio)\s+)?(?i:" + GENDER_STEMS + r")(?P<g>[oa])(?![\w])"
    ),
)
FEMININE = {"a", "à", "da", "na", "pela", "dona", "sra", "senhora", "dra", "doutora", "deputada",
            "professora", "vereadora", "senadora", "ministra", "presidenta", "querida", "cara", "prezada"}
MASCULINE = {"o", "ao", "do", "no", "pelo", "seu", "sr", "senhor", "dr", "doutor", "deputado",
             "professor", "vereador", "senador", "ministro", "querido", "caro", "prezado"}
NEUTRAL_TITLES = {"presidente", "craque", "excelência"}


def own_gender(texts):
    """'f' or 'm' from the speaker's own first-person forms, or None."""
    counts = {"a": 0, "o": 0}
    for text in texts:
        if mostly_cjk(text):
            continue
        for pattern in FIRST_PERSON:
            for match in pattern.finditer(text):
                counts[match["g"].lower()] += 1
    if counts["a"] >= GENDER_MIN and not counts["o"]:
        return "f"
    if counts["o"] >= GENDER_MIN and not counts["a"]:
        return "m"
    return None


def address_gender(quote, name):
    """'f' or 'm' from the article or title right before name in quote."""
    where = quote.rfind(name)
    if where <= 0:
        return None
    words = re.findall(r"[^\W\d_]+\.?", quote[:where])[-3:]
    for index in range(len(words) - 1, -1, -1):
        word = words[index].rstrip(".").casefold()
        if word == "a" and index > 0 and words[index - 1].casefold() in ("palavra", "passo", "concedo"):
            return None
        if word in FEMININE:
            return "f"
        if word in MASCULINE:
            return "m"
        if word not in NEUTRAL_TITLES:
            return None
    return None


def check_gender(found, all_blocks):
    texts = {}
    for block in all_blocks:
        if block["eligible"]:
            texts.setdefault(block["speaker_id"], []).append(block["text"])
    for speaker, items in found.items():
        own = own_gender(texts.get(speaker, []))
        if not own:
            continue
        for item in items:
            if not item["name"]:
                continue
            called = address_gender(item["quote"], item["name"])
            if called and called != own:
                item["confidence"] = "media"
                item["gender_mismatch"] = True


def speaker_suggestions(turns):
    """{"suggestions": {speaker_id: [suggestion, ...]}, "conflicts": [...]}."""
    all_blocks = blocks(turns or [])
    lowercase = lowercase_transcript(turns or [])
    found, floor, calls, mentioned, asked, addresses, called = {}, {}, [], {}, {}, {}, {}
    exchanges = {"cumprimento": {}, "despedida": {}}
    inside = names_inside(all_blocks)
    local = portuguese(" ".join(block["text"] for block in all_blocks))
    for index, block in enumerate(all_blocks):
        address = addressed(all_blocks, index, lowercase)
        if address:
            speaker, item, answers = address
            addresses.setdefault(speaker, []).append((block["speaker_id"], item, answers))
        for speaker, item in vocatives(all_blocks, index, inside, lowercase, local):
            called.setdefault(speaker, []).append(item)
        if not block["eligible"]:
            continue
        found.setdefault(block["speaker_id"], []).extend(
            introductions(all_blocks, index, lowercase) + identifications(block, lowercase)
        )
        mentioned.setdefault(block["speaker_id"], []).extend(references(block))
        floor.setdefault(block["speaker_id"], []).extend(handovers(all_blocks, index))
        thanked, item = thanks(all_blocks, index)
        if item:
            floor.setdefault(thanked, []).append(item)
        for speaker, item in greetings(all_blocks, index):
            exchanges["cumprimento"].setdefault(speaker, []).append(item)
        for speaker, item in greetings(all_blocks, index, FAREWELL, "despedida"):
            exchanges["despedida"].setdefault(speaker, []).append(item)
        item = roll_call(all_blocks, index)
        if item:
            calls.append((block["speaker_id"], item))
        item = question(all_blocks, index)
        if item:
            asked.setdefault(block["speaker_id"], []).append(item)
    for speaker, item in calls:
        if len(calls) >= ROLL_CALL_MANY:
            item["confidence"] = "alta"
        floor.setdefault(speaker, []).append(item)
    collected = [found, floor, asked, called, *exchanges.values()]
    match = person_matcher(
        [item["name"] for group in collected for items in group.values() for item in items if item["name"]]
        + [item["name"] for rows in addresses.values() for _, item, _ in rows]
        + list(names_heard(all_blocks))
    )
    conflicts = []
    for speaker, items in floor.items():
        kept, clash = floor_names(items, match)
        found.setdefault(speaker, []).extend(kept)
        if clash:
            conflicts.append({"type": "passagem", "value": clash, "speakers": [speaker]})
    for kind, greeting in exchanges.items():
        for speaker, items in greeting.items():
            kept, clash = greeting_names(items, found.get(speaker, []), match)
            found.setdefault(speaker, []).extend(kept)
            if clash:
                conflicts.append({"type": kind, "value": clash, "speakers": [speaker]})
    questions_into(found, asked, match)
    addressed_into(found, addresses, match)
    vocatives_into(found, called, match)
    found = {speaker: deduplicated(items, match) for speaker, items in found.items()}

    # Talking about X in the third person rules X out for this speaker.
    for speaker, refs in mentioned.items():
        for name, quote in refs:
            dropped = False
            for item in found.get(speaker, []):
                if item["name"] and match(item["name"], name):
                    item["name"] = None
                    dropped = True
            if dropped:
                conflicts.append(
                    {"type": "referencia", "value": name, "speakers": [speaker], "quote": quote}
                )
    found = {speaker: deduplicated(items, match) for speaker, items in found.items()}

    # One speaker with two different names from any cues ("I'm Kiran" and
    # "I'm Tomas" on one mixed speaker): no name for that speaker, and a
    # conflict with the quotes. A single role may stay.
    mixed = []
    for speaker, items in sorted(found.items()):
        groups = []
        for item in items:
            if not item["name"]:
                continue
            group = next((g for g in groups if match(g[0]["name"], item["name"])), None)
            if group is None:
                groups.append([item])
            else:
                group.append(item)
        if len(groups) < 2:
            continue
        mixed.append(speaker)
        conflicts.append(
            {
                "type": "nomes",
                "value": " / ".join(sorted(max((i["name"] for i in g), key=len) for g in groups)),
                "speakers": [speaker],
                "quotes": [i["quote"] for g in groups for i in g],
            }
        )

    for field, kind in (("name", "nome"), ("role", "papel")):
        owners = {}
        for speaker, items in found.items():
            for item in items:
                if not item[field]:
                    continue
                key = item[field].casefold()
                if field == "name":
                    key = next((k for k in owners if same_start(k, key)), key)
                owners.setdefault(key, (item[field], set()))[1].add(speaker)
        for key, (value, speakers) in owners.items():
            if len(speakers) < 2:
                continue
            conflicts.append({"type": kind, "value": value, "speakers": sorted(speakers)})
            for speaker in speakers:
                for item in found[speaker]:
                    if item[field] and (
                        same_start(item[field], key)
                        if field == "name"
                        else item[field].casefold() == key
                    ):
                        item[field] = None
        found = {speaker: deduplicated(items, match) for speaker, items in found.items()}
    for speaker in mixed:
        items = found.get(speaker, [])
        several_roles = len({item["role"] for item in items if item["role"]}) > 1
        for item in items:
            item["name"] = None
            if several_roles:
                item["role"] = None
    found = {speaker: deduplicated(items, match) for speaker, items in found.items()}
    check_gender(found, all_blocks)
    return {
        "suggestions": {speaker: items for speaker, items in sorted(found.items()) if items},
        "conflicts": conflicts,
    }
