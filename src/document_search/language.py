"""Language of a text (Kyrgyz, Russian or English), guessed from its script and words.

Kept free of other project imports so ingestion and generation can both use it.

Kyrgyz is often typed on a Russian keyboard without ң/ө/ү, so the letters alone miss
it. Cyrillic text without them is scored instead: Kyrgyz words, stems with Kyrgyz
endings, Kyrgyz suffixes, long vowels and letter pairs that Russian spelling never
uses add to a Kyrgyz score; Russian function words and endings add to a Russian score.
The text is Kyrgyz only when its score is clearly ahead (see ``detect_language``)."""

from __future__ import annotations

import re

_CYRILLIC = re.compile(r"[а-яёңөү]", re.IGNORECASE)
_LATIN = re.compile(r"[a-z]", re.IGNORECASE)
_KYRGYZ_ONLY = re.compile(r"[ңөү]", re.IGNORECASE)
_CYRILLIC_WORD = re.compile(r"[а-яёңөү]+", re.IGNORECASE)


def _word_set(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Frequent Kyrgyz words that are not Russian words, as typed without ң/ө/ү (the
# ү->у, ө->о, ң->н spellings are listed where they differ). Names are left out.
KYRGYZ_COMMON_WORDS = _word_set(
    """
    саламатсызбы саламатсыздарбы рахмат ооба жок бар барбы керек керекпи эмес
    эмне эмнеге эмнени эмнеден качан кайда кайдан кайсы кандай кантип канча
    менен учун жана дагы да бул ошол ушул ал алар биз сиз сиздер сиздин сизге
    сизди мага мен мени менин сага анын алардын болот болобу болсо болуп болгон
    берилет берилген берилбейт тууралуу жонундо маалымат боюнча камтылган
    документтерде суроо жооп жардам кечиресиз кызматкер кызматкерлер кызматкерге
    иш иште иштейт иштесем иштоого жумасына жумуш акча акы бекер акысыз
    жыл жылына ай айына кун кундон бир эки уч торт беш алты
    чейин сайын ар тушку тамак тамакка кенсе иштоо иштоого саат убакыт жумушчу
    """
)

# Question and pronoun stems, matched only with a Kyrgyz ending (or none), so that
# Russian names such as "Канчаловский" or "Кайдановский" never match.
_KYRGYZ_STEMS = re.compile(
    r"^(?:канча|кайда|кайсы|качан|кандай|кантип|эмне|кызматкер|маалымат|тууралуу|"
    r"документ|сырсоз|отчет|компания|окуу|бериш|келиш|алыш|болуш|иште|кун|майрам|"
    r"жумуш)"
    r"(?:да|дa|га|ка|дан|тан|лык|сы|ны|нын|дын|тин|тын|лар|лер|дер|тер|дор|тор|"
    r"де|ге|ке|ден|тен|ди|ти|ду|ту|бы|би|бу|пы|пи|пу|ш|шы|шеби|шабы|шат|шет|"
    r"ет|ат|от|ыш|иш|уш|сун|сын|сиз|сеңиз|сениз|сем|сам|сок|са|се|ло|ла|еби|абы|обу|"
    r"у|ү|ору|еру|дору|дорун|ундо|ында|инде)*$",
    re.IGNORECASE,
)

# Word endings typical of Kyrgyz grammar and rare at the end of Russian words.
# Each match adds 1 point; Russian text gets its own points from _RUSSIAN_*.
_KYRGYZ_SUFFIX = re.compile(
    r"(?:"
    r"нын|дын|тын|нин|дин|тин|нун|дун|тун"  # genitive
    r"|дан|нан|ден|нен|дон|нон|дун"  # ablative (тан/тен skipped: Казахстан, капитан)
    r"|лар|лер|лор|дар|дор"  # plural (тер/дер skipped: компьютер, лидер)
    r"|мын|мин|мун|сын|сыз|сиз|быз|биз|пыз|пиз|сыздар|сиздер"  # person endings
    r"|ыбы|ибы|обу|убу|абы|еби|шеби|шабы|сызбы|сизби|бызбы"  # question particle -бы
    r"|ыш|иш|уш|ууда|оодо|ган|ген|кан|кен|гон|кон"  # verbal nouns, participles
    r"|чы|ачы|ечи"  # -чы agent nouns
    r"|лык|лук|дык|дук|тык|тук|ктан|ктен|ктын|ктин"  # -лык/-дук adjectives
    r"|бейт|байт|бойт|пейт|пайт|ып|уп"  # negative verbs, -ып gerund
    r"|тайт|дайт|лайт|штейт|тейт|ейт"  # present tense (сайт is excluded below)
    r")$",
    re.IGNORECASE,
)

# Letter pairs that standard Russian spelling never uses (жы, шы, чы) or uses almost
# only in Kyrgyz loanwords (кы, гы), and Kyrgyz long vowels.
_KYRGYZ_LETTERS = re.compile(r"жы|шы|чы|щы|кы|гы|хы|аа|оо|уу|ыы|ээ", re.IGNORECASE)
# Kyrgyz names often appear in Russian text; their letters must not count.
_KYRGYZ_NAMES = re.compile(
    r"^(?:кыргыз|киргиз|ысык|иссык|бишкек|ош|нарын|чуй|талас|токмок|каракол|"
    r"баткен|жалал|кара|ак|чолпон|сом|сомов|сома|сомах)",
    re.IGNORECASE,
)

# Frequent Russian function words (Kyrgyz particles such as "да" and "же" left out).
_RUSSIAN_WORDS = _word_set(
    """
    и в во на не ни что чтобы как для по от с со к ко это этот эта эти или если ли
    бы нужно можно надо где когда сколько какой какая какое какие который которая
    кто чем есть нет мне меня мой моя я вы вам вас ваш у из за о об при до после
    только также тоже все всё его её ее их они он она мы был была было будет
    уже еще ещё очень здравствуйте пожалуйста подскажите спасибо
    """
)
_RUSSIAN_SUFFIX = re.compile(
    r"(?:ться|тся|ого|его|ому|ему|ыми|ими|ость|ости|ение|ания|ание|ения|ются|ятся|"
    r"ешь|ете|ишь|ите|ую|юю|ой|ий|ый|ая|яя)$",
    re.IGNORECASE,
)
# A Kyrgyz score must reach this and lead the Russian one by this much.
_MIN_KYRGYZ_SCORE = 2


def language_scores(text: str) -> tuple[int, int]:
    """(Kyrgyz score, Russian score) of the Cyrillic words in ``text``."""
    kyrgyz = russian = 0
    for word in _CYRILLIC_WORD.findall(text.lower().replace("ё", "е")):
        if word in KYRGYZ_COMMON_WORDS:
            kyrgyz += 2
            continue
        if word in _RUSSIAN_WORDS:
            russian += 2
            continue
        if _KYRGYZ_NAMES.match(word):
            continue
        if len(word) >= 3 and _KYRGYZ_STEMS.match(word):
            kyrgyz += 2
        elif len(word) >= 5 and _KYRGYZ_SUFFIX.search(word) and not word.endswith(("сайт", "байт")):
            kyrgyz += 1
        if len(word) >= 4 and _RUSSIAN_SUFFIX.search(word):
            russian += 1
        kyrgyz += min(len(_KYRGYZ_LETTERS.findall(word)), 2)
    return kyrgyz, russian


def detect_language(text: str) -> str | None:
    """Guess the language of a question or answer: Kyrgyz, Russian, English or None.

    ң/ө/ү decide Kyrgyz at once. Otherwise, mostly-Cyrillic text is Kyrgyz when its
    Kyrgyz score is at least 2 and ahead of the Russian score by at least 2, else
    Russian: one weak cue (a single suffix, as in "Доллар" or "Ленин") is never enough.
    Mostly-Latin text is English."""
    if _KYRGYZ_ONLY.search(text):
        return "Kyrgyz"
    cyrillic, latin = len(_CYRILLIC.findall(text)), len(_LATIN.findall(text))
    if cyrillic > latin:
        kyrgyz, russian = language_scores(text)
        if kyrgyz >= _MIN_KYRGYZ_SCORE and kyrgyz - russian >= _MIN_KYRGYZ_SCORE:
            return "Kyrgyz"
        return "Russian"
    if latin > cyrillic:
        return "English"
    return None


# ISO 639-1 codes for the names detect_language returns.
LANGUAGE_CODES = {"Kyrgyz": "ky", "Russian": "ru", "English": "en"}


def detect_language_code(text: str) -> str | None:
    """ "ky", "ru", "en" or None (no letters, or as many Latin as Cyrillic ones)."""
    return LANGUAGE_CODES.get(detect_language(text) or "")
