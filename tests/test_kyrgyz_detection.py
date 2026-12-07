import json
from pathlib import Path

import pytest

from document_search.generation import detect_language
from document_search.language import language_scores


@pytest.mark.parametrize(
    "question",
    [
        "Саламатсызбы! Ноутбукка кепилдик канча убакытка берилет?",  # no ң/ө/ү
        "Бишкекке жеткирүү канча турат?".replace("ү", "у"),  # the letter typed as Russian у
        "Заказды кантип кайтарсам болот?",
        "Накталай акча менен төлөсө болобу?".replace("ө", "о"),
        "Буйрутма качан келет?",
        "Дүкөн кайда жайгашкан?".replace("ү", "у").replace("ө", "о"),
        "Рахмат, дагы бир суроо: кандай кепилдик бар?",
        "КАНЧА ТУРАТ?",  # case-insensitive
        "Өргүү канча күн?",  # the Kyrgyz letters still decide first
    ],
)
def test_kyrgyz_without_special_letters(question):
    assert detect_language(question) == "Kyrgyz"


@pytest.mark.parametrize(
    "question",
    [
        "Сколько стоит доставка в Ош?",
        "Можно ли вернуть товар, если я уже открыл упаковку?",
        (
            "Здравствуйте! Я заказал ноутбук на прошлой неделе, курьер так и не приехал, "
            "а в личном кабинете статус заказа до сих пор «в обработке». Подскажите, "
            "пожалуйста, когда ждать доставку и можно ли получить компенсацию за задержку?"
        ),
        # Mostly Cyrillic: the script count (unchanged) decides Russian vs English.
        "Подойдёт ли оригинальная зарядка USB-C к моему ноутбуку MacBook?",
        "Работает ли оплата через Visa и Mastercard в приложении iOS?",
        "Жокей выиграл скачки, а менеджер Болот кайдановски не знал об этом.",  # word boundaries
        "Канчаловский снял новый фильм.",
    ],
)
def test_russian_has_no_false_kyrgyz(question):
    assert detect_language(question) == "Russian"


@pytest.mark.parametrize(
    "question",
    [
        "How much is delivery to Osh?",
        "Can I return opened headphones?",
        "Does the warranty cover a cracked screen on my iPhone 15?",
    ],
)
def test_english(question):
    assert detect_language(question) == "English"


# --- the eval set and the LLM-evaluation replies --------------------------------


_EVAL_SET = Path(__file__).resolve().parents[1] / "data" / "eval" / "eval_set.json"
_NAMES = {"ru": "Russian", "en": "English", "ky": "Kyrgyz"}
_EVAL_QUESTIONS = [
    (item["question"], _NAMES[item.get("q_lang", "ru")])
    for item in json.loads(_EVAL_SET.read_text(encoding="utf-8"))
]


@pytest.mark.parametrize("question, language", _EVAL_QUESTIONS)
def test_every_eval_question_gets_its_language(question, language):
    assert detect_language(question) == language


def test_eval_set_covers_all_three_languages():
    assert {language for _, language in _EVAL_QUESTIONS} == {"Kyrgyz", "Russian", "English"}


@pytest.mark.parametrize(
    "text",
    [
        # Questions the old detector sent to Russian (docs/EVALUATION.md, LLM-level).
        "Иш куну саат канчада башталат?",
        "Тушку тамакка компенсация беришеби?",
        # Kyrgyz model replies the old detector flagged as Russian (docs/LLM_EVAL_ANSWERS.md).
        "Ооба, кызматкерлер англис тили боюнча сабактарды акысыз катыша алышат.",
        "Берилген документтерде бул тууралуу маалымат камтылган эмес.",
        "Берилген документтерде бул суроого жооп жок.",
        # Kyrgyz document sentences with ң/ө/ү typed as н/о/у.
        "Жумушчу кун саат 9:00до башталып, 18:00до аяктайт.",
        "Кыргыз Республикасынын мамлекеттик майрам кундорундо кенсе иштебейт.",
        "Медициналык камсыздандыруу",
        "Жумушчу компьютерлер",
    ],
)
def test_kyrgyz_found_by_scoring(text):
    assert detect_language(text) == "Kyrgyz"


@pytest.mark.parametrize(
    "text",
    [
        # One weak Kyrgyz-looking cue each: never enough on its own.
        "Доллар",
        "Ленин",
        "Кролик",
        "Кооператив",
        "Мегабайт",
        "Сайт компании",
        "Лидеры рынка",
        "Айгуль Жыпарова",
        # Kyrgyz names and places inside Russian text.
        "Дорога в Бишкек через Чолпон-Ата и Иссык-Куль",
        "Занятия по английскому и кыргызскому языку",
        "Суточные за границей составляют 3 500 сом в день.",
        "Служба безопасности проверяет компьютеры каждую неделю.",
    ],
)
def test_russian_with_kyrgyz_looking_words_stays_russian(text):
    assert detect_language(text) == "Russian"


def test_language_scores_explain_the_decision():
    assert language_scores("Иш куну саат канчада башталат?")[0] >= 4
    kyrgyz, russian = language_scores("Можно ли разделить отпуск на части?")
    assert russian > kyrgyz
