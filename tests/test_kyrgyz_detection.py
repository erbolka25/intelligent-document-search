import pytest

from document_search.generation import detect_language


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


# Regression: inputs the LLM evaluation (docs/EVALUATION.md, PR #3) saw detected as Russian.
@pytest.mark.parametrize(
    "text",
    [
        "Иш куну саат канчада башталат?",  # stem + case suffix: канча-да
        "Тушку тамакка компенсация беришеби?",  # question particle -би
        "Ооба, кызматкерлер англис тили боюнча сабактарды акысыз катыша алышат.",
        "Берилген документтерде бул тууралуу маалымат камтылган эмес.",
        "Берилген документтерде бул суроого жооп жок.",
        "Эмнеге маалыматты бербейсиз?",
        "Кайсыга кайрылсам болот?",
        "Кечинде келесизби?",
    ],
)
def test_kyrgyz_stems_and_particles(text):
    assert detect_language(text) == "Kyrgyz"


@pytest.mark.parametrize(
    "text",
    [
        "Во сколько начинается рабочий день?",
        "Положена ли компенсация за обед?",
        "Да, сотрудники могут бесплатно посещать занятия по английскому языку.",
        "В предоставленных документах нет информации об этом.",
        "Чтобы сдать пробу, возьмите особую справку и рыбы для кошки.",
        "Арабы и грибы были слабы после борьбы, судьбы и службы.",
        "Мы получили ответ на вопрос о сроках поставки.",
        "Коллеги из отдела кадров ответили, что информации нет.",
    ],
)
def test_ordinary_russian_stays_russian(text):
    assert detect_language(text) == "Russian"
