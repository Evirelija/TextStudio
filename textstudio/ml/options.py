"""Ограничения и настройки генерации, используемые на границе модели."""

from dataclasses import dataclass
from math import isfinite


DOMAINS = {
    "general": "Универсальный",
    "business": "Деловой",
    "education": "Образование",
    "technology": "Технологии",
    "marketing": "Маркетинг",
}

DOMAIN_DETAILS = {
    "general": "Самоорганизация, городская среда, досуг и повседневные задачи.",
    "business": "Планирование проекта, процессы, обсуждения и работа команды.",
    "education": "Обучение, практика, обратная связь и самостоятельная подготовка.",
    "technology": "Данные, надёжность, резервные копии и развитие приложений.",
    "marketing": "Потребности аудитории, запуск продукта и оценка коммуникаций.",
}

MAX_PROMPT_CHARS = 500
MAX_SEED = 2_147_483_647


class ModelError(ValueError):
    """Ошибка входных данных или состояния локальной модели."""


def validate_domain(domain):
    if not isinstance(domain, str) or domain not in DOMAINS:
        raise ModelError("Выберите один из доступных тематических корпусов.")
    return domain


def bounded_integer(value, lower, upper, label):
    # bool является подтипом int, однако двоичное значение здесь неоднозначно.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(f"{label}: требуется целое число.")
    if value < lower or value > upper:
        raise ModelError(f"{label}: допустимы значения от {lower} до {upper}.")
    return value


def validate_temperature(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError("Температура: требуется число.")
    if not isfinite(value) or not 0.2 <= value <= 2:
        raise ModelError("Температура: допустимы значения от 0,2 до 2.")
    return float(value)


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    domain: str = "general"
    order: int = 3
    temperature: float = 0.85
    top_k: int = 18
    max_words: int = 95
    seed: int | None = None

    def __post_init__(self):
        validate_domain(self.domain)
        bounded_integer(self.order, 2, 5, "Порядок n-грамм")
        object.__setattr__(self, "temperature", validate_temperature(self.temperature))
        bounded_integer(self.top_k, 1, 80, "Параметр top-k")
        bounded_integer(self.max_words, 20, 300, "Лимит слов")
        if self.seed is not None:
            bounded_integer(self.seed, 0, MAX_SEED, "Начальное число")


def normalize_prompt(prompt):
    if not isinstance(prompt, str):
        raise ModelError("Введите тему или начало текста.")
    normalized = " ".join(prompt.split())
    if not normalized:
        raise ModelError("Введите тему или начало текста.")
    if len(normalized) > MAX_PROMPT_CHARS:
        raise ModelError(f"Запрос должен содержать не более {MAX_PROMPT_CHARS} символов.")
    if not any(character.isalnum() for character in normalized):
        raise ModelError("Добавьте в запрос хотя бы одну букву или цифру.")
    return normalized
