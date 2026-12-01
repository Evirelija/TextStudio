"""Модель соединений, версия схемы и начальное заполнение базы TextStudio."""

from contextlib import contextmanager
from hashlib import pbkdf2_hmac
from hmac import compare_digest
from pathlib import Path
from secrets import token_bytes
import sqlite3


SCHEMA_VERSION = 1
PASSWORD_ITERATIONS = 600_000
MAX_PASSWORD_LENGTH = 128
DEMO_ACCOUNTS = (
    ("admin", "Администратор платформы", "admin@example.invalid", "AdminDemo!2026", "admin"),
    ("manager", "Менеджер контента", "manager@example.invalid", "ManagerDemo!2026", "manager"),
    ("client", "Пользователь платформы", "client@example.invalid", "ClientDemo!2026", "client"),
)
DEMO_TEMPLATES = (
    (
        "Анонс проекта",
        "Черновик публикации о цели проекта и его преимуществах для аудитории.",
        "Команда представляет проект: какую задачу он решает и какой результат получит читатель?",
        "marketing",
    ),
    (
        "Обзор технологии",
        "Структура для объяснения нового инструмента на простом примере.",
        "Объясните назначение технологии, типичный сценарий применения и условия внедрения.",
        "technology",
    ),
    (
        "Введение к уроку",
        "Вопрос для обсуждения, учебная цель и пример практического задания.",
        "Соедините знакомую учащимся задачу с новой темой урока и предложите упражнение.",
        "education",
    ),
)
DEMO_DOCUMENTS = {
    "заметки-редактора.txt": (
        "Редактор согласует тему и ожидаемый результат до написания черновика. "
        "Каждое предложение должно передавать одну понятную мысль. "
        "Абзац начинается с главной мысли, а следующие предложения развивают её. "
        "Перед публикацией редактор проверяет факты, имена, даты и числовые значения. "
        "При проверке текст читают вслух, чтобы обнаружить повторы и сложные конструкции. "
        "Удачный заголовок помогает читателю быстро понять назначение материала."
    ),
    "проектная-неделя.txt": (
        "Команда начинает неделю с короткого обсуждения задач и сроков. "
        "Участники распределяют обязанности и записывают решения в общем документе. "
        "На встрече команда показывает черновую версию и собирает вопросы участников. "
        "Автор отвечает на вопросы и объясняет, какие замечания уже учтены. "
        "В конце недели руководитель сверяет результат с первоначальной задачей. "
        "После обсуждения команда сохраняет замечания для следующего рабочего цикла."
    ),
}


def make_password_hash(password):
    """Возвращает хеш с независимой случайной солью и параметром для смены стоимости."""
    salt = token_bytes(16)
    key = pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${key.hex()}"


def verify_password(password, encoded):
    """Проверяет строку пароля, включая корректность сохранённого формата."""
    if not isinstance(password, str) or len(password) > MAX_PASSWORD_LENGTH:
        return False
    try:
        algorithm, iterations, salt_hex, key_hex = encoded.split("$")
        rounds = int(iterations)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(key_hex)
        if algorithm != "pbkdf2_sha256" or not 100_000 <= rounds <= 2_000_000:
            return False
        if len(salt) != 16 or len(expected) != 32:
            return False
        key = pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    except (AttributeError, TypeError, ValueError):
        return False
    return compare_digest(expected, key)


class Database:
    """Создаёт отдельное SQLite-соединение для каждого обращения к хранилищу."""

    def __init__(self, path, schema_path=None):
        self.path = Path(path).expanduser().resolve()
        default_schema = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
        self.schema_path = Path(schema_path) if schema_path is not None else default_schema

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=5.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        # SQLite применяет эту настройку отдельно на каждом соединении.
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    @contextmanager
    def read(self):
        connection = self.connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def snapshot(self):
        # Все части одной выборки получают согласованное состояние базы.
        with self.read() as connection:
            connection.execute("BEGIN")
            try:
                yield connection
            finally:
                connection.rollback()

    @contextmanager
    def transaction(self):
        # Блокировка до чтения позволяет безопасно назначать номера версий и менять роли.
        with self.read() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def initialize(self, demo=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.read() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_VERSION):
                raise RuntimeError(f"Версия схемы {version} не поддерживается приложением.")
            connection.execute("PRAGMA journal_mode = WAL")
            if version == 0:
                schema = self.schema_path.read_text(encoding="utf-8-sig")
                # executescript открывает свою транзакцию явными командами из этой строки.
                connection.executescript(f"BEGIN IMMEDIATE;\n{schema}\nCOMMIT;")
        if demo:
            self._seed_demo()
        return self

    def _seed_demo(self):
        """Добавляет проверочные учётные записи при первом запуске пустой базы."""
        with self.read() as connection:
            if connection.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                return
        # Хеширование выполняется до захвата блокировки SQLite; состояние проверяется повторно.
        demo_users = [
            (username, name, email, make_password_hash(password), role)
            for username, name, email, password, role in DEMO_ACCOUNTS
        ]
        with self.transaction() as connection:
            if connection.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                return
            connection.executemany(
                "INSERT INTO users (username, display_name, email, password_hash, role) VALUES (?, ?, ?, ?, ?)",
                demo_users,
            )
            ids = dict(connection.execute("SELECT username, id FROM users").fetchall())
            connection.executemany(
                "INSERT INTO preferences (user_id) VALUES (?)",
                ((user_id,) for user_id in ids.values()),
            )
            connection.execute(
                "INSERT INTO projects (owner_id, name, description) VALUES (?, ?, ?)",
                (ids["client"], "Демонстрационный проект", "Рабочая область для пробных черновиков."),
            )
            connection.executemany(
                """INSERT INTO templates (owner_id, name, description, prompt, genre, shared)
                   VALUES (?, ?, ?, ?, ?, 1)""",
                ((ids["manager"], *template) for template in DEMO_TEMPLATES),
            )
            dataset = connection.execute(
                "INSERT INTO datasets (owner_id, name, description) VALUES (?, ?, ?)",
                (ids["client"], "Редакторские заметки", "Небольшая учебная выборка на русском языке."),
            )
            connection.executemany(
                """INSERT INTO dataset_documents (dataset_id, filename, content, character_count)
                   VALUES (?, ?, ?, ?)""",
                ((dataset.lastrowid, name, content, len(content)) for name, content in DEMO_DOCUMENTS.items()),
            )
            connection.execute(
                """INSERT INTO model_profiles (owner_id, name, genre, length, temperature, description)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (ids["client"], "Короткий черновик", "general", 55, 0.75, "Быстрый первый вариант текста."),
            )
            connection.execute(
                "INSERT INTO audit_log (action, target_type, details) VALUES (?, ?, ?)",
                ("demo.initialize", "database", "Созданы три учебные учётные записи."),
            )

    def backup(self, destination):
        """Создаёт самостоятельную копию SQLite, включая данные из журнала WAL."""
        output_path = Path(destination).resolve()
        if output_path == self.path:
            raise ValueError("Путь копии базы должен отличаться от пути открытой базы.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.read() as source:
            target = sqlite3.connect(output_path)
            try:
                source.backup(target)
                target.execute("PRAGMA journal_mode = DELETE")
            finally:
                target.close()
        return output_path
