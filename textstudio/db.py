"""Модель соединений, версия схемы и начальное заполнение базы TextStudio."""

from contextlib import contextmanager
from hashlib import pbkdf2_hmac
from hmac import compare_digest
from pathlib import Path
from secrets import token_bytes
import sqlite3
from time import monotonic, sleep


SCHEMA_VERSION = 2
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
            self._initialize_schema(connection)
            self._enable_wal(connection)
        if demo:
            self._seed_demo()
        return self

    def _initialize_schema(self, connection):
        # Параметр действует на это соединение и меняется только до начала транзакции.
        # При замене родительской таблицы отключаем каскады и проверяем все связи перед фиксацией.
        connection.execute("PRAGMA foreign_keys = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self._create_schema(connection)
            elif version == 1:
                self._migrate_generation_ids(connection)
            elif version != SCHEMA_VERSION:
                raise RuntimeError(f"Версия схемы {version} не поддерживается приложением.")
            if version != SCHEMA_VERSION:
                if connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                    raise RuntimeError("После обновления база имеет неверную версию схемы.")
                if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise RuntimeError("База содержит нарушенные внешние связи. Обновление отменено.")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.execute("PRAGMA foreign_keys = ON")

    def _create_schema(self, connection):
        # executescript фиксирует ранее открытую транзакцию. Выполняем команды по одной,
        # чтобы блокировка, чтение версии и создание схемы были одной операцией.
        pending = ""
        with self.schema_path.open(encoding="utf-8-sig") as schema:
            for line in schema:
                pending += line
                if sqlite3.complete_statement(pending):
                    connection.execute(pending)
                    pending = ""
        if pending.strip():
            connection.execute(pending)

    @staticmethod
    def _migrate_generation_ids(connection):
        """Переносит тексты и сохраняет идентификаторы, доступные в старых ссылках и журнале."""
        old_table = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'generations'"
        ).fetchone()
        old_name = "CREATE TABLE generations"
        old_key = "id INTEGER PRIMARY KEY,"
        if old_table is None or not old_table["sql"].startswith(old_name) or old_key not in old_table["sql"]:
            raise RuntimeError("Таблица текстов не соответствует ожидаемой схеме версии 1.")
        indexes_and_triggers = connection.execute(
            """SELECT sql FROM sqlite_master WHERE tbl_name = 'generations'
               AND type IN ('index', 'trigger') AND sql IS NOT NULL ORDER BY rowid"""
        ).fetchall()
        highest_id = connection.execute(
            """SELECT MAX(
                   COALESCE((SELECT MAX(id) FROM generations), 0),
                   COALESCE((SELECT MAX(target_id) FROM audit_log
                             WHERE target_type = 'generation' AND TYPEOF(target_id) = 'integer'), 0),
                   0
               )"""
        ).fetchone()[0]
        # Схема исходной таблицы даёт тот же порядок столбцов и сохраняет все ограничения.
        definition = old_table["sql"].replace(old_name, "CREATE TABLE generations_v2", 1)
        definition = definition.replace(old_key, "id INTEGER PRIMARY KEY AUTOINCREMENT,", 1)
        connection.execute(definition)
        connection.execute("INSERT INTO generations_v2 SELECT * FROM generations")
        connection.execute("DROP TABLE generations")
        connection.execute("PRAGMA legacy_alter_table = ON")
        try:
            connection.execute("ALTER TABLE generations_v2 RENAME TO generations")
        finally:
            connection.execute("PRAGMA legacy_alter_table = OFF")
        for entry in indexes_and_triggers:
            connection.execute(entry["sql"])
        # В старой базе мог остаться только журнал удалённых текстов. В этом случае
        # INSERT при копировании не создаст запись в sqlite_sequence.
        updated = connection.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = 'generations'", (highest_id,))
        if not updated.rowcount:
            connection.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('generations', ?)", (highest_id,))
        connection.execute("PRAGMA user_version = 2")

    @staticmethod
    def _enable_wal(connection):
        # При одновременном запуске второй процесс может ещё заканчивать настройку базы.
        deadline = monotonic() + 5
        while True:
            try:
                connection.execute("PRAGMA journal_mode = WAL").fetchone()
                return
            except sqlite3.OperationalError as error:
                busy = (error.sqlite_errorcode & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                if not busy or monotonic() >= deadline:
                    raise
                sleep(0.05)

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
