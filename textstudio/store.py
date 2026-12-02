"""Проверки и операции предметной области, общие для интерфейса и тестов."""

from collections.abc import Mapping
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import re
import sqlite3
import unicodedata

from .db import MAX_PASSWORD_LENGTH, make_password_hash, verify_password
from .ml.corpus import validate_corpus_capacity
from .ml.options import ModelError


GENRES = frozenset({"general", "business", "education", "technology", "marketing"})
ROLES = frozenset({"admin", "manager", "client"})
THEMES = frozenset({"light", "dark", "system"})
EXPORT_FORMATS = frozenset({"docx", "xlsx", "txt", "csv", "json"})
PROJECT_STATES = frozenset({"active", "archived"})
MAX_DOCUMENTS = 30
MAX_DOCUMENT_LENGTH = 250_000
MAX_DATASET_LENGTH = 1_000_000
INTEGER_MAX = (1 << 63) - 1
USER_FIELDS = "id, username, display_name, email, role, active, session_version, created_at, last_login_at"
_USERNAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{2,39}$")
_EMAIL = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_DUMMY_HASH = "pbkdf2_sha256$600000$00000000000000000000000000000000$" + "00" * 32


class AppError(Exception):
    """Ошибка, которую можно показать пользователю."""


class ValidationError(AppError):
    """Значение не соответствует ограничениям формы."""


class NotFound(AppError):
    """Запись отсутствует или находится за пределами доступной области."""


class AccessDenied(AppError):
    """У вызывающей учётной записи нет нужной роли."""


class Conflict(AppError):
    """Операция нарушает уникальность или оставляет систему без администратора."""


class AuthError(AppError):
    """Учётные данные не прошли проверку."""


def _text(value, label, limit, *, required=False):
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValidationError(f"Поле «{label}» должно содержать текст.")
    value = unicodedata.normalize("NFC", value).strip()
    if any(unicodedata.category(character) == "Cc" and character not in "\r\n\t" for character in value):
        raise ValidationError(f"Поле «{label}» содержит недопустимый символ.")
    if required and not value:
        raise ValidationError(f"Заполните поле «{label}».")
    if len(value) > limit:
        raise ValidationError(f"Поле «{label}» допускает до {limit} символов.")
    return value


def _choice(value, label, allowed):
    if not isinstance(value, str) or value not in allowed:
        raise ValidationError(f"Выберите допустимое значение поля «{label}».")
    return value


def _integer(value, label, minimum, maximum, *, optional=False):
    if optional and value in (None, ""):
        return None
    try:
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(f"Поле «{label}» должно содержать целое число.") from error
    if not minimum <= result <= maximum:
        raise ValidationError(f"Поле «{label}» допускает числа от {minimum} до {maximum}.")
    return result


def _number(value, label, minimum, maximum, *, optional=False):
    if optional and value in (None, ""):
        return None
    try:
        if isinstance(value, bool):
            raise ValueError
        normalized = value.replace(",", ".") if isinstance(value, str) else value
        result = float(normalized)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValidationError(f"Поле «{label}» должно содержать число.") from error
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ValidationError(f"Поле «{label}» допускает числа от {minimum} до {maximum}.")
    return result


def _flag(value):
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "on", "yes"}:
            return True
        if normalized in {"", "0", "false", "off", "no"}:
            return False
    elif value in (None, False, True):
        return bool(value)
    raise ValidationError("Переключатель содержит неизвестное значение.")


def _identifier(value, *, optional=False):
    return _integer(value, "Идентификатор", 1, INTEGER_MAX, optional=optional)


def _username(value):
    value = _text(value, "Логин", 40, required=True)
    if not _USERNAME.fullmatch(value):
        raise ValidationError("Логин содержит 3–40 латинских букв, цифр, точек, дефисов или подчёркиваний.")
    return value.lower()


def _email(value):
    value = _text(value, "Электронная почта", 180)
    if value and not _EMAIL.fullmatch(value):
        raise ValidationError("Введите адрес электронной почты в формате name@example.com.")
    return value


def _password(value):
    if not isinstance(value, str) or not 10 <= len(value) <= MAX_PASSWORD_LENGTH:
        raise ValidationError(f"Пароль должен содержать от 10 до {MAX_PASSWORD_LENGTH} символов.")
    return value


def _parameters(values):
    return {
        "genre": _choice(values.get("genre", "general"), "Жанр", GENRES),
        "length": _integer(values.get("length", 95), "Длина", 20, 300),
        "temperature": _number(values.get("temperature", 0.85), "Температура", 0.2, 2.0),
        "order": _integer(values.get("order", 3), "Порядок модели", 2, 5),
        "top_k": _integer(values.get("top_k", 18), "Предел вариантов", 1, 80),
        "seed": _integer(values.get("seed"), "Начальное число", 0, 2_147_483_647, optional=True),
    }


def _metric_json(value):
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValidationError("Метрики должны содержать именованные значения.")
    try:
        result = json.dumps(dict(value), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as error:
        raise ValidationError("Не удалось записать вычисленные метрики.") from error
    if len(result) > 64_000:
        raise ValidationError("Набор вычисленных метрик слишком велик.")
    return result


def _rows(cursor):
    return [dict(row) for row in cursor]


def _tag_state(labels):
    # Метки редактируются отдельно от истории текста. Снимок не зависит от их порядка.
    serialized = json.dumps(sorted(labels), ensure_ascii=False)
    return sha256(serialized.encode("utf-8")).hexdigest()


def _search_key(text):
    return unicodedata.normalize("NFC", text).casefold()


def _find(connection, statement, parameters, label):
    result = connection.execute(statement, parameters).fetchone()
    if result is None:
        raise NotFound(f"{label} не найдено или недоступно.")
    return dict(result)


def _audit(connection, actor_id, action, target_type, target_id=None, details=""):
    connection.execute(
        """INSERT INTO audit_log (actor_id, action, target_type, target_id, details)
           VALUES (?, ?, ?, ?, ?)""",
        (actor_id, action, target_type, target_id, details),
    )


@contextmanager
def _unique(message):
    try:
        yield
    except sqlite3.IntegrityError as error:
        if error.sqlite_errorcode in {sqlite3.SQLITE_CONSTRAINT_UNIQUE, sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY}:
            raise Conflict(message) from error
        raise


class Store:
    """Граница доступа к данным: каждая операция знает владельца записи."""

    def __init__(self, db):
        self.db = db

    def get_user(self, user_id):
        with self.db.read() as connection:
            row = connection.execute(f"SELECT {USER_FIELDS} FROM users WHERE id = ?", (_identifier(user_id),)).fetchone()
            return dict(row) if row is not None else None

    def bootstrap_admin(self, username, password, display_name="Администратор"):
        login = _username(username)
        name = _text(display_name, "Имя", 100, required=True)
        password_hash = make_password_hash(_password(password))
        with self.db.transaction() as connection:
            if connection.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                raise Conflict("Первоначальный администратор уже назначен.")
            inserted = connection.execute(
                "INSERT INTO users (username, display_name, password_hash, role) VALUES (?, ?, ?, 'admin')",
                (login, name, password_hash),
            )
            user_id = inserted.lastrowid
            connection.execute("INSERT INTO preferences (user_id) VALUES (?)", (user_id,))
            _audit(connection, user_id, "user.bootstrap", "user", user_id, login)
        return self.get_user(user_id)

    def authenticate(self, username, password):
        login = _text(username, "Логин", 40).lower()
        with self.db.read() as connection:
            candidate = connection.execute(
                "SELECT id, active, password_hash FROM users WHERE username = ?",
                (login,),
            ).fetchone()
        # Для неизвестного пользователя вычисляем контрольный хеш той же сложности.
        expected = candidate["password_hash"] if candidate is not None else _DUMMY_HASH
        matches = verify_password(password, expected)
        user = None
        with self.db.transaction() as connection:
            if matches and candidate is not None and candidate["active"]:
                # Между чтением и проверкой администратор мог изменить пароль или статус.
                update = connection.execute(
                    """UPDATE users SET last_login_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                       WHERE id = ? AND active = 1 AND password_hash = ? AND username = ?""",
                    (candidate["id"], expected, login),
                )
                if update.rowcount:
                    user = _find(connection, f"SELECT {USER_FIELDS} FROM users WHERE id = ?", (candidate["id"],), "Пользовательское имя")
                    _audit(connection, user["id"], "session.login", "user", user["id"])
            if user is None:
                actor_id = candidate["id"] if candidate is not None else None
                _audit(connection, actor_id, "session.denied", "user", actor_id, login)
        if user is None:
            raise AuthError("Не удалось войти. Проверьте логин и пароль.")
        return user

    def logout(self, user):
        with self.db.transaction() as connection:
            _audit(connection, user["id"], "session.logout", "user", user["id"])

    def update_profile(self, user, values):
        display_name = _text(values.get("display_name", user["display_name"]), "Имя", 100, required=True)
        email = _email(values.get("email", user["email"]))
        with self.db.transaction() as connection:
            connection.execute(
                "UPDATE users SET display_name = ?, email = ? WHERE id = ?",
                (display_name, email, user["id"]),
            )
            _audit(connection, user["id"], "profile.update", "user", user["id"])
        return self.get_user(user["id"])

    def change_password(self, user, current_password, new_password):
        validated = _password(new_password)
        with self.db.read() as connection:
            record = _find(connection, "SELECT password_hash FROM users WHERE id = ?", (user["id"],), "Пользовательское имя")
        old_hash = record["password_hash"]
        if not verify_password(current_password, old_hash):
            raise AuthError("Текущий пароль введён неверно.")
        if current_password == validated:
            raise ValidationError("Новый пароль должен отличаться от текущего.")
        replacement = make_password_hash(validated)
        with self.db.transaction() as connection:
            updated = connection.execute(
                """UPDATE users SET password_hash = ?, session_version = session_version + 1
                   WHERE id = ? AND active = 1 AND password_hash = ?""",
                (replacement, user["id"], old_hash),
            )
            if not updated.rowcount:
                raise Conflict("Данные входа изменились. Повторите операцию после входа.")
            _audit(connection, user["id"], "profile.password", "user", user["id"])
        return self.get_user(user["id"])

    def get_settings(self, user):
        with self.db.read() as connection:
            return _find(
                connection,
                "SELECT theme, default_genre, default_length, default_temperature, default_order, default_top_k FROM preferences WHERE user_id = ?",
                (user["id"],),
                "Меню настроек",
            )

    def update_settings(self, user, values):
        previous = self.get_settings(user)
        supplied = {**previous, **values}
        theme = _choice(supplied["theme"], "Тема оформления", THEMES)
        defaults = _parameters({
            "genre": supplied["default_genre"],
            "length": supplied["default_length"],
            "temperature": supplied["default_temperature"],
            "order": supplied["default_order"],
            "top_k": supplied["default_top_k"],
        })
        with self.db.transaction() as connection:
            connection.execute(
                """UPDATE preferences SET theme = ?, default_genre = ?, default_length = ?,
                       default_temperature = ?, default_order = ?, default_top_k = ? WHERE user_id = ?""",
                (theme, defaults["genre"], defaults["length"], defaults["temperature"], defaults["order"], defaults["top_k"], user["id"]),
            )
            _audit(connection, user["id"], "preferences.update", "user", user["id"])
        return self.get_settings(user)

    @staticmethod
    def _require_admin(user):
        if user["role"] != "admin":
            raise AccessDenied("Эта операция доступна администратору.")

    def list_users(self, user):
        self._require_admin(user)
        with self.db.read() as connection:
            return _rows(connection.execute(f"SELECT {USER_FIELDS} FROM users ORDER BY username"))

    def get_admin_user(self, user, user_id):
        self._require_admin(user)
        record = self.get_user(user_id)
        if record is None:
            raise NotFound("Такой учётной записи нет.")
        return record

    def save_user(self, user, values, user_id=None):
        self._require_admin(user)
        previous = self.get_admin_user(user, user_id) if user_id is not None else {}
        supplied = {**previous, **values}
        login = _username(supplied.get("username"))
        name = _text(supplied.get("display_name"), "Имя", 100, required=True)
        email = _email(supplied.get("email"))
        role = _choice(supplied.get("role", "client"), "Роль", ROLES)
        active = _flag(supplied.get("active", True))
        password = values.get("password")
        password_hash = make_password_hash(_password(password)) if password or user_id is None else None
        with _unique("Учётная запись с таким логином уже существует."), self.db.transaction() as connection:
            # Роль заново проверяется под блокировкой, чтобы параллельный запрос не обошёл отзыв прав.
            actor = _find(connection, "SELECT role, active FROM users WHERE id = ?", (user["id"],), "Пользовательское имя")
            self._require_admin(actor)
            if not actor["active"]:
                raise AccessDenied("Эта учётная запись заблокирована.")
            if user_id is None:
                inserted = connection.execute(
                    """INSERT INTO users (username, display_name, email, role, active, password_hash)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (login, name, email, role, active, password_hash),
                )
                user_id = inserted.lastrowid
                connection.execute("INSERT INTO preferences (user_id) VALUES (?)", (user_id,))
                action = "user.create"
            else:
                user_id = _identifier(user_id)
                current = _find(connection, "SELECT username, role, active FROM users WHERE id = ?", (user_id,), "Пользовательское имя")
                self._validate_role_change(connection, user["id"], user_id, current, role, active)
                revoke = login != current["username"] or role != current["role"] or active != bool(current["active"]) or password_hash is not None
                connection.execute(
                    """UPDATE users SET username = ?, display_name = ?, email = ?, role = ?, active = ?,
                           password_hash = COALESCE(?, password_hash), session_version = session_version + ? WHERE id = ?""",
                    (login, name, email, role, active, password_hash, int(revoke), user_id),
                )
                action = "user.update"
            _audit(connection, user["id"], action, "user", user_id, f"{login}; {role}; {'доступен' if active else 'заблокирован'}")
        return self.get_user(user_id)

    @staticmethod
    def _validate_role_change(connection, actor_id, user_id, current, role, active):
        if actor_id == user_id and not active:
            raise Conflict("Нельзя заблокировать собственную учётную запись.")
        if current["role"] == "admin" and current["active"] and (role != "admin" or not active):
            other = connection.execute(
                "SELECT 1 FROM users WHERE id != ? AND role = 'admin' AND active = 1 LIMIT 1",
                (user_id,),
            ).fetchone()
            if other is None:
                raise Conflict("В системе должен остаться активный администратор.")

    def list_audit(self, user, limit=100, action=None):
        self._require_admin(user)
        limit = _integer(limit, "Число записей", 1, 500)
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT a.*, u.username, u.display_name FROM audit_log a
                   LEFT JOIN users u ON u.id = a.actor_id
                   WHERE (? IS NULL OR action = ?)
                   ORDER BY a.created_at DESC, a.id DESC LIMIT ?""",
                (action, action, limit),
            ))

    # Работа с личными коллекциями и общими шаблонами.

    def list_projects(self, user, status=None):
        if status:
            status = _choice(status, "Состояние проекта", PROJECT_STATES)
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT p.*, (SELECT COUNT(*) FROM generations g WHERE g.project_id = p.id) AS generation_count
                   FROM projects p WHERE owner_id = ? AND (? IS NULL OR status = ?)
                   ORDER BY status, updated_at DESC, id DESC""",
                (user["id"], status or None, status or None),
            ))

    def get_project(self, user, project_id):
        with self.db.read() as connection:
            return _find(
                connection,
                """SELECT p.*, (SELECT COUNT(*) FROM generations g WHERE g.project_id = p.id) AS generation_count
                   FROM projects p WHERE id = ? AND owner_id = ?""",
                (_identifier(project_id), user["id"]),
                "Рабочее пространство",
            )

    def save_project(self, user, values, project_id=None):
        owner_id = user["id"]
        with _unique("У вас уже есть проект с таким названием."), self.db.transaction() as connection:
            previous = self._owned(connection, "projects", project_id, owner_id) if project_id is not None else {}
            supplied = {**previous, **values}
            name = _text(supplied.get("name"), "Название проекта", 120, required=True)
            description = _text(supplied.get("description"), "Описание проекта", 2500)
            status = _choice(supplied.get("status", "active"), "Состояние проекта", PROJECT_STATES)
            if project_id is None:
                inserted = connection.execute(
                    "INSERT INTO projects (owner_id, name, description, status) VALUES (?, ?, ?, ?)",
                    (owner_id, name, description, status),
                )
                project_id = inserted.lastrowid
                action = "project.create"
            else:
                connection.execute(
                    """UPDATE projects SET name = ?, description = ?, status = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ? AND owner_id = ?""",
                    (name, description, status, project_id, owner_id),
                )
                action = "project.update"
            _audit(connection, owner_id, action, "project", project_id)
        return self.get_project(user, project_id)

    def delete_project(self, user, project_id):
        # Связь удаляется согласно схеме, тексты и их история остаются в журнале генераций.
        with self.db.transaction() as connection:
            self._owned(connection, "projects", project_id, user["id"])
            connection.execute("DELETE FROM projects WHERE id = ?", (_identifier(project_id),))
            _audit(connection, user["id"], "project.delete", "project", project_id)

    def list_templates(self, user):
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT t.*, u.display_name AS owner_name FROM templates t
                   JOIN users u ON u.id = t.owner_id
                   WHERE t.owner_id = ? OR t.shared = 1
                   ORDER BY t.owner_id != ?, t.updated_at DESC, t.id DESC""",
                (user["id"], user["id"]),
            ))

    def get_template(self, user, template_id):
        with self.db.read() as connection:
            return self._visible_template(connection, _identifier(template_id), user["id"])

    def save_template(self, user, values, template_id=None):
        owner_id = user["id"]
        with _unique("У вас уже есть шаблон с таким названием."), self.db.transaction() as connection:
            previous = self._owned(connection, "templates", template_id, owner_id) if template_id is not None else {}
            supplied = {**previous, **values}
            name = _text(supplied.get("name"), "Название шаблона", 120, required=True)
            description = _text(supplied.get("description"), "Описание шаблона", 2000)
            prompt = _text(supplied.get("prompt"), "Промпт шаблона", 4000, required=True)
            genre = _choice(supplied.get("genre", "general"), "Жанр", GENRES)
            shared = _flag(supplied.get("shared", False))
            if shared:
                creator = _find(connection, "SELECT role, active FROM users WHERE id = ?", (owner_id,), "Пользовательское имя")
                if not creator["active"] or creator["role"] not in {"manager", "admin"}:
                    raise AccessDenied("Публиковать общие шаблоны может менеджер или администратор.")
            if template_id is None:
                inserted = connection.execute(
                    """INSERT INTO templates (owner_id, name, description, prompt, genre, shared)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (owner_id, name, description, prompt, genre, shared),
                )
                template_id = inserted.lastrowid
                action = "template.create"
            else:
                connection.execute(
                    """UPDATE templates SET name = ?, description = ?, prompt = ?, genre = ?, shared = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ? AND owner_id = ?""",
                    (name, description, prompt, genre, shared, template_id, owner_id),
                )
                action = "template.update"
            visibility = "общий" if shared else "личный"
            _audit(connection, owner_id, action, "template", template_id, visibility)
        return self.get_template(user, template_id)

    def delete_template(self, user, template_id):
        with self.db.transaction() as connection:
            self._owned(connection, "templates", template_id, user["id"])
            connection.execute("DELETE FROM templates WHERE id = ?", (_identifier(template_id),))
            _audit(connection, user["id"], "template.delete", "template", template_id)

    @staticmethod
    def _visible_template(connection, template_id, user_id):
        return _find(
            connection,
            """SELECT t.*, u.display_name AS owner_name FROM templates t
               JOIN users u ON u.id = t.owner_id WHERE t.id = ? AND (t.owner_id = ? OR t.shared = 1)""",
            (template_id, user_id),
            "Шаблонное задание",
        )

    def list_datasets(self, user):
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT d.*, COUNT(f.id) AS document_count, COALESCE(SUM(f.character_count), 0) AS character_count
                   FROM datasets d LEFT JOIN dataset_documents f ON f.dataset_id = d.id
                   WHERE d.owner_id = ? GROUP BY d.id ORDER BY d.updated_at DESC, d.id DESC""",
                (user["id"],),
            ))

    def get_dataset(self, user, dataset_id):
        with self.db.snapshot() as connection:
            dataset = self._owned(connection, "datasets", dataset_id, user["id"])
            documents = _rows(connection.execute(
                """SELECT id, dataset_id, filename, character_count, created_at FROM dataset_documents
                   WHERE dataset_id = ? ORDER BY id""",
                (dataset["id"],),
            ))
            dataset["documents"] = documents
            dataset["document_count"] = len(documents)
            dataset["character_count"] = sum(document["character_count"] for document in documents)
            return dataset

    def save_dataset(self, user, values, dataset_id=None):
        owner_id = user["id"]
        with _unique("У вас уже есть корпус с таким названием."), self.db.transaction() as connection:
            previous = self._owned(connection, "datasets", dataset_id, owner_id) if dataset_id is not None else {}
            supplied = {**previous, **values}
            name = _text(supplied.get("name"), "Название корпуса", 120, required=True)
            description = _text(supplied.get("description"), "Описание корпуса", 2000)
            if dataset_id is None:
                inserted = connection.execute(
                    "INSERT INTO datasets (owner_id, name, description) VALUES (?, ?, ?)",
                    (owner_id, name, description),
                )
                dataset_id = inserted.lastrowid
                action = "dataset.create"
            else:
                connection.execute(
                    """UPDATE datasets SET name = ?, description = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ? AND owner_id = ?""",
                    (name, description, dataset_id, owner_id),
                )
                action = "dataset.update"
            _audit(connection, owner_id, action, "dataset", dataset_id)
        return self.get_dataset(user, dataset_id)

    def delete_dataset(self, user, dataset_id):
        with self.db.transaction() as connection:
            self._owned(connection, "datasets", dataset_id, user["id"])
            connection.execute("DELETE FROM datasets WHERE id = ?", (_identifier(dataset_id),))
            _audit(connection, user["id"], "dataset.delete", "dataset", dataset_id)

    def add_document(self, user, dataset_id, values):
        # Путь из браузера используется только как отображаемое имя, а не как путь записи на диске.
        filename = self._filename(values.get("filename"))
        content = _text(values.get("content"), "Текст документа", MAX_DOCUMENT_LENGTH, required=True)
        owner_id = user["id"]
        with _unique("В этом корпусе уже есть документ с таким именем."), self.db.transaction() as connection:
            dataset = self._owned(connection, "datasets", dataset_id, owner_id)
            total = connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(character_count), 0) FROM dataset_documents WHERE dataset_id = ?",
                (dataset["id"],),
            ).fetchone()
            if total[0] >= MAX_DOCUMENTS:
                raise ValidationError(f"В одном корпусе может быть до {MAX_DOCUMENTS} документов.")
            if total[1] + len(content) > MAX_DATASET_LENGTH:
                raise ValidationError(f"Корпус не может превышать {MAX_DATASET_LENGTH:,} символов.".replace(",", " "))
            # BEGIN IMMEDIATE защищает общую проверку и запись от параллельных импортов.
            previous = connection.execute(
                "SELECT content FROM dataset_documents WHERE dataset_id = ? ORDER BY id", (dataset["id"],),
            )
            candidate_texts = [row["content"] for row in previous]
            candidate_texts.append(content)
            try:
                validate_corpus_capacity(candidate_texts)
            except ModelError as error:
                raise ValidationError(str(error)) from error
            added = connection.execute(
                "INSERT INTO dataset_documents (dataset_id, filename, content, character_count) VALUES (?, ?, ?, ?)",
                (dataset["id"], filename, content, len(content)),
            )
            connection.execute(
                "UPDATE datasets SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
                (dataset["id"],),
            )
            _audit(connection, owner_id, "document.import", "dataset", dataset["id"], filename)
            return _find(connection, "SELECT id, dataset_id, filename, character_count, created_at FROM dataset_documents WHERE id = ?", (added.lastrowid,), "Содержимое документа")

    def get_document(self, user, dataset_id, document_id):
        with self.db.read() as connection:
            return _find(
                connection,
                """SELECT f.* FROM dataset_documents f JOIN datasets d ON d.id = f.dataset_id
                   WHERE f.id = ? AND d.id = ? AND d.owner_id = ?""",
                (_identifier(document_id), _identifier(dataset_id), user["id"]),
                "Содержимое документа",
            )

    def delete_document(self, user, dataset_id, document_id):
        with self.db.transaction() as connection:
            dataset = self._owned(connection, "datasets", dataset_id, user["id"])
            removed = connection.execute(
                "DELETE FROM dataset_documents WHERE dataset_id = ? AND id = ?",
                (dataset["id"], _identifier(document_id)),
            )
            if not removed.rowcount:
                raise NotFound("Документ не найден в этом корпусе.")
            connection.execute(
                "UPDATE datasets SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
                (dataset["id"],),
            )
            _audit(connection, user["id"], "document.delete", "dataset", dataset["id"], str(document_id))

    def dataset_texts(self, user, dataset_id):
        with self.db.snapshot() as connection:
            dataset = self._owned(connection, "datasets", dataset_id, user["id"])
            documents = connection.execute(
                "SELECT content FROM dataset_documents WHERE dataset_id = ? ORDER BY id",
                (dataset["id"],),
            )
            return [row["content"] for row in documents]

    def list_profiles(self, user):
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT *, ngram_order AS 'order' FROM model_profiles WHERE owner_id = ?
                   ORDER BY updated_at DESC, id DESC""",
                (user["id"],),
            ))

    def get_model_profile(self, user, profile_id):
        with self.db.read() as connection:
            profile = self._owned(connection, "model_profiles", profile_id, user["id"])
            profile["order"] = profile.pop("ngram_order")
            return profile

    def save_model_profile(self, user, values, profile_id=None):
        owner_id = user["id"]
        with _unique("У вас уже есть набор настроек с таким названием."), self.db.transaction() as connection:
            previous = self._owned(connection, "model_profiles", profile_id, owner_id) if profile_id is not None else {}
            if previous:
                previous["order"] = previous["ngram_order"]
            supplied = {**previous, **values}
            label = _text(supplied.get("name"), "Название набора настроек", 120, required=True)
            description = _text(supplied.get("description"), "Описание", 1500)
            parameters = _parameters(supplied)
            profile_values = (
                label, description, parameters["genre"], parameters["length"], parameters["temperature"],
                parameters["order"], parameters["top_k"], parameters["seed"],
            )
            if profile_id is None:
                inserted = connection.execute(
                    """INSERT INTO model_profiles (owner_id, name, description, genre, length, temperature,
                           ngram_order, top_k, seed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (owner_id, *profile_values),
                )
                profile_id = inserted.lastrowid
                action = "model_profile.create"
            else:
                connection.execute(
                    """UPDATE model_profiles SET name = ?, description = ?, genre = ?, length = ?, temperature = ?,
                           ngram_order = ?, top_k = ?, seed = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                       WHERE id = ? AND owner_id = ?""",
                    (*profile_values, profile_id, owner_id),
                )
                action = "model_profile.update"
            _audit(connection, owner_id, action, "model_profile", profile_id)
        return self.get_model_profile(user, profile_id)

    def delete_model_profile(self, user, profile_id):
        with self.db.transaction() as connection:
            self._owned(connection, "model_profiles", profile_id, user["id"])
            connection.execute("DELETE FROM model_profiles WHERE id = ?", (_identifier(profile_id),))
            _audit(connection, user["id"], "model_profile.delete", "model_profile", profile_id)

    @staticmethod
    def _owned(connection, resource, record_id, owner_id):
        # Идентификатор таблицы определяется только внутренним списком, значения формы идут параметрами.
        labels = {
            "projects": "Рабочее пространство",
            "templates": "Шаблонное задание",
            "datasets": "Описание корпуса",
            "model_profiles": "Описание набора настроек",
            "generations": "Содержимое текста",
        }
        label = labels[resource]
        return _find(connection, f"SELECT * FROM {resource} WHERE id = ? AND owner_id = ?", (_identifier(record_id), owner_id), label)

    @staticmethod
    def _filename(value):
        safe_value = _text(value, "Имя файла", 240, required=True)
        name = safe_value.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
        if name in {"", ".", ".."} or any(character in name for character in "\r\n\t"):
            raise ValidationError("У файла должно быть корректное имя.")
        return name

    # Журнал текстов и версии: связь с проектом, корпусом и шаблоном остаётся необязательной.

    @staticmethod
    def _generation_query():
        return """SELECT g.*, p.name AS project_name, t.name AS template_name,
                         d.name AS dataset_name, m.name AS profile_name,
                         f.user_id IS NOT NULL AS is_favorite
                  FROM generations g
                  LEFT JOIN projects p ON p.id = g.project_id
                  LEFT JOIN templates t ON t.id = g.template_id
                  LEFT JOIN datasets d ON d.id = g.dataset_id
                  LEFT JOIN model_profiles m ON m.id = g.profile_id
                  LEFT JOIN favorites f ON f.generation_id = g.id AND f.user_id = g.owner_id"""

    @staticmethod
    def _generation_filters(connection, user_id, query, project_id, favorite, genre):
        criteria = ["g.owner_id = ?"]
        bindings = [user_id]
        if project_id not in (None, ""):
            criteria.append("g.project_id = ?")
            bindings.append(_identifier(project_id))
        if genre:
            criteria.append("g.genre = ?")
            bindings.append(_choice(genre, "Жанр", GENRES))
        if favorite:
            criteria.append("""EXISTS (
                SELECT 1 FROM favorites f WHERE f.generation_id = g.id AND f.user_id = g.owner_id
            )""")
        if query:
            # Встроенная SQLite-функция LOWER не приводит кириллицу к общему регистру.
            connection.create_function("text_key", 1, _search_key, deterministic=True)
            criteria.append("""(
                INSTR(text_key(g.title), ?) > 0 OR INSTR(text_key(g.prompt), ?) > 0 OR
                INSTR(text_key(g.content), ?) > 0 OR
                EXISTS (SELECT 1 FROM generation_tags gt JOIN tags ta ON ta.id = gt.tag_id
                        WHERE gt.generation_id = g.id AND INSTR(ta.search_key, ?) > 0)
            )""")
            bindings.extend([_search_key(query)] * 4)
        return " WHERE " + " AND ".join(criteria), bindings

    def _read_generation_page(self, connection, where, bindings, limit, offset=0):
        sql = self._generation_query() + where + " ORDER BY g.updated_at DESC, g.id DESC LIMIT ? OFFSET ?"
        generations = _rows(connection.execute(sql, (*bindings, limit, offset)))
        self._decorate_generations(connection, generations)
        return generations

    def _generation_list(self, connection, user_id, query, project_id, favorite, limit, genre):
        where, bindings = self._generation_filters(connection, user_id, query, project_id, favorite, genre)
        return self._read_generation_page(connection, where, bindings, limit)

    @staticmethod
    def _decorate_generations(connection, generations):
        if not generations:
            return
        for generation in generations:
            generation["order"] = generation.pop("ngram_order")
            generation["is_favorite"] = bool(generation["is_favorite"])
            generation["metrics"] = json.loads(generation["metrics"])
            generation["tags"] = []
        by_id = {generation["id"]: generation for generation in generations}
        places = ",".join("?" for _ in by_id)
        tags = connection.execute(
            f"""SELECT gt.generation_id, t.label FROM generation_tags gt JOIN tags t ON t.id = gt.tag_id
                WHERE gt.generation_id IN ({places}) ORDER BY t.search_key""",
            tuple(by_id),
        )
        for row in tags:
            by_id[row["generation_id"]]["tags"].append(row["label"])

    def list_generations(self, user, query="", project_id=None, favorite=False, limit=100, genre=None):
        query = _text(query, "Поисковая строка", 200)
        limit = _integer(limit, "Число текстов", 1, 250)
        with self.db.snapshot() as connection:
            return self._generation_list(connection, user["id"], query, project_id, favorite, limit, genre)

    def paginate_generations(self, user, query="", project_id=None, favorite=False, genre=None, *, page=1, page_size=25):
        query = _text(query, "Поисковая строка", 200)
        page = _integer(page, "Номер страницы", 1, INTEGER_MAX)
        page_size = _integer(page_size, "Число текстов на странице", 1, 250)
        with self.db.snapshot() as connection:
            where, bindings = self._generation_filters(connection, user["id"], query, project_id, favorite, genre)
            # Счётчик и записи читаются из одного снимка БД с одинаковыми фильтрами.
            total = connection.execute("SELECT COUNT(*) FROM generations g" + where, bindings).fetchone()[0]
            pages = max(1, (total + page_size - 1) // page_size)
            if page > pages:
                raise NotFound("Такой страницы истории нет. Вернитесь к списку текстов и проверьте фильтры.")
            offset = (page - 1) * page_size
            items = self._read_generation_page(connection, where, bindings, page_size, offset)
        return {"items": items, "total": total, "page": page, "pages": pages}

    def get_generation(self, user, generation_id):
        with self.db.snapshot() as connection:
            return self._get_generation(connection, user["id"], _identifier(generation_id))

    def _get_generation(self, connection, owner_id, generation_id):
        generation = _find(
            connection,
            self._generation_query() + " WHERE g.id = ? AND g.owner_id = ?",
            (generation_id, owner_id),
            "Содержимое текста",
        )
        self._decorate_generations(connection, [generation])
        generation["tag_state"] = _tag_state(generation["tags"])
        generation["revisions"] = _rows(connection.execute(
            """SELECT r.*, u.display_name AS editor_name FROM generation_revisions r
               JOIN users u ON u.id = r.editor_id WHERE generation_id = ? ORDER BY version DESC""",
            (generation["id"],),
        ))
        for revision in generation["revisions"]:
            revision["metrics"] = json.loads(revision["metrics"])
        generation["version"] = generation["revisions"][0]["version"] if generation["revisions"] else 0
        feedback = connection.execute(
            "SELECT rating, comment, updated_at FROM feedback WHERE generation_id = ? AND user_id = ?",
            (generation["id"], owner_id),
        ).fetchone()
        generation["feedback"] = dict(feedback) if feedback is not None else None
        return generation

    @staticmethod
    def _quality_fields(values, content):
        metrics = values.get("metrics")
        if metrics is None:
            metrics = {}
        serialized = _metric_json(metrics)
        score = _number(values.get("score", metrics.get("score")), "Оценка", 0, 100, optional=True)
        word_count = values.get("word_count", metrics.get("word_count"))
        if word_count is None:
            word_count = len(re.findall(r"[^\W_]+(?:[-’'][^\W_]+)*", content, flags=re.UNICODE))
        sentence_count = values.get("sentence_count", metrics.get("sentence_count"))
        if sentence_count is None:
            sentence_count = sum(bool(part.strip()) for part in re.split(r"[.!?…]+", content))
        return (
            score,
            _integer(word_count, "Количество слов", 0, 100_000),
            _integer(sentence_count, "Количество предложений", 0, 100_000),
            serialized,
        )

    @staticmethod
    def _tag_values(value):
        if value is None:
            return []
        if isinstance(value, str):
            value = value.split(",")
        elif not isinstance(value, (tuple, list)):
            raise ValidationError("Метки нужно перечислить через запятую.")
        if len(value) > 20:
            raise ValidationError("На один текст можно назначить до 20 меток.")
        names = {}
        for part in value:
            label = _text(part, "Метка", 40)
            if label:
                names.setdefault(_search_key(label), label)
        return [(key, label) for key, label in names.items()]

    @staticmethod
    def _set_tags(connection, generation_id, user_id, tags):
        connection.execute("DELETE FROM generation_tags WHERE generation_id = ?", (generation_id,))
        if tags:
            connection.executemany(
                "INSERT INTO tags (owner_id, search_key, label) VALUES (?, ?, ?) ON CONFLICT (owner_id, search_key) DO NOTHING",
                ((user_id, key, label) for key, label in tags),
            )
            connection.executemany(
                """INSERT INTO generation_tags (generation_id, tag_id)
                   SELECT ?, id FROM tags WHERE owner_id = ? AND search_key = ?""",
                ((generation_id, user_id, key) for key, _ in tags),
            )
        Store._delete_unused_tags(connection, user_id)

    @staticmethod
    def _delete_unused_tags(connection, owner_id):
        connection.execute(
            "DELETE FROM tags WHERE owner_id = ? AND NOT EXISTS (SELECT 1 FROM generation_tags WHERE tag_id = tags.id)",
            (owner_id,),
        )

    def list_tags(self, user):
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT t.id, t.label, COUNT(gt.generation_id) AS generation_count FROM tags t
                   JOIN generation_tags gt ON gt.tag_id = t.id WHERE owner_id = ?
                   GROUP BY t.id ORDER BY t.search_key""",
                (user["id"],),
            ))

    def save_generation(self, user, values):
        return self.save_generations(user, [values])[0]

    def save_generations(self, user, rows):
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 5:
            raise ValidationError("За одну операцию можно сохранить от одного до пяти вариантов.")
        if any(not isinstance(row, Mapping) for row in rows):
            raise ValidationError("Варианты генерации должны содержать именованные значения.")
        owner_id = user["id"]
        # Результаты одного запуска публикуются вместе: ошибка последнего варианта отменяет всю группу.
        with self.db.transaction() as connection:
            new_ids = [self._insert_generation(connection, owner_id, values) for values in rows]
            return [self._get_generation(connection, owner_id, generation_id) for generation_id in new_ids]

    def _insert_generation(self, connection, owner_id, values):
        parameters = _parameters(values)
        title = _text(values.get("title"), "Заголовок", 160, required=True)
        prompt = _text(values.get("prompt"), "Промпт", 4000)
        content = _text(values.get("content"), "Текст", 45_000, required=True)
        notes = _text(values.get("notes"), "Заметки", 4000)
        model_name = _text(values.get("model_name", "N-граммная модель"), "Название модели", 120, required=True)
        elapsed_ms = _integer(values.get("elapsed_ms", 0), "Время генерации", 0, INTEGER_MAX)
        project_id = _identifier(values.get("project_id"), optional=True)
        template_id = _identifier(values.get("template_id"), optional=True)
        dataset_id = _identifier(values.get("dataset_id"), optional=True)
        profile_id = _identifier(values.get("profile_id"), optional=True)
        tags = self._tag_values(values.get("tag_names", values.get("tags")))
        quality = self._quality_fields(values, content)
        if project_id is not None:
            project = self._owned(connection, "projects", project_id, owner_id)
            if project["status"] == "archived":
                raise ValidationError("Разархивируйте проект, чтобы сохранять в нём новые тексты.")
        if template_id is not None:
            self._visible_template(connection, template_id, owner_id)
        if dataset_id is not None:
            self._owned(connection, "datasets", dataset_id, owner_id)
        if profile_id is not None:
            self._owned(connection, "model_profiles", profile_id, owner_id)
        inserted = connection.execute(
            """INSERT INTO generations (owner_id, project_id, template_id, dataset_id, profile_id, title,
                   prompt, content, genre, length, temperature, ngram_order, top_k, seed, model_name,
                   elapsed_ms, notes, score, word_count, sentence_count, metrics)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (owner_id, project_id, template_id, dataset_id, profile_id, title, prompt, content,
             parameters["genre"], parameters["length"], parameters["temperature"], parameters["order"],
             parameters["top_k"], parameters["seed"], model_name, elapsed_ms, notes, *quality),
        )
        generation_id = inserted.lastrowid
        self._record_revision(connection, generation_id, 1, owner_id, title, content, notes, quality)
        self._set_tags(connection, generation_id, owner_id, tags)
        _audit(connection, owner_id, "generation.create", "generation", generation_id, parameters["genre"])
        return generation_id

    @staticmethod
    def _record_revision(connection, generation_id, version, editor_id, title, content, notes, quality):
        connection.execute(
            """INSERT INTO generation_revisions (generation_id, version, editor_id, title, content, notes,
                   score, word_count, sentence_count, metrics) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (generation_id, version, editor_id, title, content, notes, *quality),
        )

    def revise_generation(self, user, generation_id, values):
        owner_id = user["id"]
        with self.db.transaction() as connection:
            previous = self._owned(connection, "generations", generation_id, owner_id)
            generation_id = previous["id"]
            title = _text(values.get("title", previous["title"]), "Заголовок", 160, required=True)
            content = _text(values.get("content", previous["content"]), "Текст", 45_000, required=True)
            notes = _text(values.get("notes", previous["notes"]), "Заметки", 4000)
            project = _identifier(values.get("project_id", previous["project_id"]), optional=True)
            if project is not None and project != previous["project_id"]:
                target = self._owned(connection, "projects", project, owner_id)
                if target["status"] == "archived":
                    raise ValidationError("Новый проект для текста должен быть активным.")
            if "version" in values and values["version"] not in (None, ""):
                version = _integer(values["version"], "Версия текста", 1, INTEGER_MAX)
                current = self._next_version(connection, generation_id) - 1
                if version != current:
                    raise Conflict("Открыта устаревшая версия текста. Обновите страницу и повторите изменение.")
            if "tag_state" in values:
                labels = connection.execute(
                    """SELECT t.label FROM generation_tags gt JOIN tags t ON t.id = gt.tag_id
                       WHERE gt.generation_id = ?""",
                    (generation_id,),
                )
                if values["tag_state"] != _tag_state(row["label"] for row in labels):
                    raise Conflict("Метки уже изменены в другой вкладке. Откройте актуальную версию текста.")
            # Метрики старого текста неприменимы после редактирования содержимого.
            if content != previous["content"] or "metrics" in values:
                quality = self._quality_fields(values, content)
            else:
                quality = tuple(previous[name] for name in ("score", "word_count", "sentence_count", "metrics"))
            before = (previous["title"], previous["content"], previous["notes"])
            revision_changed = (title, content, notes) != before
            if revision_changed:
                version = self._next_version(connection, generation_id)
                self._record_revision(connection, generation_id, version, owner_id, title, content, notes, quality)
            if "tag_names" in values or "tags" in values:
                self._set_tags(connection, generation_id, owner_id, self._tag_values(values.get("tag_names", values.get("tags"))))
            self._update_generation(connection, generation_id, title, content, notes, quality, project)
            _audit(connection, owner_id, "generation.update", "generation", generation_id)
        return self.get_generation(user, generation_id)

    @staticmethod
    def _update_generation(connection, generation_id, title, content, notes, quality, project_id):
        connection.execute(
            """UPDATE generations SET title = ?, content = ?, notes = ?, score = ?, word_count = ?,
                   sentence_count = ?, metrics = ?, project_id = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
               WHERE id = ?""",
            (title, content, notes, *quality, project_id, generation_id),
        )

    @staticmethod
    def _next_version(connection, generation_id):
        return connection.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM generation_revisions WHERE generation_id = ?",
            (generation_id,),
        ).fetchone()[0]

    def restore_revision(self, user, generation_id, version, *, expected_version=None):
        owner_id = user["id"]
        with self.db.transaction() as connection:
            generation = self._owned(connection, "generations", generation_id, owner_id)
            generation_id = generation["id"]
            version = _integer(version, "Версия текста", 1, INTEGER_MAX)
            next_version = self._next_version(connection, generation_id)
            if expected_version not in (None, ""):
                expected = _integer(expected_version, "Текущая версия текста", 1, INTEGER_MAX)
                if expected != next_version - 1:
                    raise Conflict("Текст изменился. Проверьте актуальную версию перед восстановлением.")
            previous = _find(
                connection,
                "SELECT * FROM generation_revisions WHERE generation_id = ? AND version = ?",
                (generation_id, version),
                "Содержимое версии",
            )
            content = tuple(previous[key] for key in ("title", "content", "notes"))
            quality = tuple(previous[key] for key in ("score", "word_count", "sentence_count", "metrics"))
            self._record_revision(connection, generation_id, next_version, owner_id, *content, quality)
            self._update_generation(connection, generation_id, *content, quality, generation["project_id"])
            _audit(connection, owner_id, "generation.restore", "generation", generation_id, str(version))
        return self.get_generation(user, generation_id)

    def delete_generation(self, user, generation_id):
        owner_id = user["id"]
        with self.db.transaction() as connection:
            generation = self._owned(connection, "generations", generation_id, owner_id)
            connection.execute("DELETE FROM generations WHERE id = ?", (generation["id"],))
            self._delete_unused_tags(connection, owner_id)
            _audit(connection, owner_id, "generation.delete", "generation", generation["id"])

    def toggle_favorite(self, user, generation_id):
        owner_id = user["id"]
        with self.db.transaction() as connection:
            generation = self._owned(connection, "generations", generation_id, owner_id)
            key = (owner_id, generation["id"])
            removed = connection.execute("DELETE FROM favorites WHERE user_id = ? AND generation_id = ?", key)
            is_favorite = not removed.rowcount
            if is_favorite:
                connection.execute("INSERT INTO favorites (user_id, generation_id) VALUES (?, ?)", key)
            action = "favorite.add" if is_favorite else "favorite.remove"
            _audit(connection, owner_id, action, "generation", generation["id"])
            return is_favorite

    def save_feedback(self, user, generation_id, values):
        rating = _integer(values.get("rating"), "Пользовательская оценка", 1, 5)
        comment = _text(values.get("comment"), "Комментарий к оценке", 1500)
        owner_id = user["id"]
        with self.db.transaction() as connection:
            generation = self._owned(connection, "generations", generation_id, owner_id)
            connection.execute(
                """INSERT INTO feedback (generation_id, user_id, rating, comment) VALUES (?, ?, ?, ?)
                   ON CONFLICT (generation_id, user_id) DO UPDATE SET rating = excluded.rating,
                   comment = excluded.comment, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')""",
                (generation["id"], owner_id, rating, comment),
            )
            _audit(connection, owner_id, "feedback.save", "generation", generation["id"], str(rating))
        return self.get_generation(user, generation_id)["feedback"]

    # Измерения хранятся по запуску и не зависят от текущей версии корпуса.

    def save_evaluation(self, user, values):
        name = _text(values.get("name", "Оценка модели"), "Название оценки", 160, required=True)
        model = _text(values.get("model_name", "N-граммная модель"), "Название модели", 120, required=True)
        parameters = _parameters(values)
        metrics = _metric_json(values.get("metrics"))
        dataset_id = _identifier(values.get("dataset_id"), optional=True)
        elapsed = _integer(values.get("elapsed_ms", 0), "Время оценки", 0, INTEGER_MAX)
        owner_id = user["id"]
        with self.db.transaction() as connection:
            if dataset_id is not None:
                self._owned(connection, "datasets", dataset_id, owner_id)
            inserted = connection.execute(
                """INSERT INTO evaluations (user_id, dataset_id, name, genre, model_name,
                       ngram_order, top_k, metrics, elapsed_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (owner_id, dataset_id, name, parameters["genre"], model, parameters["order"], parameters["top_k"], metrics, elapsed),
            )
            _audit(connection, owner_id, "evaluation.create", "evaluation", inserted.lastrowid, parameters["genre"])
            return self._get_evaluation(connection, owner_id, inserted.lastrowid)

    def get_evaluation(self, user, evaluation_id):
        with self.db.read() as connection:
            return self._get_evaluation(connection, user["id"], _identifier(evaluation_id))

    @classmethod
    def _get_evaluation(cls, connection, owner_id, evaluation_id):
        evaluation = _find(
            connection,
            """SELECT e.*, d.name AS dataset_name FROM evaluations e LEFT JOIN datasets d ON d.id = e.dataset_id
               WHERE e.id = ? AND e.user_id = ?""",
            (evaluation_id, owner_id),
            "Измерение качества",
        )
        return cls._decode_evaluation(evaluation)

    @staticmethod
    def _decode_evaluation(evaluation):
        evaluation["order"] = evaluation.pop("ngram_order")
        evaluation["metrics"] = json.loads(evaluation["metrics"])
        return evaluation

    def list_evaluations(self, user, limit=30):
        limit = _integer(limit, "Число измерений", 1, 100)
        with self.db.read() as connection:
            evaluations = _rows(connection.execute(
                """SELECT e.*, d.name AS dataset_name FROM evaluations e LEFT JOIN datasets d ON d.id = e.dataset_id
                   WHERE e.user_id = ? ORDER BY e.created_at DESC, e.id DESC LIMIT ?""",
                (user["id"], limit),
            ))
        return [self._decode_evaluation(evaluation) for evaluation in evaluations]

    def list_exports(self, user, limit=100):
        limit = _integer(limit, "Число выгрузок", 1, 250)
        with self.db.read() as connection:
            return _rows(connection.execute(
                """SELECT * FROM exports WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ?""",
                (user["id"], limit),
            ))

    def log_export(self, user, generation_id, file_format, filename):
        generation_id = _identifier(generation_id, optional=True)
        file_format = _choice(file_format, "Формат файла", EXPORT_FORMATS)
        filename = self._filename(filename)
        owner_id = user["id"]
        with self.db.transaction() as connection:
            # Сохраняем подпись выгруженного текста, даже если запись впоследствии удалена.
            generation = self._owned(connection, "generations", generation_id, owner_id) if generation_id is not None else None
            title = generation["title"] if generation else ""
            inserted = connection.execute(
                "INSERT INTO exports (user_id, generation_id, generation_title, format, filename) VALUES (?, ?, ?, ?, ?)",
                (owner_id, generation_id, title, file_format, filename),
            )
            _audit(connection, owner_id, "export.create", "export", inserted.lastrowid, file_format)
            return _find(connection, "SELECT * FROM exports WHERE id = ?", (inserted.lastrowid,), "Событие выгрузки")

    @staticmethod
    def _counts(connection, owner_id):
        counts = connection.execute(
            """SELECT (SELECT COUNT(*) FROM generations WHERE owner_id = :owner) AS generations,
                      (SELECT COUNT(*) FROM projects WHERE owner_id = :owner) AS projects,
                      (SELECT COUNT(*) FROM favorites WHERE user_id = :owner) AS favorites,
                      (SELECT COUNT(*) FROM exports WHERE user_id = :owner) AS exports,
                      (SELECT COUNT(*) FROM datasets WHERE owner_id = :owner) AS datasets,
                      (SELECT COUNT(*) FROM evaluations WHERE user_id = :owner) AS evaluations""",
            {"owner": owner_id},
        ).fetchone()
        return dict(counts)

    @staticmethod
    def _genre_counts(connection, owner_id):
        return _rows(connection.execute(
            """SELECT genre, COUNT(*) AS count FROM generations
               WHERE owner_id = ? GROUP BY genre ORDER BY count DESC, genre""",
            (owner_id,),
        ))

    def dashboard(self, user):
        owner_id = user["id"]
        with self.db.snapshot() as connection:
            return {
                "counts": self._counts(connection, owner_id),
                "recent": self._generation_list(connection, owner_id, "", None, False, 5, None),
                "genre_counts": self._genre_counts(connection, owner_id),
            }

    def statistics(self, user, days=30):
        days = _integer(days, "Период", 1, 180)
        owner_id = user["id"]
        with self.db.snapshot() as connection:
            counts = self._counts(connection, owner_id)
            genres = self._genre_counts(connection, owner_id)
            daily = _rows(connection.execute(
                """WITH RECURSIVE series(day) AS (
                       SELECT DATE('now', ?)
                       UNION ALL SELECT DATE(day, '+1 day') FROM series WHERE day < DATE('now')
                   ), measured AS (
                       SELECT SUBSTR(created_at, 1, 10) AS day, COUNT(*) AS count FROM generations
                       WHERE owner_id = ? AND created_at >= DATE('now', ?) GROUP BY day
                   )
                   SELECT s.day, COALESCE(m.count, 0) AS count FROM series s
                   LEFT JOIN measured m ON m.day = s.day ORDER BY s.day""",
                (f"-{days - 1} days", owner_id, f"-{days - 1} days"),
            ))
            exports = _rows(connection.execute(
                """SELECT format, COUNT(*) AS count FROM exports WHERE user_id = ?
                   GROUP BY format ORDER BY count DESC, format""",
                (owner_id,),
            ))
            quality = connection.execute(
                """SELECT COUNT(*) AS records, AVG(score) AS average_score, SUM(word_count) AS total_words,
                          AVG(elapsed_ms) AS average_elapsed_ms,
                          (SELECT AVG(rating) FROM feedback WHERE user_id = :owner) AS average_rating,
                          (SELECT COUNT(*) FROM feedback WHERE user_id = :owner) AS rating_count
                   FROM generations WHERE owner_id = :owner""",
                {"owner": owner_id},
            ).fetchone()
            return {
                "counts": counts,
                "genre_counts": genres,
                "daily": daily,
                "exports_by_format": exports,
                "average_score": quality["average_score"],
                "average_rating": quality["average_rating"],
                "rating_count": quality["rating_count"],
                "total_words": quality["total_words"] or 0,
                "average_elapsed_ms": quality["average_elapsed_ms"],
            }
