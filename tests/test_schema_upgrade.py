"""Проверяем выдачу идентификаторов и сохранность данных при переходе SQLite на схему 2."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from textstudio.db import Database, SCHEMA_VERSION
from textstudio.store import NotFound, Store


class SchemaUpgradeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="textstudio-schema-")
        self.addCleanup(directory.cleanup)
        self.db = Database(Path(directory.name) / "test.sqlite3")
        self.store = Store(self.db)

    def make_legacy_database(self):
        # Схема 1 отличалась первичным ключом таблицы текстов и значением user_version.
        schema = self.db.schema_path.read_text(encoding="utf-8-sig")
        schema = schema.replace("id INTEGER PRIMARY KEY AUTOINCREMENT,", "id INTEGER PRIMARY KEY,")
        schema = schema.replace("PRAGMA user_version = 2;", "PRAGMA user_version = 1;")
        with closing(sqlite3.connect(self.db.path)) as connection:
            connection.executescript(schema)

    def create_user(self):
        return self.store.bootstrap_admin("test-user", "TestPassword!2026", "Первый пользователь")

    def generation(self, user, title, **values):
        return self.store.save_generation(user, {"title": title, "content": "Сохраняемый текст.", **values})

    def integrity(self):
        with self.db.read() as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

    def records(self):
        tables = (
            "users", "preferences", "generations", "generation_revisions", "generation_tags", "tags",
            "favorites", "exports", "feedback", "audit_log",
        )
        with self.db.read() as connection:
            return {name: connection.execute(f"SELECT * FROM {name} ORDER BY rowid").fetchall() for name in tables}

    def test_deleted_id_is_not_reused_after_restart(self):
        self.db.initialize()
        user = self.create_user()
        original = self.generation(user, "Первый черновик")
        self.store.delete_generation(user, original["id"])
        self.db.initialize()
        replacement = self.generation(user, "Новый черновик")
        self.assertGreater(replacement["id"], original["id"])
        with self.assertRaises(NotFound):
            self.store.revise_generation(user, original["id"], {"version": 1, "content": "Устаревшая правка"})
        with self.assertRaises(NotFound):
            self.store.delete_generation(user, original["id"])
        self.assertEqual(self.store.get_generation(user, replacement["id"])["title"], "Новый черновик")
        self.integrity()

    def test_legacy_links_indexes_and_deleted_ids_are_preserved(self):
        self.make_legacy_database()
        user = self.create_user()
        project = self.store.save_project(user, {"name": "Проект"})
        template = self.store.save_template(user, {"name": "Шаблон", "prompt": "Подготовьте статью"})
        dataset = self.store.save_dataset(user, {"name": "Корпус"})
        profile = self.store.save_model_profile(user, {"name": "Настройки"})
        existing = self.generation(
            user, "Текст с данными", project_id=project["id"], template_id=template["id"],
            dataset_id=dataset["id"], profile_id=profile["id"], tags="важное",
        )
        existing_id = existing["id"]
        self.store.revise_generation(user, existing_id, {"content": "Вторая редакция."})
        self.store.toggle_favorite(user, existing_id)
        self.store.save_feedback(user, existing_id, {"rating": 5})
        self.store.log_export(user, existing_id, "docx", "Текст.docx")
        historical = self.generation(user, "Удалённый черновик")
        self.store.delete_generation(user, historical["id"])
        with self.db.transaction() as connection:
            connection.execute("CREATE INDEX title_lookup ON generations (title)")
            connection.execute("CREATE VIEW text_titles AS SELECT id, title FROM generations")
            connection.execute("INSERT INTO audit_log (action, target_type, target_id) VALUES ('test', 'project', 999)")
            indexes = connection.execute("PRAGMA index_list(generations)").fetchall()
        before = self.records()

        self.db.initialize(demo=True)

        self.assertEqual(self.records(), before)
        with self.db.read() as connection:
            self.assertCountEqual(connection.execute("PRAGMA index_list(generations)").fetchall(), indexes)
            self.assertEqual(connection.execute("SELECT id FROM text_titles").fetchone()[0], existing_id)
        self.assertEqual(self.store.authenticate("test-user", "TestPassword!2026")["id"], user["id"])
        replacement = self.generation(user, "Новый текст")
        self.assertEqual(replacement["id"], historical["id"] + 1)
        self.store.delete_generation(user, existing_id)
        self.assertIsNone(self.store.list_exports(user)[0]["generation_id"])
        self.integrity()

    def test_simultaneous_upgrade_reads_sequence_with_no_live_texts(self):
        self.make_legacy_database()
        user = self.create_user()
        historical = self.generation(user, "Удалённый черновик")
        self.store.delete_generation(user, historical["id"])
        barrier = Barrier(4)

        def initialize(_):
            barrier.wait(timeout=10)
            Database(self.db.path).initialize()

        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(initialize, range(4)))
        new_generation = self.generation(user, "Новый черновик")
        self.assertGreater(new_generation["id"], historical["id"])
        self.integrity()

    def test_upgrade_rolls_back_on_foreign_key_violation(self):
        self.make_legacy_database()
        user = self.create_user()
        self.generation(user, "Сохраняемая запись")
        with closing(sqlite3.connect(self.db.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute("INSERT INTO favorites (user_id, generation_id) VALUES (?, 999)", (user["id"],))
        before = self.records()

        with self.assertRaisesRegex(RuntimeError, "нарушенные внешние связи"):
            self.db.initialize()

        self.assertEqual(self.records(), before)
        with self.db.read() as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 1)
            names = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            self.assertNotIn("generations_v2", names)
            self.assertNotIn("sqlite_sequence", names)


if __name__ == "__main__":
    unittest.main()
