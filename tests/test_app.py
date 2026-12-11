"""Проверка основных сценариев TextStudio на отдельной временной SQLite-базе."""

from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as XML
from zipfile import ZipFile

from textstudio.db import DEMO_ACCOUNTS
from textstudio.ml.options import DOMAINS
from textstudio.store import ValidationError
from textstudio.web import create_app


class TextStudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = TemporaryDirectory(prefix="textstudio-test-")
        cls.addClassCleanup(data.cleanup)
        cls.app = create_app(Path(data.name), config={"TESTING": True})
        cls.store = cls.app.extensions["store"]
        cls.accounts = {row[0]: row[3] for row in DEMO_ACCOUNTS}

    @staticmethod
    def csrf(browser):
        with browser.session_transaction() as session:
            return session["csrf_token"]

    def browser_for(self, username):
        browser = self.app.test_client()
        self.assertEqual(browser.get("/login").status_code, 200)
        old_token = self.csrf(browser)
        response = browser.post("/login", data={
            "username": username, "password": self.accounts[username], "csrf_token": old_token,
        })
        self.assertEqual(response.status_code, 303)
        self.assertEqual(browser.get("/").status_code, 200)
        self.assertNotEqual(self.csrf(browser), old_token)
        with browser.session_transaction() as session:
            user_id = session["identity"][0]
        return browser, self.store.get_user(user_id)

    def post(self, browser, path, *, expected=303, **fields):
        response = browser.post(path, data={"csrf_token": self.csrf(browser), **fields})
        self.assertEqual(response.status_code, expected, f"POST {path}")
        return response

    def generate(self, browser, title, variants=1):
        reply = self.post(
            browser, "/generate", title=title, prompt="Обучение и практика", genre="education",
            length="35", temperature="0.85", order="3", top_k="18", seed="0", variants=str(variants),
        )
        self.assertRegex(reply.location, r"^/history/\d+$")
        return reply.location, int(reply.location.rsplit("/", 1)[1])

    def test_authentication_roles_and_csrf(self):
        guest = self.app.test_client()
        self.assertEqual(guest.get("/history").location, "/login")
        self.assertEqual(guest.get("/login").status_code, 200)
        forged = guest.post("/login", data={"username": "admin", "password": self.accounts["admin"]})
        self.assertEqual(forged.status_code, 400)
        self.post(guest, "/login", expected=401, username="admin", password="неверный пароль")
        admin, _ = self.browser_for("admin")
        manager, _ = self.browser_for("manager")
        client, account = self.browser_for("client")
        self.assertEqual(admin.get("/admin").status_code, 200)
        for browser in (manager, client):
            self.assertEqual(browser.get("/admin").status_code, 403)
        self.post(client, "/settings", expected=400, csrf_token=self.csrf(admin), theme="dark")
        self.assertEqual(self.store.get_settings(account)["theme"], "light")

    def test_corpus_sources_are_available_to_users(self):
        browser, _ = self.browser_for("client")
        self.assertIn('href="/corpora/sources"', browser.get("/help").get_data(as_text=True))
        with browser.get("/corpora/sources") as response:
            self.assertEqual(response.status_code, 200)
            self.assertIn("TextStudio-corpus-sources.md", response.headers["Content-Disposition"])
            sources = response.get_data(as_text=True)
            self.assertIn("CC BY 4.0", sources)
            self.assertIn("CC BY-SA 2.5", sources)
            self.assertIn("https://developer.mozilla.org/ru/docs/", sources)
            self.assertNotIn("wikipedia.org", sources)
        sections = sources.split("\n## ")[1:]
        filenames = [section.splitlines()[0].rsplit(" · ", 1)[-1] for section in sections]
        self.assertCountEqual(filenames, [f"{domain}.txt" for domain in DOMAINS])
        for filename, section in zip(filenames, sections):
            with self.subTest(corpus=filename):
                next_sentence = 1
                for start, end in re.findall(r"^\| (\d+)(?:–(\d+))? \|", section, re.MULTILINE):
                    first, last = int(start), int(end or start)
                    self.assertEqual(first, next_sentence)
                    self.assertLessEqual(first, last)
                    next_sentence = last + 1
                self.assertEqual(next_sentence, 1_001)

    def test_admin_audit_displays_target(self):
        browser, _ = self.browser_for("admin")
        self.post(browser, "/admin", username="audit_target", display_name="Проверка журнала",
                  role="client", password="AuditTarget!2026")
        with self.app.extensions["database"].read() as connection:
            user = connection.execute("SELECT id FROM users WHERE username = 'audit_target'").fetchone()
        page = browser.get("/admin").get_data(as_text=True)
        self.assertIn(f"<td>user.create</td><td>user №{user['id']}</td>", page)

    def test_variants_are_repeatable_and_private(self):
        browser, account = self.browser_for("client")
        first_path, _ = self.generate(browser, "Первый повтор генерации", variants=2)
        self.generate(browser, "Второй повтор генерации", variants=2)
        first = self.store.list_generations(account, query="Первый повтор генерации")
        second = self.store.list_generations(account, query="Второй повтор генерации")
        first_texts = {row["seed"]: row["content"] for row in first}
        second_texts = {row["seed"]: row["content"] for row in second}
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 2)
        self.assertEqual(set(first_texts), {0, 1})
        self.assertEqual(first_texts, second_texts)
        manager, _ = self.browser_for("manager")
        self.assertEqual(manager.get(first_path).status_code, 404)
        self.assertEqual(manager.get(first_path + "/export/docx").status_code, 404)

    def test_docx_and_xlsx_preserve_seed_zero(self):
        browser, _ = self.browser_for("client")
        path, _ = self.generate(browser, "Проверка выгрузки")
        response = browser.get(path + "/export/docx")
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["Content-Disposition"])
        with ZipFile(BytesIO(response.data)) as document:
            xml = XML.fromstring(document.read("word/document.xml"))
        word = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        rows = [[node.text for node in row.findall(".//w:t", word)] for row in xml.findall(".//w:tr", word)]
        self.assertIn(["Начальное число генератора", "0"], rows)

        response = browser.get(path + "/export/xlsx")
        self.assertEqual(response.status_code, 200)
        with ZipFile(BytesIO(response.data)) as workbook:
            self.assertIn("xl/workbook.xml", workbook.namelist())
            xml = XML.fromstring(workbook.read("xl/worksheets/sheet2.xml"))
        sheet = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for row in xml.findall(".//s:row", sheet):
            if row.findtext("s:c/s:is/s:t", namespaces=sheet) == "Начальное число генератора":
                self.assertEqual(row.findtext("s:c/s:v", namespaces=sheet), "0")
                break
        else:
            self.fail("В XLSX отсутствует строка начального числа генератора.")

    def test_reports_preserve_deleted_export_without_link(self):
        browser, _ = self.browser_for("client")
        title = "Выгруженный тестовый текст"
        path, _ = self.generate(browser, title)
        self.assertEqual(browser.get(path + "/export/txt").status_code, 200)
        self.assertIn(f'href="{path}">{title}</a>', browser.get("/reports").get_data(as_text=True))
        self.post(browser, path + "/delete")
        page = browser.get("/reports").get_data(as_text=True)
        self.assertIn(title, page)
        self.assertNotIn(f'href="{path}"', page)
        self.assertNotIn('href="/history/None"', page)

    def test_revision_conflict_and_restore(self):
        browser, account = self.browser_for("client")
        path, generation_id = self.generate(browser, "Проверка истории версий")
        original = self.store.get_generation(account, generation_id)
        self.assertIn(b'name="version" value="1"', browser.get(path).data)
        self.post(browser, path, version="1", content="Текст первой правки.")
        stale = self.post(browser, path, expected=409, version="1", content="Конкурирующая правка.")
        form = stale.get_data(as_text=True).split(f'action="{path}" method="post"', 1)[1].split('</form>', 1)[0]
        self.assertIn('name="version" value="1"', form)
        self.assertIn("Открыть актуальную версию", form)
        self.assertNotIn('type="submit"', form)
        self.post(browser, path, expected=409, version="1", content="Конкурирующая правка.")
        self.post(browser, path + "/revisions/1/restore", version="1")
        self.assertEqual(self.store.get_generation(account, generation_id)["content"], "Текст первой правки.")
        self.post(browser, path + "/revisions/1/restore", version="2")
        restored = self.store.get_generation(account, generation_id)
        self.assertEqual(restored["content"], original["content"])
        self.assertEqual([row["version"] for row in restored["revisions"]], [3, 2, 1])

    def test_tag_changes_conflict_with_an_old_editor_snapshot(self):
        browser, account = self.browser_for("client")
        path, generation_id = self.generate(browser, "Проверка актуальности меток")
        original = self.store.get_generation(account, generation_id)
        state = original["tag_state"]
        self.assertIn(f'name="tag_state" value="{state}"', browser.get(path).get_data(as_text=True))
        self.post(browser, path, version="1", tag_state=state, tags="новая метка")
        self.post(browser, path, expected=409, version="1", tag_state=state,
                  tags="", content="Правка из старой вкладки.")
        current = self.store.get_generation(account, generation_id)
        self.assertEqual(current["tags"], ["новая метка"])
        self.assertEqual(current["version"], 1)
        self.assertEqual(current["content"], original["content"])

    def test_manager_can_withdraw_shared_template(self):
        manager, owner = self.browser_for("manager")
        client, _ = self.browser_for("client")
        fields = {"name": "Тест общего доступа", "prompt": "Составьте обзор", "genre": "education"}
        self.post(manager, "/templates", shared="1", **fields)
        resource = next(row for row in self.store.list_templates(owner) if row["name"] == fields["name"])
        reference = f'/generate?template_id={resource["id"]}'
        self.assertEqual(client.get(reference).status_code, 200)
        self.post(manager, f'/templates/{resource["id"]}', **fields)
        self.assertEqual(client.get(reference).status_code, 404)
        self.assertFalse(self.store.get_template(owner, resource["id"])["shared"])

    def test_imported_corpus_document_is_private(self):
        browser, account = self.browser_for("client")
        self.post(browser, "/corpora", name="Проверка импорта")
        dataset = next(row for row in self.store.list_datasets(account) if row["name"] == "Проверка импорта")
        sample = "Участники записали решения встречи и подготовили несколько задач для следующей недели."
        self.post(browser, "/corpora/import", dataset_id=str(dataset["id"]),
                  file=(BytesIO(sample.encode("utf-8")), "проверка.txt"))
        document = self.store.get_dataset(account, dataset["id"])["documents"][0]
        path = f'/corpora/{dataset["id"]}/documents/{document["id"]}/download'
        response = browser.get(path)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.decode("utf-8-sig"), sample)
        manager, _ = self.browser_for("manager")
        self.assertEqual(manager.get(path).status_code, 404)

    def test_sql_integrity_and_atomic_batch(self):
        _, account = self.browser_for("client")
        record = {"title": "Проверка отката всего пакета", "content": "Первый вариант содержимого."}
        with self.assertRaises(ValidationError):
            self.store.save_generations(account, [record, {**record, "length": 301}])
        self.assertEqual(self.store.list_generations(account, query=record["title"]), [])
        with self.app.extensions["database"].read() as connection:
            tables = connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            self.assertGreaterEqual(tables, 10)
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main()
