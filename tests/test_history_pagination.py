"""Проверяет, что история сохраняет фильтры и показывает старые записи."""

from html import unescape
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import parse_qs, urlencode, urlsplit

from textstudio.db import DEMO_ACCOUNTS
from textstudio.web import create_app


class HistoryPaginationTest(unittest.TestCase):
    def test_pages_share_filters_count_and_order(self):
        data = TemporaryDirectory(prefix="textstudio-history-")
        self.addCleanup(data.cleanup)
        app = create_app(Path(data.name), config={"TESTING": True})
        store = app.extensions["store"]
        browser = app.test_client()
        browser.get("/login")
        with browser.session_transaction() as session:
            token = session["csrf_token"]
        password = next(row[3] for row in DEMO_ACCOUNTS if row[0] == "admin")
        self.assertEqual(browser.post("/login", data={
            "username": "admin", "password": password, "csrf_token": token,
        }).status_code, 303)
        with browser.session_transaction() as session:
            account = store.get_user(session["identity"][0])

        project = store.save_project(account, {"name": "Проверка страниц истории"})
        base = {"content": "Содержимое записи", "genre": "education", "project_id": project["id"]}
        search = "Тест ёж & проект"
        wanted = []
        for first in range(0, 52, 5):
            batch = [{**base, "title": f"{search} {number:03}"} for number in range(first, min(first + 5, 52))]
            for item in store.save_generations(account, batch):
                store.toggle_favorite(account, item["id"])
                wanted.append(item["id"])

        # Каждая лишняя запись нарушает ровно один фильтр.
        others = store.save_generations(account, [
            {**base, "title": "Другой заголовок"},
            {**base, "title": search, "genre": "business"},
            {**base, "title": search, "project_id": None},
            {**base, "title": search},
        ])
        for item in others[:3]:
            store.toggle_favorite(account, item["id"])
        with app.extensions["database"].transaction() as connection:
            # При совпадении времени результаты должны упорядочиваться по ID.
            connection.execute("UPDATE generations SET updated_at = ?", ("2026-01-01T00:00:00Z",))

        filters = {"query": search.upper(), "genre": "education", "project_id": str(project["id"]), "favorite": "1"}
        url = "/history?" + urlencode(filters)
        found = []
        for page_number in range(1, 4):
            response = browser.get(url)
            self.assertEqual(response.status_code, 200)
            html = response.get_data(as_text=True)
            self.assertIn("Найдено: 52", html)
            self.assertIn(f"Страница {page_number} из 3", html)
            page_ids = re.findall(r'class="table-title" href="/history/(\d+)"', html)
            self.assertEqual(len(page_ids), 2 if page_number == 3 else 25)
            found.extend(map(int, page_ids))
            for relation, target in (("prev", page_number - 1), ("next", page_number + 1)):
                match = re.search(rf'rel="{relation}" href="([^"]+)"', html)
                if target < 1 or target > 3:
                    self.assertIsNone(match)
                    continue
                self.assertIsNotNone(match)
                link = unescape(match.group(1))
                self.assertEqual(urlsplit(link).path, "/history")
                self.assertEqual(parse_qs(urlsplit(link).query), {key: [value] for key, value in {
                    **filters, "page": str(target),
                }.items()})
                if relation == "next":
                    url = link
        self.assertEqual(found, list(reversed(wanted)))
        self.assertEqual(browser.get("/history?" + urlencode({**filters, "page": 4})).status_code, 404)
        self.assertEqual(browser.get("/history?page=0").status_code, 400)
        self.assertEqual(browser.get("/history?page=abc").status_code, 400)
        empty = browser.get("/history?query=absent-test-value").get_data(as_text=True)
        self.assertIn("Найдено: 0", empty)
        self.assertNotIn('aria-label="Страницы истории"', empty)
        self.assertEqual(browser.get("/history?query=absent-test-value&page=2").status_code, 404)
