"""Проверка лимита корпуса при записи в SQLite."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from textstudio.db import Database
from textstudio.ml import DOMAINS, ModelError
from textstudio.ml.corpus import MAX_SENTENCES, build_corpus, read_builtin, split_corpus
from textstudio.ml.text import only_words, split_sentences, training_sentence
from textstudio.store import Store, ValidationError


def numbered_sentences(count):
    return "\n".join(f"У образца {index} есть отдельный номер." for index in range(count))


class CorpusTextCleanupTest(unittest.TestCase):
    def test_training_repairs_only_confirmed_extraction_artifacts(self):
        broken = (
            "Технологи - ческий задел повышает возмо жность точной оценки "
            "вслед - ствие социально - экономического развития."
        )
        clean = (
            "Технологический задел повышает возможность точной оценки "
            "вследствие социально-экономического развития."
        )
        self.assertEqual(training_sentence(broken), training_sentence(clean))

        ordinary = "Проект - долгосрочный, команда смотрит в след машины."
        self.assertEqual(
            only_words(training_sentence(ordinary)),
            ("проект", "долгосрочный", "команда", "смотрит", "в", "след", "машины"),
        )
        self.assertIn("-", training_sentence(ordinary))


class CorpusLimitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory(prefix="textstudio-corpus-test-")
        cls.addClassCleanup(folder.cleanup)
        cls.database = Database(Path(folder.name) / "test.sqlite3")
        cls.database.initialize(demo=True)
        cls.store = Store(cls.database)
        with cls.database.read() as connection:
            account_id = connection.execute("SELECT id FROM users WHERE username = 'client'").fetchone()[0]
        cls.account = cls.store.get_user(account_id)
        cls.free_sentences = MAX_SENTENCES - max(build_corpus(domain).builtin_sentences for domain in DOMAINS)

    def setUp(self):
        self.dataset = self.store.save_dataset(self.account, {"name": self._testMethodName})["id"]

    def upload(self, name, content):
        return self.store.add_document(self.account, self.dataset, {"filename": name, "content": content})

    def audit_count(self):
        with self.database.read() as connection:
            return connection.execute(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'document.import' AND target_id = ?",
                (self.dataset,),
            ).fetchone()[0]

    def test_expanded_builtin_corpora_and_import_capacity(self):
        self.assertEqual(self.free_sentences, 2_500)
        for domain in DOMAINS:
            with self.subTest(domain=domain):
                corpus = build_corpus(domain)
                self.assertEqual(corpus.builtin_sentences, 1_000)
                self.assertEqual(corpus.duplicate_sentences, 0)
                self.assertEqual(corpus.discarded_sentences, 0)
                training, control = split_corpus(corpus, seed=42)
                self.assertEqual((len(training), len(control)), (800, 200))
                self.assertTrue(set(training).isdisjoint(control))

    def test_exact_limit_and_duplicate_sentences(self):
        self.upload("base.txt", numbered_sentences(self.free_sentences))
        # Новое имя файла допустимо, а варианты пунктуации не меняют число уникальных строк.
        duplicates = numbered_sentences(100).replace(".", "!")
        self.upload("duplicates.txt", duplicates)
        before = self.store.get_dataset(self.account, self.dataset)
        self.assertEqual(before["document_count"], 2)
        self.assertEqual(self.audit_count(), 2)

        with self.assertRaisesRegex(ValidationError, str(MAX_SENTENCES)):
            self.upload("over.txt", "Следующий образец требует нового порядкового номера.")
        self.assertEqual(self.store.get_dataset(self.account, self.dataset), before)
        self.assertEqual(self.audit_count(), 2)
        documents = self.store.dataset_texts(self.account, self.dataset)
        for domain in DOMAINS:
            with self.subTest(domain=domain):
                self.assertEqual(len(build_corpus(domain, documents).sentences), MAX_SENTENCES)

    def test_checks_overlap_separately_for_each_genre(self):
        business_keys = {only_words(sentence) for sentence in build_corpus("business").sentences}
        general_sentence = next(
            sentence for sentence in split_sentences(read_builtin("general"))
            if only_words(training_sentence(sentence)) not in business_keys
        )
        content = numbered_sentences(self.free_sentences) + "\n" + general_sentence
        # Для универсальной модели добавленная строка уже присутствует во встроенном корпусе.
        self.assertEqual(len(build_corpus("general", (content,)).sentences), MAX_SENTENCES)
        with self.assertRaisesRegex(ModelError, str(MAX_SENTENCES)):
            build_corpus("business", (content,))
        with self.assertRaisesRegex(ValidationError, "Деловой"):
            self.upload("genre-overlap.txt", content)
        self.assertEqual(self.store.get_dataset(self.account, self.dataset)["document_count"], 0)

    def test_concurrent_uploads_share_one_remaining_place(self):
        self.upload("base.txt", numbered_sentences(self.free_sentences - 1))
        start = Barrier(2)

        def try_upload(index):
            start.wait(timeout=5)
            try:
                self.upload(f"new-{index}.txt", f"Следующий образец {index} требует особого внимания.")
            except ValidationError as error:
                self.assertIn(str(MAX_SENTENCES), str(error))
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as workers:
            self.assertCountEqual(workers.map(try_upload, (1, 2)), (True, False))
        self.assertEqual(self.store.get_dataset(self.account, self.dataset)["document_count"], 2)
        self.assertEqual(self.audit_count(), 2)

    def test_legacy_corpus_can_be_made_usable_again(self):
        oversized = numbered_sentences(self.free_sentences + 1)
        with self.database.transaction() as connection:
            previous = connection.execute(
                "INSERT INTO dataset_documents (dataset_id, filename, content, character_count) VALUES (?, ?, ?, ?)",
                (self.dataset, "legacy.txt", oversized, len(oversized)),
            ).lastrowid

        current = self.store.dataset_texts(self.account, self.dataset)
        with self.assertRaisesRegex(ModelError, "удалите часть загруженных документов"):
            build_corpus("general", current)
        with self.assertRaisesRegex(ValidationError, "удалите часть загруженных документов"):
            self.upload("new.txt", "Проверка корпуса после удаления лишнего файла.")
        self.assertEqual(self.audit_count(), 0)
        self.store.delete_document(self.account, self.dataset, previous)
        self.upload("new.txt", "Проверка корпуса после удаления лишнего файла.")
        self.assertEqual(self.audit_count(), 1)
        self.assertEqual(build_corpus("general", self.store.dataset_texts(self.account, self.dataset)).imported_sentences, 1)
