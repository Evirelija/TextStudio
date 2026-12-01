"""Создание переносимой демонстрационной SQLite-базы из схемы и учебного набора."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from textstudio.db import Database


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('destination', nargs='?', type=Path, default=ROOT / 'database' / 'demo.sqlite3')
    arguments = parser.parse_args(argv)
    output = arguments.destination.resolve()
    if output.exists():
        parser.error(f'Файл уже существует: {output}. Укажите новый путь.')
    output.parent.mkdir(parents=True, exist_ok=True)
    # SQLite backup включает данные WAL, поэтому получателю нужен один файл.
    with TemporaryDirectory(dir=output.parent) as temporary:
        database = Database(Path(temporary) / 'demo.sqlite3')
        database.initialize(demo=True)
        with database.read() as connection:
            if connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('Проверка целостности учебной базы не пройдена.')
            if connection.execute('PRAGMA foreign_key_check').fetchone() is not None:
                raise RuntimeError('Учебная база содержит нарушенные внешние ключи.')
        database.backup(output)
    print(output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
