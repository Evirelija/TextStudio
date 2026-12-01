"""Точка входа исходного проекта и исполняемого файла Windows."""

import argparse
from getpass import getpass
import os
from pathlib import Path
import sys
import webbrowser

from textstudio import __version__
from textstudio.config import default_directory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='TextStudio · платформа генерации текстов')
    parser.add_argument('--version', action='version', version=f'TextStudio {__version__}')
    parser.add_argument('--data-dir', type=Path, default=default_directory(), help='Папка данных приложения')
    parser.add_argument('--port', type=int, default=8765, help='Порт локального HTTP-сервера')
    parser.add_argument('--no-browser', action='store_true', help='Не открывать браузер автоматически')
    parser.add_argument('--check', action='store_true', help='Проверить базу, шаблоны и модель, затем выйти')
    parser.add_argument('--no-demo', action='store_true', help='Отключить создание демонстрационных записей')
    parser.add_argument('--init-admin', metavar='ЛОГИН', help='Создать первого администратора в пустой базе')
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.port <= 65535:
        parser.error('Введите порт в диапазоне 1–65535.')
    return arguments


def check_application(app):
    """Проверка использует тот же каталог ресурсов и путь запуска, что и сервер."""
    db = app.extensions['database']
    with db.transaction() as connection:
        integrity = connection.execute('PRAGMA integrity_check').fetchone()[0]
        tables = connection.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchone()[0]
        foreign_keys = connection.execute('PRAGMA foreign_key_check').fetchall()
    response = app.test_client().get('/login', headers={'Host': 'localhost'})
    if integrity != 'ok' or foreign_keys or tables < 10 or response.status_code != 200:
        raise RuntimeError(f'Самопроверка не прошла. SQL: {integrity}, таблиц: {tables}, HTTP: {response.status_code}')

    result = app.extensions['engine'].generate('Обучение и практика', domain='education', max_words=35, seed=31)
    if not result['text'].strip():
        raise RuntimeError('Модель вернула пустой результат.')
    print(f'OK  |  SQLite: {tables} таблиц  |  HTTP: {response.status_code}  |  Модель: {result["word_count"]} слов')


def start_server(app, arguments):
    from waitress import create_server

    # Привязка сокета выполняется до открытия браузера. При занятом порте пользователь
    # получает сообщение об ошибке вместо вкладки другого приложения.
    server = create_server(app, host='127.0.0.1', port=arguments.port, threads=4, max_request_body_size=app.config['MAX_CONTENT_LENGTH'])
    address = f'http://127.0.0.1:{arguments.port}'
    print(f'TextStudio {__version__} запущен: {address}', flush=True)
    print('Для остановки сервера нажмите Ctrl+C.', flush=True)
    if not arguments.no_browser:
        try:
            webbrowser.open(address, new=2)
        except (OSError, webbrowser.Error):
            print(f'Откройте {address} в браузере.', file=sys.stderr, flush=True)
    try:
        server.run()
    finally:
        server.close()


def main(argv=None):
    from textstudio.store import AppError
    from textstudio.web import create_app

    arguments = parse_args(argv)
    # Русские строки должны одинаково читаться в консоли и в журнале перенаправления.
    if hasattr(sys.stdout, 'reconfigure') and os.name == 'nt':
        sys.stdout.reconfigure(errors='replace')
        sys.stderr.reconfigure(errors='replace')

    try:
        app = create_app(arguments.data_dir, demo=not (arguments.no_demo or arguments.init_admin))
        if arguments.init_admin:
            first = getpass('Пароль первого администратора: ')
            if first != getpass('Повторите пароль: '):
                raise ValueError('Введённые пароли различаются.')
            app.extensions['store'].bootstrap_admin(arguments.init_admin, first)
            print('Учётная запись администратора создана.')
        elif arguments.check:
            check_application(app)
        else:
            start_server(app, arguments)
    except KeyboardInterrupt:
        print('\nСервер остановлен.')
    except (AppError, OSError, RuntimeError, ValueError) as error:
        print(f'Ошибка запуска: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
