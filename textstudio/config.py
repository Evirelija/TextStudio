"""Расположение ресурсов и параметры запуска локального сервера."""

from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_HOSTS = ('localhost', '127.0.0.1', '[::1]')
MAX_UPLOAD_BYTES = 512 * 1024
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024


def default_directory():
    """При сборке во временную папку попадает только код и шаблоны."""
    override = os.environ.get('TEXTSTUDIO_DATA_DIR')
    if override:
        return Path(override).expanduser()
    location = os.environ.get('LOCALAPPDATA') if sys.platform == 'win32' else os.environ.get('XDG_DATA_HOME')
    if location:
        return Path(location) / 'TextStudio'
    return Path.home() / '.local' / 'share' / 'TextStudio'


@dataclass(frozen=True)
class Paths:
    """Разделяет входящие с приложением файлы и изменяемые данные пользователя."""

    directory: Path

    @property
    def database(self):
        return self.directory / 'textstudio.sqlite3'

    @property
    def schema(self):
        return PROJECT_ROOT / 'database' / 'schema.sql'

    @property
    def secret_file(self):
        return self.directory / 'session.key'

    def prepare(self):
        self.directory.mkdir(parents=True, exist_ok=True)

    def secret(self):
        # Независимый ключ предотвращает восстановление подписи по исходному коду.
        self.prepare()
        environment = os.environ.get('TEXTSTUDIO_SECRET_KEY')
        if environment:
            if len(environment) < 32:
                raise ValueError('TEXTSTUDIO_SECRET_KEY должен содержать минимум 32 символа.')
            return environment

        try:
            descriptor = os.open(self.secret_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            value = self.secret_file.read_text(encoding='ascii').strip()
            if len(value) < 32:
                raise ValueError(f'Повреждён ключ сеанса в файле {self.secret_file}.')
            return value

        value = secrets.token_hex(32)
        with os.fdopen(descriptor, 'w', encoding='ascii') as stream:
            stream.write(value + '\n')
        return value
