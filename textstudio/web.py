"""Фабрика Flask и общие правила обработки HTTP-запросов."""

from datetime import timedelta
import logging
from pathlib import Path
import secrets

from flask import Flask, flash, g, redirect, render_template, request, session
from werkzeug.exceptions import HTTPException

from .config import ALLOWED_HOSTS, MAX_REQUEST_BYTES, Paths, default_directory
from .db import Database
from .ml import DOMAINS, Engine, ModelError
from .store import AccessDenied, AppError, AuthError, Conflict, NotFound, Store


HTTP_ERRORS = {
    400: ('Запрос отклонён', 'Обновите страницу и повторите действие.'),
    403: ('Доступ ограничен', 'У вашей учётной записи нет доступа к этому разделу.'),
    404: ('Страница не найдена', 'Откройте нужный раздел через меню.'),
    405: ('Действие недоступно', 'Вернитесь к форме и отправьте её через интерфейс.'),
    409: ('Изменение не сохранено', 'Обновите страницу и проверьте текущее состояние записи.'),
    413: ('Файл слишком большой', 'Размер загрузки ограничен 512 КиБ.'),
    500: ('Ошибка приложения', 'Вернитесь в рабочую область или повторите запрос позднее.'),
}
ROLE_LABELS = {'admin': 'Администратор', 'manager': 'Менеджер', 'client': 'Клиент'}


def create_app(data_dir=None, *, demo=True, config=None):
    paths = Paths(Path(data_dir) if data_dir is not None else default_directory())
    paths.prepare()
    database = Database(paths.database, schema_path=paths.schema)
    database.initialize(demo=demo)
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=paths.secret(),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax',
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
        MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
        MAX_FORM_MEMORY_SIZE=MAX_REQUEST_BYTES,
        TRUSTED_HOSTS=ALLOWED_HOSTS,
        DEMO_ENABLED=demo,
    )
    if config:
        app.config.update(config)
    app.extensions['database'] = database
    app.extensions['store'] = Store(database)
    app.extensions['engine'] = Engine()

    from .views.account import pages as account_pages
    from .views.library import pages as library_pages
    from .views.workspace import pages as workspace_pages

    for blueprint in (account_pages, library_pages, workspace_pages):
        app.register_blueprint(blueprint)

    @app.before_request
    def load_session():
        # Подпись cookie подтверждает сессию. Роль и активность перечитываются из SQL.
        g.user = None
        if request.endpoint == 'static':
            return None
        if session.get('identity'):
            signed_identity, version = session['identity']
            try:
                account = app.extensions['store'].get_user(signed_identity)
            except NotFound:
                account = None
            if account is not None and account['active'] and account['session_version'] == version:
                g.user = account
            else:
                session.clear()
        if request.method not in ('GET', 'HEAD', 'OPTIONS'):
            expected = session.get('csrf_token', '')
            supplied = request.form.get('csrf_token', '')
            # CSRF-токен должен совпадать с токеном текущей сессии, даже на форме входа.
            if not expected or not secrets.compare_digest(expected.encode(), supplied.encode()):
                return render_error(400, 'Срок действия формы истёк. Обновите страницу и отправьте данные повторно.')
        return None

    @app.context_processor
    def shared_context():
        if 'csrf_token' not in session:
            session['csrf_token'] = secrets.token_urlsafe(32)
        theme = app.extensions['store'].get_settings(g.user).get('theme', 'system') if g.get('user') else 'system'
        return {
            'user': g.get('user'),
            'csrf_token': session['csrf_token'],
            'domains': DOMAINS,
            'role_labels': ROLE_LABELS,
            'demo_enabled': app.config['DEMO_ENABLED'],
            'theme': theme,
        }

    @app.after_request
    def set_response_headers(response):
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        response.headers.setdefault('X-Frame-Options', 'DENY')
        response.headers.setdefault('Referrer-Policy', 'same-origin')
        response.headers.setdefault('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')
        if not request.path.startswith('/static/'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.errorhandler(AppError)
    def render_domain_error(error):
        if isinstance(error, NotFound):
            return render_error(404, str(error))
        if isinstance(error, AccessDenied):
            return render_error(403, str(error))
        if isinstance(error, Conflict):
            return render_error(409, str(error))
        if isinstance(error, AuthError):
            return render_error(403, str(error))
        return render_error(400, str(error))

    @app.errorhandler(ModelError)
    def render_model_error(error):
        return render_error(400, str(error))

    @app.errorhandler(HTTPException)
    def render_http_error(error):
        return render_error(error.code, headers=dict(error.get_headers()))

    @app.errorhandler(500)
    def render_internal_error(error):
        logging.getLogger(__name__).error('Ошибка HTTP: %s', error)
        return render_error(500)

    @app.get('/health')
    def health():
        with database.transaction() as connection:
            connection.execute('SELECT 1').fetchone()
        return {'status': 'ok'}

    return app


def render_error(code, message=None, headers=None):
    title, suggestion = HTTP_ERRORS.get(code, ('Ошибка запроса', 'Откройте рабочую область и повторите действие.'))
    response_headers = {key: value for key, value in (headers or {}).items() if key.lower() not in ('content-type', 'content-length')}
    return render_template('error.html', code=code, title=title, message=message or suggestion), code, response_headers
