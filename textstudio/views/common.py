"""Правила доступа, чтение параметров и обработка ошибок в формах."""

from functools import wraps
import re

from flask import current_app, flash, g, redirect, request

from ..store import AccessDenied, AppError, ValidationError


def store():
    return current_app.extensions['store']


def engine():
    return current_app.extensions['engine']


def signed_in(view):
    @wraps(view)
    def guarded(*args, **kwargs):
        if g.user is None:
            return redirect('/login')
        return view(*args, **kwargs)

    return guarded


def access(*roles):
    def decorate(view):
        @signed_in
        @wraps(view)
        def guarded(*args, **kwargs):
            if g.user['role'] not in roles:
                raise AccessDenied('Доступ к этому разделу ограничен.')
            return view(*args, **kwargs)

        return guarded

    return decorate


def integer(value, *, label='Значение', minimum=1, maximum=2**31 - 1, optional=False):
    if optional and (value is None or value == ''):
        return None
    try:
        parsed = int(value)
    except (ValueError, TypeError) as error:
        raise ValidationError(f'{label} должно быть целым числом.') from error
    if not minimum <= parsed <= maximum:
        raise ValidationError(f'{label} должно быть от {minimum} до {maximum}.')
    return parsed


def optional_id(fields, name):
    return integer(fields.get(name), label='Идентификатор', optional=True)


def form_values():
    return request.form.to_dict()


def form_redirect(operation, success, path):
    """Схема POST → redirect → GET сохраняет статус без повторной записи по F5."""
    try:
        operation()
    except AppError as error:
        flash(str(error), 'error')
    else:
        flash(success, 'success')
    return redirect(path, code=303)


def checkbox(value):
    return value in (True, 'on', 'true', '1', 1)


def clean_search(value):
    return re.sub(r'\s+', ' ', value or '').strip()[:180]
