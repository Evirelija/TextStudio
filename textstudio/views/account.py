"""Вход, личный кабинет, настройки и управление учётными записями."""

from flask import Blueprint, flash, g, redirect, render_template, request, session

from ..store import AppError, AuthError, ValidationError
from .common import access, checkbox, form_redirect, form_values, signed_in, store


pages = Blueprint('account', __name__)


def set_identity(user):
    # При входе и смене пароля выдаётся новая сессия с новым CSRF-токеном.
    session.clear()
    session.permanent = True
    session['identity'] = [user['id'], user['session_version']]


@pages.route('/login', methods=('GET', 'POST'))
def login():
    if g.user:
        return redirect('/')
    if request.method == 'GET':
        return render_template('login.html')
    fields = form_values()
    username = fields.get('username', '').strip()[:64]
    try:
        user = store().authenticate(username, fields.get('password', ''))
    except (AuthError, ValidationError) as error:
        flash(str(error), 'error')
        return render_template('login.html', username=username, form={'username': username}), 401
    set_identity(user)
    return redirect('/', code=303)


@pages.post('/logout')
@signed_in
def logout():
    store().logout(g.user)
    session.clear()
    return redirect('/login', code=303)


@pages.route('/profile', methods=('GET', 'POST'))
@signed_in
def profile():
    if request.method == 'POST':
        return form_redirect(lambda: store().update_profile(g.user, form_values()), 'Профиль обновлён.', '/profile')
    return render_template('profile.html', profile=g.user, counts=store().dashboard(g.user)['counts'])


@pages.post('/profile/password')
@signed_in
def password():
    fields = form_values()
    new_password = fields.get('new_password', '')
    repeated = fields.get('repeat_password', fields.get('confirm_password', new_password))
    if new_password != repeated:
        flash('Подтверждение пароля не совпадает с новым паролем.', 'error')
        return redirect('/profile', code=303)
    try:
        store().change_password(g.user, fields.get('current_password', ''), new_password)
    except AppError as error:
        flash(str(error), 'error')
    else:
        set_identity(store().get_user(g.user['id']))
        flash('Пароль изменён. Старые сеансы закрыты.', 'success')
    return redirect('/profile', code=303)


@pages.route('/settings', methods=('GET', 'POST'))
@signed_in
def settings():
    if request.method == 'POST':
        return form_redirect(lambda: store().update_settings(g.user, form_values()), 'Настройки сохранены.', '/settings')
    return render_template('settings.html', settings=store().get_settings(g.user))


@pages.route('/admin', methods=('GET', 'POST'))
@access('admin')
def admin():
    if request.method == 'POST':
        fields = form_values()
        fields['active'] = checkbox(fields.get('active', 'on'))
        return form_redirect(lambda: store().save_user(g.user, fields), 'Учётная запись создана.', '/admin')
    return render_template('admin.html', users=store().list_users(g.user), audit=store().list_audit(g.user))


@pages.post('/admin/<int:user_id>')
@access('admin')
def admin_update(user_id):
    fields = form_values()
    fields['active'] = checkbox(fields.get('active'))
    return form_redirect(lambda: store().save_user(g.user, fields, user_id), 'Учётная запись обновлена.', '/admin')


@pages.get('/help')
@signed_in
def help_page():
    return render_template('help.html')
