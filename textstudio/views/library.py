"""Проекты, переиспользуемые шаблоны, документы и проверка модели."""

from io import BytesIO
from pathlib import Path, PureWindowsPath
from time import perf_counter

from flask import Blueprint, flash, g, redirect, render_template, request, send_file

from ..config import MAX_UPLOAD_BYTES
from ..ml import DOMAINS, ModelError, document_statistics
from ..ml.corpus import DATA_PATH
from ..store import AppError, ValidationError
from .common import checkbox, engine, form_redirect, form_values, integer, optional_id, signed_in, store
from .workspace import MODEL_NAME


pages = Blueprint('library', __name__)


@pages.route('/projects', methods=('GET', 'POST'))
@signed_in
def projects():
    if request.method == 'POST':
        return form_redirect(lambda: store().save_project(g.user, form_values()), 'Проект создан.', '/projects')
    return render_template('projects.html', projects=store().list_projects(g.user))


@pages.post('/projects/<int:project_id>')
@signed_in
def update_project(project_id):
    return form_redirect(lambda: store().save_project(g.user, form_values(), project_id), 'Проект изменён.', '/projects')


@pages.post('/projects/<int:project_id>/delete')
@signed_in
def delete_project(project_id):
    return form_redirect(lambda: store().delete_project(g.user, project_id), 'Проект удалён.', '/projects')


@pages.route('/templates', methods=('GET', 'POST'))
@signed_in
def templates():
    if request.method == 'POST':
        return form_redirect(lambda: store().save_template(g.user, form_values()), 'Шаблон создан.', '/templates')
    return render_template('templates.html', templates=store().list_templates(g.user))


@pages.post('/templates/<int:template_id>')
@signed_in
def update_template(template_id):
    fields = form_values()
    fields['shared'] = checkbox(fields.get('shared'))
    return form_redirect(lambda: store().save_template(g.user, fields, template_id), 'Шаблон обновлён.', '/templates')


@pages.post('/templates/<int:template_id>/delete')
@signed_in
def delete_template(template_id):
    return form_redirect(lambda: store().delete_template(g.user, template_id), 'Шаблон удалён.', '/templates')


def dataset_url(dataset_id):
    return f'/corpora?dataset_id={dataset_id}'


@pages.route('/corpora', methods=('GET', 'POST'))
@signed_in
def corpora():
    library = store()
    if request.method == 'POST':
        try:
            created = library.save_dataset(g.user, form_values())
        except AppError as error:
            flash(str(error), 'error')
            return redirect('/corpora', code=303)
        flash('Корпус создан. Загрузите в него текстовые файлы.', 'success')
        return redirect(dataset_url(created['id']), code=303)
    datasets = library.list_datasets(g.user)
    selected = optional_id(request.args, 'dataset_id')
    if selected is None and datasets:
        selected = datasets[0]['id']
    dataset = library.get_dataset(g.user, selected) if selected is not None else None
    return render_template('corpora.html', datasets=datasets, dataset=dataset)


@pages.post('/corpora/<int:dataset_id>')
@signed_in
def update_dataset(dataset_id):
    return form_redirect(lambda: store().save_dataset(g.user, form_values(), dataset_id), 'Корпус обновлён.', dataset_url(dataset_id))


@pages.get('/corpora/sources')
@signed_in
def corpus_sources():
    return send_file(DATA_PATH / 'SOURCES.md', as_attachment=True, download_name='TextStudio-corpus-sources.md')


@pages.post('/corpora/<int:dataset_id>/delete')
@signed_in
def delete_dataset(dataset_id):
    return form_redirect(lambda: store().delete_dataset(g.user, dataset_id), 'Корпус удалён.', '/corpora')


def read_document(upload):
    if upload is None or not upload.filename:
        raise ValidationError('Выберите текстовый файл.')
    # У некоторых клиентов имя содержит Windows-путь. Используется конечное имя,
    # байты из формы никогда не записываются по присланному пути.
    name = Path(PureWindowsPath(upload.filename).name).name
    if Path(name).suffix.casefold() != '.txt':
        raise ValidationError('Поддерживаются файлы TXT в кодировке UTF-8.')
    payload = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValidationError('Размер текстового файла превышает 512 КиБ.')
    try:
        content = payload.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n').strip()
    except UnicodeDecodeError as error:
        raise ValidationError('Сохраните TXT в кодировке UTF-8 и загрузите снова.') from error
    try:
        document_statistics(content)
    except ModelError as error:
        raise ValidationError(str(error)) from error
    return {'filename': name, 'content': content}


@pages.post('/corpora/import')
@signed_in
def import_document():
    dataset_id = optional_id(request.form, 'dataset_id')
    if dataset_id is None:
        raise ValidationError('Выберите корпус для импорта файла.')
    return form_redirect(
        lambda: store().add_document(g.user, dataset_id, read_document(request.files.get('file'))),
        'Файл добавлен. Корпус доступен в генераторе и при оценке модели.', dataset_url(dataset_id),
    )


@pages.get('/corpora/<int:dataset_id>/documents/<int:document_id>/download')
@signed_in
def download_document(dataset_id, document_id):
    item = store().get_document(g.user, dataset_id, document_id)
    return send_file(
        BytesIO(item['content'].encode('utf-8-sig')), mimetype='text/plain; charset=utf-8',
        as_attachment=True, download_name=item['filename'], max_age=0,
    )


@pages.post('/corpora/<int:dataset_id>/documents/<int:document_id>/delete')
@signed_in
def delete_document(dataset_id, document_id):
    return form_redirect(lambda: store().delete_document(g.user, dataset_id, document_id), 'Документ удалён.', dataset_url(dataset_id))


def model_page(evaluation=None, fields=None, status=200):
    library = store()
    return render_template(
        'models.html', profiles=library.list_profiles(g.user), datasets=library.list_datasets(g.user),
        evaluation=evaluation, evaluations=library.list_evaluations(g.user), form=fields or {},
    ), status


@pages.route('/models', methods=('GET', 'POST'))
@signed_in
def models():
    if request.method == 'POST':
        return form_redirect(lambda: store().save_model_profile(g.user, form_values()), 'Профиль модели сохранён.', '/models')
    return model_page()


@pages.post('/models/<int:profile_id>')
@signed_in
def update_model(profile_id):
    return form_redirect(lambda: store().save_model_profile(g.user, form_values(), profile_id), 'Профиль модели обновлён.', '/models')


@pages.post('/models/<int:profile_id>/delete')
@signed_in
def delete_model(profile_id):
    return form_redirect(lambda: store().delete_model_profile(g.user, profile_id), 'Профиль модели удалён.', '/models')


@pages.post('/models/evaluate')
@signed_in
def evaluate_model():
    fields = form_values()
    library = store()
    try:
        genre = fields.get('genre', 'general')
        if genre not in DOMAINS:
            raise ValidationError('Выберите жанр обучающего корпуса.')
        order = integer(fields.get('order', 3), label='Порядок n-грамм', minimum=2, maximum=5)
        dataset_id = optional_id(fields, 'dataset_id')
        documents = library.dataset_texts(g.user, dataset_id) if dataset_id else ()
        if dataset_id and not documents:
            raise ValidationError('Добавьте документ в выбранный корпус.')
        started = perf_counter()
        result = engine().evaluate(domain=genre, order=order, documents=documents)
        name = fields.get('name', '').strip() or f'{DOMAINS[genre]} · n={order}'
        elapsed = round((perf_counter() - started) * 1000)
        library.save_evaluation(g.user, {
            'name': name, 'genre': genre, 'order': order, 'dataset_id': dataset_id,
            'model_name': MODEL_NAME, 'metrics': result, 'elapsed_ms': elapsed,
        })
    except (AppError, ModelError) as error:
        flash(str(error), 'error')
        return model_page(fields=fields, status=400)
    return model_page(evaluation=result, fields=fields)
