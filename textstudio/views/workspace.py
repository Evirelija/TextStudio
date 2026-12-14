"""Рабочий процесс от запроса к модели до редактирования и экспорта."""

import secrets
from time import perf_counter

from flask import Blueprint, flash, g, redirect, render_template, request, send_file

from ..export import FORMATS, build_generation, build_statistics
from ..ml import GenerationOptions, ModelError
from ..ml.options import normalize_prompt
from ..service_documents import KIND_LABELS, MODEL_NAME as SERVICE_MODEL_NAME, OPENINGS, resolve_document
from ..store import AppError, Conflict, NotFound, ValidationError
from .common import checkbox, clean_search, engine, form_redirect, form_values, integer, optional_id, signed_in, store


pages = Blueprint('workspace', __name__)
MODEL_NAME = 'N-граммная модель TextStudio'
MAX_SEED = (1 << 31) - 1
FORM_PARAMETERS = ('genre', 'length', 'temperature', 'order', 'top_k', 'seed')


def generation_options(fields):
    try:
        temperature = float(str(fields.get('temperature', '0.85')).replace(',', '.'))
    except ValueError as error:
        raise ValidationError('Температура должна быть числом от 0,2 до 2.') from error
    return GenerationOptions(
        domain=fields.get('genre', 'general'),
        order=integer(fields.get('order', 3), label='Порядок', minimum=2, maximum=5),
        temperature=temperature,
        top_k=integer(fields.get('top_k', 18), label='Top-k', maximum=80),
        max_words=integer(fields.get('length', 95), label='Число слов', minimum=20, maximum=300),
        seed=integer(fields.get('seed'), label='Начальное число', minimum=0, maximum=MAX_SEED, optional=True),
    )


def generator_initial(user, query):
    library = store()
    preferences = library.get_settings(user)
    fields = {
        key: preferences['default_' + key]
        for key in FORM_PARAMETERS if 'default_' + key in preferences
    }
    source_id = optional_id(query, 'source_id')
    if source_id is not None:
        source = library.get_generation(user, source_id)
        initial = source['revisions'][-1]['metrics'] if source['revisions'] else {}
        document = initial.get('service_document')
        if document:
            fields.update(document['fields'])
            fields.update({key: source[key] for key in FORM_PARAMETERS})
            fields.update(document_kind=document['kind'], prompt=source['prompt'], title=source['title'])
    prefill = optional_id(query, 'profile_id')
    if prefill is not None:
        selected = library.get_model_profile(user, prefill)
        fields.update({key: selected[key] for key in FORM_PARAMETERS if selected.get(key) is not None})
        fields['profile_id'] = prefill
    prefill = optional_id(query, 'template_id')
    if prefill is not None:
        selected = library.get_template(user, prefill)
        fields.update(template_id=prefill, prompt=selected['prompt'])
        if not fields.get('profile_id'):
            fields['genre'] = selected['genre']
    for key in ('prompt', 'genre', 'project_id'):
        if query.get(key):
            maximum = 500 if key == 'prompt' else 40
            fields[key] = query[key][:maximum]
    return fields


def generator_view(fields, status=200):
    library = store()
    return render_template(
        'generator.html',
        form=fields,
        settings=library.get_settings(g.user),
        projects=library.list_projects(g.user, status='active'),
        templates=library.list_templates(g.user),
        datasets=library.list_datasets(g.user),
        profiles=library.list_profiles(g.user),
    ), status


def generation_references(library, user, fields):
    # Валидируем выбранные ресурсы до вычислений. Слой хранения повторяет проверку
    # в транзакции записи на случай изменения связей из другой вкладки.
    result = {key: optional_id(fields, key) for key in ('project_id', 'template_id', 'dataset_id', 'profile_id')}
    if result['project_id']:
        selected = library.get_project(user, result['project_id'])
        if selected['status'] != 'active':
            raise ValidationError('Выберите активный проект.')
    if result['template_id']:
        library.get_template(user, result['template_id'])
    if result['profile_id']:
        library.get_model_profile(user, result['profile_id'])
    documents = library.dataset_texts(user, result['dataset_id']) if result['dataset_id'] else ()
    if result['dataset_id'] and not documents:
        raise ValidationError('Добавьте хотя бы один документ в выбранный корпус.')
    return result, documents


def assemble_variants(user, fields):
    library = store()
    raw_prompt = fields.get('prompt', '')
    mode = fields.get('document_kind') or 'auto'
    prompt = normalize_prompt(raw_prompt) if raw_prompt.strip() or mode in {'auto', 'free'} else ''
    title = fields.get('title', '').strip()
    if len(title) > 150:
        raise ValidationError('Заголовок должен содержать до 150 символов.')
    options = generation_options(fields)
    document = resolve_document(fields, prompt, options.domain)
    if document and not prompt:
        prompt = KIND_LABELS[document.kind]
    title = title or (prompt if len(prompt) <= 90 else prompt[:87].rstrip() + '…')
    count = integer(fields.get('variants', 1), label='Количество вариантов', maximum=5)
    references, documents = generation_references(library, user, fields)
    first_seed = options.seed if options.seed is not None else secrets.randbelow(MAX_SEED + 1)
    results = []
    for index in range(count):
        seed = (first_seed + index) % (MAX_SEED + 1)
        started = perf_counter()
        if document:
            opening = (first_seed + index) % len(OPENINGS)
            result = document.generate(seed=seed, opening=opening, max_words=options.max_words)
        else:
            result = engine().generate(
                prompt, domain=options.domain, order=options.order, temperature=options.temperature,
                top_k=options.top_k, max_words=options.max_words, seed=seed, documents=documents,
            )
        # Фиксируем ровно те настройки, которые определили результат, для повторного запуска.
        results.append({
            'title': title if count == 1 else f'{title[:135]} · {index + 1}',
            'prompt': prompt,
            'content': result['text'],
            'genre': options.domain,
            'length': options.max_words,
            'temperature': options.temperature,
            'order': options.order,
            'top_k': options.top_k,
            'seed': result['seed'],
            'score': result['score'],
            'word_count': result['word_count'],
            'sentence_count': result['sentence_count'],
            'metrics': result['metrics'],
            'model_name': SERVICE_MODEL_NAME if document else MODEL_NAME,
            'elapsed_ms': round((perf_counter() - started) * 1000),
            'tag_names': fields.get('tags', ''),
            **references,
        })
    return library.save_generations(user, results)


@pages.get('/')
@signed_in
def dashboard():
    return render_template('dashboard.html', **store().dashboard(g.user))


@pages.route('/generate', methods=('GET', 'POST'))
@signed_in
def generate():
    if request.method == 'GET':
        return generator_view(generator_initial(g.user, request.args))
    fields = form_values()
    try:
        results = assemble_variants(g.user, fields)
    except (ModelError, AppError) as error:
        flash(str(error), 'error')
        return generator_view(fields, 400)
    if len(results) == 1:
        flash('Текст сгенерирован и сохранён в истории.', 'success')
    else:
        flash(f'Сгенерировано вариантов: {len(results)}. Все варианты доступны в истории.', 'success')
    return redirect(f'/history/{results[0]["id"]}', code=303)


@pages.get('/history')
@signed_in
def history():
    genre = request.args.get('genre', '')
    filters = {
        'query': clean_search(request.args.get('query') or request.args.get('q')),
        'project_id': optional_id(request.args, 'project_id'),
        'favorite': checkbox(request.args.get('favorite')),
        'genre': genre,
    }
    pagination = store().paginate_generations(g.user, page=request.args.get('page', '1'), **filters)
    return render_template(
        'history.html', pagination=pagination,
        projects=store().list_projects(g.user), filters=filters,
    )


@pages.route('/history/<int:generation_id>', methods=('GET', 'POST'))
@signed_in
def generation(generation_id):
    library = store()
    fields = {}
    status = 200
    if request.method == 'POST':
        fields = form_values()
        fields['tag_names'] = fields.get('tags', '')
        try:
            library.revise_generation(g.user, generation_id, fields)
        except AppError as error:
            flash(str(error), 'error')
            status = 409 if isinstance(error, Conflict) else 400
        else:
            flash('Изменения сохранены.', 'success')
            return redirect(f'/history/{generation_id}', code=303)
    record = library.get_generation(g.user, generation_id)
    return render_template('generation.html', generation=record, form=fields, formats=FORMATS, conflict=status == 409), status


@pages.post('/history/<int:generation_id>/favorite')
@signed_in
def favorite(generation_id):
    return form_redirect(lambda: store().toggle_favorite(g.user, generation_id), 'Избранное обновлено.', f'/history/{generation_id}')


@pages.post('/history/<int:generation_id>/feedback')
@signed_in
def feedback(generation_id):
    return form_redirect(lambda: store().save_feedback(g.user, generation_id, form_values()), 'Оценка сохранена.', f'/history/{generation_id}')


@pages.post('/history/<int:generation_id>/revisions/<int:version>/restore')
@signed_in
def restore_revision(generation_id, version):
    expected_version = request.form.get('version')
    return form_redirect(
        lambda: store().restore_revision(g.user, generation_id, version, expected_version=expected_version),
        'Версия восстановлена.', f'/history/{generation_id}',
    )


@pages.post('/history/<int:generation_id>/delete')
@signed_in
def delete_generation(generation_id):
    return form_redirect(lambda: store().delete_generation(g.user, generation_id), 'Текст удалён.', '/history')


def attachment(file):
    return send_file(file.stream, as_attachment=True, download_name=file.filename, mimetype=file.mimetype, max_age=0)


@pages.get('/history/<int:generation_id>/export/<file_format>')
@signed_in
def export_generation(generation_id, file_format):
    library = store()
    if file_format not in FORMATS:
        raise NotFound('Формат экспорта не найден.')
    file = build_generation(library.get_generation(g.user, generation_id), file_format)
    # Flask автоматически разрешает HEAD для GET. Запрос заголовков не считается выгрузкой.
    if request.method == 'GET':
        library.log_export(g.user, generation_id, file_format, file.filename)
    return attachment(file)


@pages.get('/reports')
@signed_in
def reports():
    library = store()
    return render_template('reports.html', exports=library.list_exports(g.user), **library.statistics(g.user))


@pages.get('/reports/export')
@signed_in
def report_export():
    return attachment(build_statistics(store().statistics(g.user)))
