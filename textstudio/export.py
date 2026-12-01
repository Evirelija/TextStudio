"""Формирование файлов из сохранённого текста и агрегированных показателей."""

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
from io import BytesIO, StringIO
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .ml import DOMAINS
from .store import ValidationError


FORMATS = ('docx', 'xlsx', 'txt', 'csv')
MIME_TYPES = {
    'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    'xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    'txt': 'text/plain; charset=utf-8',
    'csv': 'text/csv; charset=utf-8',
}
INVALID_XML_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]')
INVALID_FILENAME_CHARS = re.compile(r'[^\w .-]+', re.UNICODE)
BANNER = '2547B8'
INK = '162340'
SCREEN = 'EFF3FF'


@dataclass(frozen=True)
class Export:
    stream: BytesIO
    filename: str
    mimetype: str


def office_text(value):
    return INVALID_XML_CHARS.sub('', str('' if value is None else value))


def filename(title, entity_id, suffix):
    safe = INVALID_FILENAME_CHARS.sub(' ', str(title))
    safe = re.sub(r'\s+', ' ', safe).strip(' .-')[:72].rstrip(' .-')
    tail = f'-{entity_id}' if entity_id is not None else ''
    # Префикс также защищает имена, зарезервированные Windows (CON, AUX, NUL).
    return f'TextStudio-{safe or "текст"}{tail}.{suffix}'


def label_for(genre):
    return DOMAINS.get(genre, genre or '—')


def generation_metadata(record):
    return (
        ('Тема исходного запроса', record.get('prompt', '')),
        ('Жанр', label_for(record.get('genre'))),
        ('Проект', record.get('project_name') or 'Без проекта'),
        ('Модель', record.get('model_name') or '—'),
        ('Слова', record.get('word_count') or len(str(record.get('content', '')).split())),
        ('Начальное число генератора', record.get('seed', '')),
        ('Создано', record.get('created_at', '')),
    )


def csv_value(value):
    if not isinstance(value, str):
        return value
    if value.startswith(('\t', '\r', '\n')) or value.lstrip().startswith(('=', '+', '-', '@')):
        # Текст пользователя должен оставаться текстом при открытии CSV в таблице.
        return "'" + value
    return value


def csv_rows(rows):
    stream = StringIO(newline='')
    writer = csv.writer(stream, delimiter=';')
    for row in rows:
        writer.writerow([csv_value(value) for value in row])
    return BytesIO(stream.getvalue().encode('utf-8-sig'))


def paragraph_chunks(content, limit=30000):
    """Учитывает ограничение Excel на длину текста в ячейке."""
    for paragraph in content.splitlines():
        if not paragraph.strip():
            continue
        for start in range(0, len(paragraph), limit):
            yield paragraph[start:start + limit]


def docx_generation(record):
    doc = Document()
    doc.core_properties.title = office_text(record['title'])
    doc.core_properties.subject = 'Текст, подготовленный в TextStudio'
    page = doc.sections[0]
    page.top_margin = Cm(1.8)
    page.bottom_margin = Cm(1.8)
    page.left_margin = Cm(2.1)
    page.right_margin = Cm(2.1)

    normal = doc.styles['Normal']
    normal.font.name = 'Arial'
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_after = Pt(8)
    caption = doc.add_paragraph()
    mark = caption.add_run('TEXTSTUDIO')
    mark.bold = True
    mark.font.size = Pt(10)
    mark.font.color.rgb = RGBColor.from_string(BANNER)
    doc.add_heading(office_text(record['title']), level=0)
    for paragraph in paragraph_chunks(office_text(record['content'])):
        doc.add_paragraph(paragraph)

    if record.get('notes'):
        doc.add_heading('Заметки', level=2)
        doc.add_paragraph(office_text(record['notes']))
    doc.add_heading('Параметры текста', level=2)
    table = doc.add_table(rows=0, cols=2)
    table.style = 'Light Shading Accent 1'
    for title, value in generation_metadata(record):
        cells = table.add_row().cells
        cells[0].text = title
        cells[1].text = office_text(value if value is not None else '—')
    footer = page.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('TextStudio  ·  Экспорт документа').font.size = Pt(9)
    stream = BytesIO()
    doc.save(stream)
    return stream


def xlsx_sheet(sheet, header, rows, widths, *, long_column=None):
    sheet.append(header)
    sheet.freeze_panes = 'A2'
    for cell in sheet[1]:
        cell.fill = PatternFill('solid', fgColor=BANNER)
        cell.font = Font(name='Calibri', bold=True, color='FFFFFF')
        cell.alignment = Alignment(vertical='center')
    sheet.row_dimensions[1].height = 24
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    for row_number, values in enumerate(rows, 2):
        for column, value in enumerate(values, 1):
            cell = sheet.cell(row=row_number, column=column)
            if isinstance(value, str):
                cell.value = office_text(value)[:32767]
                # openpyxl трактует строку, начинающуюся с «=», как формулу по умолчанию.
                cell.data_type = 's'
            else:
                cell.value = value
            cell.alignment = Alignment(vertical='top', wrap_text=True)
            if row_number % 2 == 0:
                cell.fill = PatternFill('solid', fgColor=SCREEN)
        if long_column and len(values) >= long_column:
            text = str(values[long_column - 1] or '')
            sheet.row_dimensions[row_number].height = min(270, 17 * (1 + len(text) // 78))
    sheet.auto_filter.ref = sheet.dimensions


def save_workbook(book):
    stream = BytesIO()
    book.save(stream)
    book.close()
    return stream


def xlsx_generation(record):
    book = Workbook()
    book.properties.title = office_text(record['title'])
    sheet = book.active
    sheet.title = 'Текст'
    pieces = list(enumerate(paragraph_chunks(record['content']), 1))
    xlsx_sheet(sheet, ('Фрагмент', 'Текст'), pieces, (14, 96), long_column=2)
    attributes = book.create_sheet('Параметры')
    rows = [('Заголовок', record['title']), *generation_metadata(record)]
    if record.get('notes'):
        rows.append(('Заметки', record['notes']))
    xlsx_sheet(attributes, ('Поле', 'Значение'), rows, (31, 75), long_column=2)
    return save_workbook(book)


def txt_generation(record):
    payload = record['title'] + '\r\n\r\n' + record['content'] + '\r\n'
    return BytesIO(payload.encode('utf-8-sig'))


def csv_generation(record):
    pieces = enumerate(paragraph_chunks(record['content']), 1)
    return csv_rows((('Заголовок', 'Фрагмент', 'Текст'), *((record['title'], num, line) for num, line in pieces)))


def build_generation(record, file_format):
    builders = {'docx': docx_generation, 'xlsx': xlsx_generation, 'txt': txt_generation, 'csv': csv_generation}
    if file_format not in builders:
        raise ValidationError('Доступные форматы экспорта: DOCX, XLSX, TXT и CSV.')
    stream = builders[file_format](record)
    stream.seek(0)
    return Export(stream, filename(record['title'], record['id'], file_format), MIME_TYPES[file_format])


def build_statistics(statistics):
    book = Workbook()
    book.properties.title = 'Отчёт об использовании TextStudio'
    totals = book.active
    totals.title = 'Сводка'
    labels = {
        'generations': 'Тексты', 'projects': 'Проекты', 'favorites': 'Избранное',
        'exports': 'Экспорт', 'datasets': 'Корпусы', 'evaluations': 'Оценки модели',
    }
    rows = [(labels.get(key, key), value) for key, value in statistics['counts'].items()]
    if statistics.get('average_rating') is not None:
        rows.append(('Средняя оценка', statistics['average_rating']))
    xlsx_sheet(totals, ('Показатель', 'Значение'), rows, (34, 21))
    genres = [(label_for(item['genre']), item['count']) for item in statistics['genre_counts']]
    xlsx_sheet(book.create_sheet('Жанры'), ('Жанр', 'Тексты'), genres, (34, 18))
    dates = [(item['day'], item['count']) for item in statistics['daily']]
    xlsx_sheet(book.create_sheet('Динамика'), ('Дата', 'Тексты'), dates, (22, 18))
    formats = [(item['format'].upper(), item['count']) for item in statistics['exports_by_format']]
    xlsx_sheet(book.create_sheet('Форматы'), ('Формат', 'Выгрузки'), formats, (24, 18))
    file = save_workbook(book)
    file.seek(0)
    date = datetime.now(timezone.utc).date().isoformat()
    return Export(file, f'TextStudio-Отчёт-{date}.xlsx', MIME_TYPES['xlsx'])
