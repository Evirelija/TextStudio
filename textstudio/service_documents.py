"""Сборка сервисных документов из проверенных сведений клиента."""

from dataclasses import dataclass
from datetime import time
import re

from .ml.options import ModelError
from .ml.text import count_words, split_sentences, title_case


MODEL_NAME = 'Сервисный шаблон TextStudio'
KIND_LABELS = {
    'visit_memo': 'Памятка перед визитом',
    'reschedule': 'Уведомление о переносе визита',
    'registration': 'Подтверждение регистрации заявки',
}
FIELD_LIMITS = {
    'visit_day': ('день или дату визита', 60),
    'previous_day': ('прежний день визита', 60),
    'access_instruction': ('инструкцию по доступу', 170),
    'reply_instruction': ('способ ответа клиента', 170),
    'change_reason': ('причину переноса', 170),
    'request_number': ('номер заявки', 40),
    'request_subject': ('назначение заявки', 170),
    'materials': ('перечень материалов от клиента', 170),
    'followup': ('следующий шаг', 170),
}
WEEKDAYS = {
    'понедельник': 'понедельника', 'вторник': 'вторника', 'среда': 'среду|среды',
    'четверг': 'четверга', 'пятница': 'пятницу|пятницы', 'суббота': 'субботу|субботы',
    'воскресенье': 'воскресенья',
}
DAY_FORMS = {
    form: weekday
    for weekday, ending_forms in WEEKDAYS.items()
    for form in (weekday, *ending_forms.split('|'))
}
DAY = r'(?:' + '|'.join(DAY_FORMS) + r'|\d{1,2}\.\d{1,2}(?:\.\d{2,4})?|\d{4}-\d{2}-\d{2})'
CLOCK = r'\d{1,2}:\d{2}'
INTERVAL = rf'(?:\bс\s+)?({CLOCK})\s*(?:до|[–—-])\s*({CLOCK})'
NUMBER = r'\bзаявк[а-яё]*\s*№\s*([а-яёa-z0-9][а-яёa-z0-9/_–‑-]{0,39})(?![\w/–‑-])'
OPENINGS = (
    'Здравствуйте!', 'Добрый день!', '',
    'Уважаемый клиент!', 'Приветствуем вас!',
)


def capture(pattern, prompt):
    match = re.search(pattern, prompt, re.IGNORECASE)
    return match.group(1).strip() if match else ''


def day_name(value):
    return DAY_FORMS.get(value.casefold(), value)


def visit_facts(prompt):
    visit = re.search(INTERVAL, prompt, re.IGNORECASE)
    found_day = capture(rf'\b(?:в|во|на)\s+({DAY})(?!\w)', prompt)
    return {
        'visit_day': day_name(found_day),
        'visit_start': visit.group(1) if visit else '',
        'visit_end': visit.group(2) if visit else '',
    }


def infer_document(prompt):
    purpose = split_sentences(prompt)
    instruction = next(purpose, '')
    if re.search(r'\b(?:регистрац|зарегистрир)', instruction, re.I):
        number = capture(NUMBER, prompt)
        if number:
            return 'registration', {
                'request_number': number,
                'request_subject': capture(rf'{re.escape(number)}\s+на\s+([^.!?]+)', instruction),
                'materials': capture(r'\bпопросите\s+(?:прислать|отправить|предоставить)\s+([^.!?]+)', prompt),
                'followup': capture(r'\bсообщите[,\s]+что\s+([^.!?]+)', prompt),
            }
    if not re.search(r'\b(?:визит|выезд|осмотр)[а-яё]*\b', instruction, re.I):
        return '', {}
    dates = visit_facts(prompt)
    if not any(dates.values()):
        return '', {}
    if re.search(r'\bперен(?:ос|ёс|ес)', instruction, re.I):
        confirmation = capture(r'\b(?:подтвердить|подтвердите)\s+([^.!?]+)', prompt)
        move = re.search(rf'\bс[о]?\s+({DAY})\s+на\s+({DAY})(?!\w)', prompt, re.I)
        previous_day = ''
        if move:
            previous_day, new_day = move.groups()
            dates['visit_day'] = day_name(new_day)
        return 'reschedule', {
            **dates,
            'previous_day': day_name(previous_day),
            'change_reason': capture(r'\bпричина(?: переноса)?\s*[:—–-]\s*([^.!?]+)', prompt)
                or capture(r'\b(из-за\s+[^.!?]+)', prompt),
            'reply_instruction': f'Подтвердите {confirmation}' if confirmation else '',
        }
    if re.search(r'\bпамятк', instruction, re.I):
        access = re.search(
            r'\b(освободить|освободите|обеспечить|обеспечьте)\s+([^.!?]+)', prompt, re.I,
        )
        instruction = ''
        if access:
            action, object_text = (value.strip() for value in access.groups())
            if action.casefold().startswith('освоб'):
                if re.match(r'доступ\b', object_text, re.I):
                    instruction = f'Обеспечьте свободный {object_text}'
                else:
                    instruction = f'Освободите {object_text}'
            else:
                instruction = f'Обеспечьте {object_text}'
        reply = capture(r'\b(?:ответить|ответьте)\s+([^.!?]+)', prompt)
        return 'visit_memo', {
            **dates,
            'access_instruction': instruction,
            'reply_instruction': f'Для переноса визита ответьте {reply}' if reply else '',
        }
    return '', {}


def field_text(values, name, *, optional=False):
    label, maximum = FIELD_LIMITS[name]
    value = ' '.join(values.get(name, '').split())
    if not value and not optional:
        raise ModelError(f'Укажите {label}. Заполните сведения в форме типового документа.')
    if len(value) > maximum:
        raise ModelError(f'Сократите поле «{label}» до {maximum} символов.')
    return value


def visit_hours(values):
    def parse(name):
        raw = values.get(name, '').strip()
        if not re.fullmatch(CLOCK, raw):
            raise ModelError('Укажите начало и конец визита в формате ЧЧ:ММ.')
        hour, minute = map(int, raw.split(':'))
        try:
            return time(hour, minute)
        except ValueError as error:
            raise ModelError('Укажите действительное время начала и окончания визита.') from error

    start, end = parse('visit_start'), parse('visit_end')
    if start >= end:
        raise ModelError('Время окончания визита должно быть позже времени начала.')
    return {'visit_start': start.isoformat(timespec='minutes'), 'visit_end': end.isoformat(timespec='minutes')}


def sentence(value):
    value = title_case(value)
    return value if value.endswith(('.', '!', '?', '…')) else value + '.'


@dataclass(frozen=True, slots=True)
class ServiceDocument:
    kind: str
    fields: dict[str, str]

    def generate(self, *, seed, opening, max_words):
        values = self.fields
        if self.kind == 'registration':
            subject = values['request_subject']
            registration = f'Заявка № {values["request_number"]}'
            if subject:
                registration += f' на {subject}'
            lines = [
                f'{registration} зарегистрирована',
                f'Пришлите, пожалуйста, {values["materials"]}', values['followup'],
            ]
        else:
            interval = f'Время визита — с {values["visit_start"]} до {values["visit_end"]}'
            if self.kind == 'reschedule':
                lines = ['Визит мастера перенесён']
                if values['previous_day']:
                    lines.append(f'Прежний день визита — {values["previous_day"]}')
                lines.extend((f'Новый день визита — {values["visit_day"]}', interval))
                reason = values['change_reason']
                if reason.casefold().startswith('из-за '):
                    lines[0] += f' {reason}'
                else:
                    lines.append(f'Причина переноса — {reason}')
            else:
                lines = [f'День визита мастера — {values["visit_day"]}', interval, values['access_instruction']]
            lines.append(values['reply_instruction'])
        paragraphs = [' '.join(map(sentence, lines[:-1])), sentence(lines[-1])]
        greeting = OPENINGS[opening]
        if greeting:
            paragraphs.insert(0, greeting)
        result = '\n\n'.join(paragraphs)
        size = count_words(result)
        if size > max_words and greeting:
            result = '\n\n'.join(paragraphs[1:])
            size = count_words(result)
        if size > max_words:
            raise ModelError('Лимит слов слишком мал для документа со всеми сведениями. Увеличьте его.')
        return {
            'text': result, 'seed': seed, 'score': None, 'word_count': size,
            'sentence_count': sum(1 for _ in split_sentences(result)),
            'metrics': {'service_document': {'kind': self.kind, 'fields': values}},
        }


def resolve_document(fields, prompt, domain):
    kind = fields.get('document_kind') or 'auto'
    if kind == 'free' or (kind == 'auto' and domain not in {'business', 'general'}):
        return None
    if kind == 'auto':
        kind, fields = infer_document(prompt)
        if not kind:
            return None
    if kind not in KIND_LABELS:
        raise ModelError('Выберите доступный вид документа.')
    if kind == 'registration':
        facts = {name: field_text(fields, name) for name in ('request_number', 'materials', 'followup')}
        facts['request_subject'] = field_text(fields, 'request_subject', optional=True)
    else:
        facts = {'visit_day': day_name(field_text(fields, 'visit_day')), **visit_hours(fields)}
        facts['reply_instruction'] = field_text(fields, 'reply_instruction')
        if kind == 'visit_memo':
            facts['access_instruction'] = field_text(fields, 'access_instruction')
        else:
            facts['previous_day'] = day_name(field_text(fields, 'previous_day', optional=True))
            facts['change_reason'] = field_text(fields, 'change_reason')
    return ServiceDocument(kind, facts)
