"""Подсчёт логических инструкций собственного Python-кода приложения."""

from pathlib import Path
import ast
import tokenize


def statement_count(path):
    with tokenize.open(path) as source:
        tree = ast.parse(source.read(), filename=str(path))
    count = 0
    for node in ast.walk(tree):
        # AST исключает пустые строки, комментарии, переносы и закрывающие скобки.
        # Отдельно исключаем документацию в виде строковых литералов-инструкций.
        if not isinstance(node, ast.stmt):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        count += 1
    return count


def main():
    root = Path(__file__).resolve().parents[1]
    paths = [root / 'main.py', *sorted((root / 'textstudio').rglob('*.py'))]
    total = 0
    for path in paths:
        count = statement_count(path)
        print(f'{count:>5}  {path.relative_to(root)}')
        total += count
    print(f'{total:>5}  Итого')
    return 0 if total >= 2000 else 1


if __name__ == '__main__':
    raise SystemExit(main())
