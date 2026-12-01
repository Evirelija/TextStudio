# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path


root = Path(SPECPATH).resolve()
# Текстовые ресурсы загружаются по тем же относительным путям, что и в исходниках.
datas = [
    (str(root / 'database' / 'schema.sql'), 'database'),
    (str(root / 'textstudio' / 'templates'), 'textstudio/templates'),
    (str(root / 'textstudio' / 'static'), 'textstudio/static'),
    (str(root / 'textstudio' / 'ml' / 'data'), 'textstudio/ml/data'),
]

analysis = Analysis(
    [str(root / 'main.py')],
    pathex=[str(root)],
    datas=datas,
    hiddenimports=[],
    excludes=['numpy', 'pandas', 'matplotlib'],
    noarchive=False,
)
archive = PYZ(analysis.pure)
program = EXE(
    archive,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    name='TextStudio',
    console=True,
    debug=False,
    strip=False,
    upx=False,
)
