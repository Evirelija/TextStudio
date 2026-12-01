param(
    [string]$Python = 'python',
    [string]$OutputDirectory = (Join-Path $PSScriptRoot 'dist'),
    [string]$WorkDirectory = (Join-Path $PSScriptRoot 'build')
)

$ErrorActionPreference = 'Stop'
$ProjectSpec = Join-Path $PSScriptRoot 'TextStudio.spec'

# Файл сборки перечисляет SQL, шаблоны, стили и корпуса внутри программы.
& $Python -m PyInstaller --noconfirm --distpath $OutputDirectory --workpath $WorkDirectory $ProjectSpec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller завершился с кодом $LASTEXITCODE. Проверьте requirements-build.txt."
}

$Program = Join-Path $OutputDirectory 'TextStudio.exe'
if (-not (Test-Path -LiteralPath $Program -PathType Leaf)) {
    throw "Ожидаемый исполняемый файл не найден: $Program"
}
Get-Item -LiteralPath $Program
