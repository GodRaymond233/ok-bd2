param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$deploy = Get-Item -LiteralPath 'deploy.txt'
if ([IO.File]::ReadAllBytes($deploy.FullName) -contains 13) {
    throw 'deploy.txt must use LF line endings.'
}
$entries = @(Get-Content -LiteralPath $deploy.FullName -Encoding UTF8 | Where-Object { $_ })
if ($entries -cnotcontains 'ocr_bundle/onnxocr') {
    throw 'deploy.txt is missing the bundled OCR directory.'
}
foreach ($entry in $entries) {
    if (-not (Test-Path -LiteralPath $entry)) {
        throw "Missing update payload entry: $entry"
    }
}
if ((Get-Content -LiteralPath 'requirements.txt' -Raw) -match '(?im)^\s*(ok-script|onnxocr-ppocrv6)\b') {
    throw "requirements.txt still lists an inlined package: $($Matches[1])"
}

$probe = @'
import sys
from importlib import metadata
from pathlib import Path

root = Path.cwd().resolve()
sys.path.insert(0, str(root / "ocr_bundle"))
original_distribution = metadata.distribution

def distribution(name):
    if name.lower().replace("_", "-") == "ok-script":
        raise metadata.PackageNotFoundError(name)
    return original_distribution(name)

metadata.distribution = distribution
from src.compat.windows_hwnd import OK_SCRIPT_VERSION_FILE, _SUPPORTED_VERSION

marker = root / "ok" / OK_SCRIPT_VERSION_FILE
version = marker.read_text("utf-8").strip()
from packaging.version import Version
assert version and str(Version(version)) == version, "Invalid inlined ok-script version"

import ok
assert Path(ok.__file__).resolve().parent == root / "ok", ok.__file__
from src import config
from ok.util import window
assert getattr(window, "_ok_bd2_signed_hwnd_enabled", False) == (version == _SUPPORTED_VERSION)
print(f"Inlined startup verified: ok-script {version}, app {config.runtime_version()}")
'@
& $Python -c $probe
if ($LASTEXITCODE -ne 0) { throw 'Inlined update payload startup failed.' }
