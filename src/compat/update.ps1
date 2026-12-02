param(
    [Parameter(Mandatory)][string]$Launcher,
    [Parameter(Mandatory)][string]$Working,
    [Parameter(Mandatory)][string]$Target,
    [Parameter(Mandatory)][string]$Previous,
    [Parameter(Mandatory)][int]$ClientPid
)
$ErrorActionPreference = 'Stop'
$jobFolder = Get-Item -LiteralPath $PSScriptRoot
if ($jobFolder.Name -notlike 'ok-bd2-update-*' -or
    $jobFolder.Parent.FullName -ne [IO.Path]::GetTempPath().TrimEnd('\')) {
    throw 'Start version changes from the installed client.'
}
$response = Join-Path $PSScriptRoot 'response.json'
$ready = Join-Path $PSScriptRoot 'ready'
try {
    $client = Get-Process -Id $ClientPid -ErrorAction Stop
    [IO.File]::WriteAllText($ready, '')
    if (-not $client.WaitForExit(60000)) {
        throw 'The client did not exit. The update was cancelled.'
    }
    # PyAppify forwards requests to an existing launcher, including another installation.
    $other = Get-Process -Name 'ok-bd2', 'pyappify' -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -ne $Launcher }
    if ($other) { throw 'Close the launcher of the other installation before updating.' }
    $request = Start-Process -FilePath $Launcher -WorkingDirectory (Split-Path $Launcher) `
        -ArgumentList @('--update-to-version', $Target, '--response-file', "`"$response`"") -PassThru
    $deadline = [DateTime]::UtcNow.AddMinutes(30)
    $result = $null
    while ([DateTime]::UtcNow -lt $deadline) {
        if (Test-Path -LiteralPath $response) {
            try { $result = Get-Content -LiteralPath $response -Raw -Encoding UTF8 | ConvertFrom-Json }
            catch { $result = $null }
            if ($null -ne $result) { break }
        }
        if ($request.HasExited -and $request.ExitCode -ne 0) { throw "Launcher exit $($request.ExitCode)" }
        Start-Sleep -Milliseconds 250
    }
    if ($null -eq $result -or $result.updated -ne $true -or $result.version -ne $Target -or $result.error) {
        throw "Could not confirm update to $Target. $($result.error)"
    }
    $env:PYAPPIFY_APP_VERSION = $Target
    $env:PYAPPIFY_APP_STARTING_VERSION = $Previous
    $env:PYAPPIFY_EXECUTABLE = $Launcher
    $env:PYAPPIFY_UPDATE_NOTE = ''
    Remove-Item Env:PYAPPIFY_PID -ErrorAction SilentlyContinue
    $running = Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($Launcher)) `
        -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Launcher } | Select-Object -First 1
    if ($running) { $env:PYAPPIFY_PID = [string]$running.Id }
    $python = Join-Path (Split-Path $Working) 'python/pythonw.exe'
    Start-Process -FilePath $python -WorkingDirectory $Working `
        -ArgumentList @("`"$(Join-Path $Working 'main.py')`"") -WindowStyle Hidden
} catch {
    if (-not [IO.File]::Exists($ready)) { throw }
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'ok-bd2 update', 'OK', 'Error') | Out-Null
} finally {
    Remove-Item -LiteralPath $ready -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $response -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $PSScriptRoot -ErrorAction SilentlyContinue
}
