param(
    [string]$Conversation = "main",
    [switch]$Mock,
    [Parameter(ValueFromRemainingArguments = $true)]$Rest
)

# SurgeChat v0 one-click launcher (PowerShell).
# Sets UTF-8, clears ELECTRON_RUN_AS_NODE, changes to this script's directory
# (quoted paths handle Chinese characters), then runs the Chinese CLI.
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
Set-Location -LiteralPath $PSScriptRoot

$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) {
        Write-Host '[SurgeChat] Python not found. Edit start_surge_chat.ps1 and set $py.'
        exit 1
    }
    $py = $cmd.Source
}

$cliArgs = @('-X', 'utf8', '-m', 'surge_chat', '--conversation', $Conversation)
if ($Mock) { $cliArgs += '--mock' }
if ($Rest) { $cliArgs += $Rest }

& $py @cliArgs
exit $LASTEXITCODE
