# Create/update the SurgeMind launcher shortcut(s).
#   - DEFAULT: args include --humanlike --humanlike-realtime (realtime pure-string + self-talk)
#     Writes app\SurgeMind.lnk AND C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk
#     (ONLY SurgeMind shortcuts are touched; old SurgeChat shortcuts are removed; other apps' shortcuts untouched).
#   - -Hybrid  : args include --humanlike only (old hybrid: fast recall + recent raw turns; no realtime ticks).
#   - -Classic : args do NOT include --humanlike (old history+field mode).
#   - -AppOnly : only update app\SurgeMind.lnk (leave desktop untouched).
#   - -NoDesktop : alias for -AppOnly.
# The shortcut launches pythonw.exe with main.py, uses assets\icon_wave.ico and starts in the app dir.
#
# NOTE: ASCII-only on purpose: Windows PowerShell 5.1 reads BOM-less .ps1 using the
# ANSI code page, which would corrupt non-ASCII text. The displayed brand / shortcut /
# window title is SurgeMind; the Chinese name is kept in docs only.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\make_shortcut.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\make_shortcut.ps1 -Classic
param(
    [switch]$Classic,
    [switch]$Hybrid,
    [switch]$AppOnly,
    [switch]$NoDesktop
)
$ErrorActionPreference = 'Stop'
if ($Classic -and $Hybrid) { throw '-Classic and -Hybrid cannot be used together.' }
$AppDir = Split-Path -Parent $PSScriptRoot
$LnkName = 'SurgeMind.lnk'
$OldLnks = @('SurgeChat.lnk')
$LnkPath = Join-Path $AppDir $LnkName
$Target = 'D:\SurgeMind\.venv\Scripts\pythonw.exe'
$MainPy = Join-Path $AppDir 'main.py'
$ModeArgs = if ($Classic) { '' } elseif ($Hybrid) { ' --humanlike' } else { ' --humanlike --humanlike-realtime' }
$ShortcutArgs = '-X utf8 "' + $MainPy + '"' + $ModeArgs
$Icon = Join-Path $AppDir 'assets\icon_wave.ico'
$Desc = if ($Classic) {
    'SurgeMind desktop app - classic mode (history+field; local program, not a human)'
} elseif ($Hybrid) {
    'SurgeMind desktop app - humanlike v2 hybrid (fast recall + recent turns + slow+FiLM; no realtime ticks)'
} else {
    'SurgeMind desktop app - realtime pure-string + self-talk (coupled fast/slow strings tick; local program, not a human)'
}

if (-not (Test-Path $Target)) { throw "pythonw.exe not found: $Target (edit Target in tools\make_shortcut.ps1)" }
if (-not (Test-Path $MainPy)) { throw "main.py not found: $MainPy" }
if (-not (Test-Path $Icon)) { throw "icon_wave.ico not found: $Icon (run tools\make_icon.py first)" }

$shell = New-Object -ComObject WScript.Shell

function Write-SurgeShortcut([string]$Path) {
    $sc = $shell.CreateShortcut($Path)
    $sc.TargetPath = $Target
    $sc.Arguments = $ShortcutArgs
    $sc.WorkingDirectory = $AppDir
    $sc.IconLocation = "$Icon,0"
    $sc.Description = $Desc
    $sc.WindowStyle = 1
    $sc.Save()
    $check = $shell.CreateShortcut($Path)
    [pscustomobject]@{
        Shortcut = $Path
        Target = $check.TargetPath
        Arguments = $check.Arguments
        WorkingDirectory = $check.WorkingDirectory
        IconLocation = $check.IconLocation
        Description = $check.Description
        Bytes = (Get-Item -LiteralPath $Path).Length
    }
}

$results = @()
$results += Write-SurgeShortcut $LnkPath
foreach ($old in $OldLnks) {
    $op = Join-Path $AppDir $old
    if (Test-Path -LiteralPath $op) { Remove-Item -LiteralPath $op -Force; Write-Output "removed old shortcut: $op" }
}
if (-not ($AppOnly -or $NoDesktop)) {
    $OneDriveDesktop = 'C:\Users\Lenovo\OneDrive\Desktop'
    $DesktopDir = if (Test-Path -LiteralPath $OneDriveDesktop) { $OneDriveDesktop } else { [Environment]::GetFolderPath('Desktop') }
    $DesktopLnk = Join-Path $DesktopDir $LnkName
    $results += Write-SurgeShortcut $DesktopLnk
    foreach ($old in $OldLnks) {
        $op = Join-Path $DesktopDir $old
        if (Test-Path -LiteralPath $op) { Remove-Item -LiteralPath $op -Force; Write-Output "removed old shortcut: $op" }
    }
}
$results | Format-List
