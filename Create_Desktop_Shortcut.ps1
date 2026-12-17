# Installs VoiceScribe as a local Windows application shortcut on Desktop & Start Menu
$ProjectRoot = Split-Path -Parent $MyCommand.Path
$TargetBat = Join-Path $ProjectRoot "VoiceScribe.bat"

$DesktopDir = [Environment]::GetFolderPath("Desktop")
$StartMenuDir = Join-Path ([Environment]::GetFolderPath("Programs")) ""

$ShortcutLocations = @(
    (Join-Path $DesktopDir "VoiceScribe.lnk"),
    (Join-Path $StartMenuDir "VoiceScribe.lnk")
)

$WshShell = New-Object -ComObject WScript.Shell
foreach ($ShortcutPath in $ShortcutLocations) {
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $TargetBat
    $Shortcut.WorkingDirectory = $ProjectRoot
    $Shortcut.Description = "VoiceScribe Studio — Offline Bilingual EN/FR Speech-to-Text & Subtitles"
    $Shortcut.IconLocation = "$env:SystemRoot\System32\imageres.dll,162"
    $Shortcut.WindowStyle = 7  # Minimized launcher window
    $Shortcut.Save()
    Write-Host "Installed shortcut: $ShortcutPath" -ForegroundColor Green
}
