# Creates a Desktop shortcut named "VoiceScribe" pointing to VoiceScribe.bat
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$TargetBat = Join-Path $ProjectRoot "VoiceScribe.bat"
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "VoiceScribe.lnk"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $TargetBat
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.Description = "Launch VoiceScribe Studio (100% Offline EN/FR ASR & Subtitles)"
$Shortcut.IconLocation = "$env:SystemRoot\System32\imageres.dll,162"
$Shortcut.WindowStyle = 7  # Minimized launcher window
$Shortcut.Save()

Write-Host "Created Desktop shortcut: $ShortcutPath" -ForegroundColor Green
