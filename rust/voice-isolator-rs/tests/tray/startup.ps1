# Item 3 on a real Windows, with its own settings folder, instance name and
# registry value name: a saved microphone that is away is waited for and
# kept; the Run value is corrected when it names another path, and removed
# by --unregister.
param([string]$Exe, [string]$Cache)

$ErrorActionPreference = "Stop"
$value = "VoiceIsolatorTest"
$run = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"

function Start-App([string]$arguments) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Exe
    $info.Arguments = $arguments
    $info.UseShellExecute = $false
    $info.EnvironmentVariables["VOICE_ISOLATOR_CACHE"] = $Cache
    $info.EnvironmentVariables["VOICE_ISOLATOR_INSTANCE"] = ".test"
    $info.EnvironmentVariables["VOICE_ISOLATOR_RUN_VALUE"] = $value
    [System.Diagnostics.Process]::Start($info)
}
function Report([string]$what, [bool]$ok) { "{0}: {1}" -f $(if ($ok) { "ok  " } else { "FAIL" }), $what }
function Run-Value { (Get-ItemProperty $run -Name $value -ErrorAction SilentlyContinue).$value }

if (Test-Path $Cache) { Remove-Item -Recurse -Force $Cache }
New-Item -ItemType Directory -Force $Cache | Out-Null
$settings = Join-Path $Cache "gui-settings.txt"

# ---- a saved microphone that is not there, and "turn on when opened"
$missing = "Microfone que nao existe (teste)"
@("input=$missing", "processor=cpu", "as_microphone=0", "engine=dtln", "language=pt", "auto_start=1", "tray_notice_shown=1") | Set-Content $settings -Encoding ascii
$p = Start-App "--minimized"
Start-Sleep -Seconds 8
Report "with the saved microphone away, the program is running and waiting" (-not $p.HasExited)
$after = Get-Content $settings -Encoding ascii
Report "the saved microphone is still the choice" ($after -contains "input=$missing")
$others = @(Get-ChildItem $Cache -Recurse -File | Where-Object { $_.Name -ne "gui-settings.txt" -and $_.Name -ne "voice-isolate-gui.log" })
Report ("no session was started (nothing but the settings in the folder: {0} other files)" -f $others.Count) ($others.Count -eq 0)
$p.Refresh(); $before = $p.TotalProcessorTime.TotalMilliseconds
Start-Sleep -Seconds 6
$p.Refresh(); $spent = $p.TotalProcessorTime.TotalMilliseconds - $before
Report ("waiting for 6 s, looking every 3 s, it used {0:N0} ms of processor" -f $spent) ($spent -lt 600)
$p.Kill(); $p.WaitForExit()

# ---- the Run value names another path: corrected as the program opens
@("processor=cpu", "engine=dtln", "start_with_windows=1", "start_minimized=1", "tray_notice_shown=1") | Set-Content $settings -Encoding ascii
Set-ItemProperty $run -Name $value -Value '"C:\old place\voice-isolate-gui.exe" --minimized'
$p = Start-App "--minimized"
Start-Sleep -Seconds 4
Report "the Run value now names this program, for the tray" ((Run-Value) -eq ('"' + $Exe + '" --minimized'))
$p.Kill(); $p.WaitForExit()

# ---- with the option off it is left as it is
@("processor=cpu", "engine=dtln", "start_with_windows=0", "tray_notice_shown=1") | Set-Content $settings -Encoding ascii
Set-ItemProperty $run -Name $value -Value '"C:\old place\voice-isolate-gui.exe"'
$p = Start-App "--minimized"
Start-Sleep -Seconds 4
Report "with the option off the value is not touched" ((Run-Value) -eq '"C:\old place\voice-isolate-gui.exe"')
$p.Kill(); $p.WaitForExit()

# ---- a value someone removed is not put back
@("processor=cpu", "engine=dtln", "start_with_windows=1", "tray_notice_shown=1") | Set-Content $settings -Encoding ascii
Remove-ItemProperty $run -Name $value
$p = Start-App "--minimized"
Start-Sleep -Seconds 4
Report "a value that was removed is not put back" ($null -eq (Run-Value))
$p.Kill(); $p.WaitForExit()

# ---- what the uninstaller runs
Set-ItemProperty $run -Name $value -Value ('"' + $Exe + '" --minimized')
$p = Start-App "--unregister"
$left = $p.WaitForExit(8000)
Report "--unregister leaves at once" $left
Report "and the Run value is gone" ($null -eq (Run-Value))
Remove-ItemProperty $run -Name $value -ErrorAction SilentlyContinue

