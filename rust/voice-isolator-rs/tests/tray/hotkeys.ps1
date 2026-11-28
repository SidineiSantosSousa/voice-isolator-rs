# Item 5 on a real Windows: a hotkey the program is given is taken by it,
# and one that another program already has does not stop it. No key is
# pressed: whether a combination is taken is asked of Windows.
param([string]$Exe, [string]$Cache)

$ErrorActionPreference = "Stop"
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class K {
    [DllImport("user32.dll", SetLastError = true)] public static extern bool RegisterHotKey(IntPtr hwnd, int id, uint mods, uint vk);
    [DllImport("user32.dll")] public static extern bool UnregisterHotKey(IntPtr hwnd, int id);
}
"@
$mods = 0x0001 -bor 0x0002 -bor 0x0004   # Alt, Ctrl, Shift
$F10 = 0x79; $F11 = 0x7A
function Report([string]$what, [bool]$ok) { "{0}: {1}" -f $(if ($ok) { "ok  " } else { "FAIL" }), $what }
function Free([uint32]$vk) {
    # true when nobody has the combination: it can be registered (and is given back)
    $got = [K]::RegisterHotKey([IntPtr]::Zero, 77, $mods, $vk)
    if ($got) { [void][K]::UnregisterHotKey([IntPtr]::Zero, 77) }
    $got
}

if (Test-Path $Cache) { Remove-Item -Recurse -Force $Cache }
New-Item -ItemType Directory -Force $Cache | Out-Null
Report "before the program starts, both combinations are free" ((Free $F10) -and (Free $F11))

# this script takes the first one, as another program would
[void][K]::RegisterHotKey([IntPtr]::Zero, 1, $mods, $F10)
@("processor=cpu", "engine=dtln", "tray_notice_shown=1", "hotkey_toggle=Ctrl+Alt+Shift+F10", "hotkey_mute=Ctrl+Alt+Shift+F11") | Set-Content (Join-Path $Cache "gui-settings.txt") -Encoding ascii
$info = New-Object System.Diagnostics.ProcessStartInfo
$info.FileName = $Exe; $info.Arguments = "--minimized"; $info.UseShellExecute = $false
$info.EnvironmentVariables["VOICE_ISOLATOR_CACHE"] = $Cache
$info.EnvironmentVariables["VOICE_ISOLATOR_INSTANCE"] = ".test"
$p = [System.Diagnostics.Process]::Start($info)
Start-Sleep -Seconds 4
Report "with a hotkey another program has, the program runs all the same" (-not $p.HasExited)
Report "the hotkey it could take is now its own" (-not (Free $F11))
$p.Kill(); $p.WaitForExit()
Start-Sleep -Milliseconds 500
Report "and is free again once the program is gone" (Free $F11)
[void][K]::UnregisterHotKey([IntPtr]::Zero, 1)
