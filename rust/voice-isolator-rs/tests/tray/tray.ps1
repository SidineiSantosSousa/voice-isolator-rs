# Drives the window program as the tray would, without a session and with
# its own settings folder: start hidden, show by a click on the icon, close
# to the tray, show again, then close for good with the other option.
param([string]$Exe, [string]$Cache)

$ErrorActionPreference = "Stop"
Add-Type @"
using System;
using System.Text;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class W {
    public delegate bool EnumProc(IntPtr hwnd, IntPtr lparam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr lparam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassName(IntPtr hwnd, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hwnd, StringBuilder s, int n);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hwnd, uint msg, IntPtr w, IntPtr l);
    public static List<string[]> Of(uint pid) {
        var found = new List<string[]>();
        EnumWindows((h, l) => {
            uint p; GetWindowThreadProcessId(h, out p);
            if (p == pid) {
                var c = new StringBuilder(256); GetClassName(h, c, 256);
                var t = new StringBuilder(256); GetWindowText(h, t, 256);
                found.Add(new string[] { h.ToInt64().ToString(), c.ToString(), t.ToString() });
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@

function Start-App([string]$arguments) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Exe
    $info.Arguments = $arguments
    $info.UseShellExecute = $false
    $info.EnvironmentVariables["VOICE_ISOLATOR_CACHE"] = $Cache
    $info.EnvironmentVariables["VOICE_ISOLATOR_INSTANCE"] = ".test"
    [System.Diagnostics.Process]::Start($info)
}
function Windows-Of($p) { [W]::Of([uint32]$p.Id) }
function Main-Window($p) {
    $w = Windows-Of $p | Where-Object { $_[2] -eq "Voice Isolator" -and $_[1] -ne "VoiceIsolatorSessionEnd" -and $_[1] -ne "tray_icon_app" } | Select-Object -First 1
    if ($w) { [IntPtr][int64]$w[0] } else { [IntPtr]::Zero }
}
function Tray-Window($p) {
    $w = Windows-Of $p | Where-Object { $_[1] -eq "tray_icon_app" } | Select-Object -First 1
    if ($w) { [IntPtr][int64]$w[0] } else { [IntPtr]::Zero }
}
function Click-Tray($p) {
    # what the tray sends its icon's window for a left click released
    [void][W]::PostMessage((Tray-Window $p), 6002, [IntPtr]::Zero, [IntPtr]0x0202)
}
function Report([string]$what, [bool]$ok) { "{0}: {1}" -f $(if ($ok) { "ok  " } else { "FAIL" }), $what }

New-Item -ItemType Directory -Force $Cache | Out-Null
Remove-Item (Join-Path $Cache "gui-settings.txt") -ErrorAction SilentlyContinue

# ---- started for the tray
$p = Start-App "--minimized"
Start-Sleep -Seconds 4
$main = Main-Window $p
Report "the program is running after a start with --minimized" (-not $p.HasExited)
Report "its window exists and is hidden" ($main -ne [IntPtr]::Zero -and -not [W]::IsWindowVisible($main))
Report "the tray icon's window exists" ((Tray-Window $p) -ne [IntPtr]::Zero)
$p.Refresh(); $before = $p.TotalProcessorTime.TotalMilliseconds
Start-Sleep -Seconds 6
$p.Refresh(); $spent = $p.TotalProcessorTime.TotalMilliseconds - $before
Report ("hidden for 6 s it used {0:N0} ms of processor ({1:N2} % of one core)" -f $spent, ($spent / 60)) ($spent -lt 120)

# ---- a click on the icon shows it
Click-Tray $p
Start-Sleep -Milliseconds 1500
Report "a click on the icon shows the window" ([W]::IsWindowVisible($main))

# ---- the close button sends it to the tray, once with a notice
[void][W]::PostMessage($main, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)
Start-Sleep -Milliseconds 2000
Report "the close button hides the window and the program goes on" ((-not $p.HasExited) -and -not [W]::IsWindowVisible($main))
$settings = Get-Content (Join-Path $Cache "gui-settings.txt") -ErrorAction SilentlyContinue
Report "the notice of the tray was recorded as shown" ($settings -contains "tray_notice_shown=1")

# ---- hidden again: the icon still answers
Start-Sleep -Seconds 3
Click-Tray $p
Start-Sleep -Milliseconds 1500
Report "after being hidden again, a click shows the window" ([W]::IsWindowVisible($main))

# ---- a second copy asks the first for its window, and leaves
[void][W]::PostMessage($main, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)
Start-Sleep -Milliseconds 1500
$second = Start-App ""
$left = $second.WaitForExit(6000)
Start-Sleep -Milliseconds 1000
Report "a second copy of the program leaves by itself" $left
Report "and the first one, hidden until then, shows its window" ((-not $p.HasExited) -and [W]::IsWindowVisible($main))
if (-not $left) { $second.Kill() }

# ---- a second copy started for the tray leaves and changes nothing
[void][W]::PostMessage($main, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)
Start-Sleep -Milliseconds 1500
$second = Start-App "--minimized"
$left = $second.WaitForExit(6000)
Start-Sleep -Milliseconds 1000
Report "a second copy started with --minimized leaves, and the window stays hidden" ($left -and -not [W]::IsWindowVisible($main))
if (-not $left) { $second.Kill() }

# ---- with "quit" chosen for the close button, closing ends the program
$p.Kill(); $p.WaitForExit()
(Get-Content (Join-Path $Cache "gui-settings.txt")) -replace "^close_to_tray=1$", "close_to_tray=0" | Set-Content (Join-Path $Cache "gui-settings.txt")
$p = Start-App ""
Start-Sleep -Seconds 4
$main = Main-Window $p
Report "started without --minimized the window is shown" ([W]::IsWindowVisible($main))
[void][W]::PostMessage($main, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)
$gone = $p.WaitForExit(8000)
Report "with the close button set to quit, closing ends the program" $gone
if (-not $gone) { $p.Kill() }
