# Items 6 and 7 on a real Windows, with a settings folder of its own and no
# session: the log is written, the window's place and size are remembered,
# and a request to close (as an installer or `taskkill` makes) ends the
# program cleanly, hidden in the tray or not.
param([string]$Exe, [string]$Cache)

$ErrorActionPreference = "Stop"
Add-Type @"
using System;
using System.Text;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class V {
    public delegate bool EnumProc(IntPtr hwnd, IntPtr lparam);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr lparam);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassName(IntPtr hwnd, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hwnd, StringBuilder s, int n);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hwnd, uint msg, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr hwnd, int x, int y, int w, int h, bool repaint);
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hwnd, out RECT r);
    public static IntPtr Find(uint pid, string cls, bool isClass) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((h, l) => {
            uint p; GetWindowThreadProcessId(h, out p);
            if (p == pid) {
                var c = new StringBuilder(256); GetClassName(h, c, 256);
                var t = new StringBuilder(256); GetWindowText(h, t, 256);
                bool special = c.ToString() == "VoiceIsolatorSessionEnd" || c.ToString() == "tray_icon_app";
                if (isClass ? c.ToString() == cls : (t.ToString() == cls && !special)) found = h;
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@
function Start-App([string]$arguments) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Exe; $info.Arguments = $arguments; $info.UseShellExecute = $false
    $info.EnvironmentVariables["VOICE_ISOLATOR_CACHE"] = $Cache
    $info.EnvironmentVariables["VOICE_ISOLATOR_INSTANCE"] = ".test"
    $info.EnvironmentVariables["VOICE_ISOLATOR_RUN_VALUE"] = "VoiceIsolatorTest"
    [System.Diagnostics.Process]::Start($info)
}
function Report([string]$what, [bool]$ok) { "{0}: {1}" -f $(if ($ok) { "ok  " } else { "FAIL" }), $what }
function Log-Lines { @(Get-Content (Join-Path $Cache "voice-isolate-gui.log") -ErrorAction SilentlyContinue) }

if (Test-Path $Cache) { Remove-Item -Recurse -Force $Cache }
New-Item -ItemType Directory -Force $Cache | Out-Null
$settings = Join-Path $Cache "gui-settings.txt"
@("processor=cpu", "engine=dtln", "language=pt") | Set-Content $settings -Encoding ascii

# ---- shown: moved and resized, closed to the tray, then asked to close
$p = Start-App ""
Start-Sleep -Seconds 4
$main = [V]::Find([uint32]$p.Id, "Voice Isolator", $false)
[void][V]::MoveWindow($main, 180, 140, 760, 640, $true)
Start-Sleep -Seconds 3
[void][V]::PostMessage($main, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)      # the close button
Start-Sleep -Seconds 3
Report "closed to the tray, the program goes on" ((-not $p.HasExited) -and -not [V]::IsWindowVisible($main))
$saved = @(Get-Content $settings) | Where-Object { $_ -like "window=*" }
Report "the window's place and size were saved ($saved)" ($saved -like "window=*")
$hidden = [V]::Find([uint32]$p.Id, "VoiceIsolatorSessionEnd", $true)
Report "the window that hears requests to close is there" ($hidden -ne [IntPtr]::Zero)
[void][V]::PostMessage($hidden, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero)     # what taskkill sends
$gone = $p.WaitForExit(6000)
Report "asked to close while in the tray, it ends by itself" $gone
if (-not $gone) { $p.Kill() }
$log = Log-Lines
Report "the log has the start, the notice of the tray and the request to close" (
    (@($log | Where-Object { $_ -like "*voice-isolate-gui * started*" }).Count -ge 1) -and
    (@($log | Where-Object { $_ -like "*notification*continua rodando na bandeja*" }).Count -eq 1) -and
    (@($log | Where-Object { $_ -like "*asked to close*" }).Count -eq 1))
$shown = @($log | Where-Object { $_ -like "*notification: *" }).Count
$failed = @($log | Where-Object { $_ -like "*notification not shown*" })
Report ("Windows took the notification ({0} shown; {1})" -f $shown, ($failed -join " | ")) ($shown -ge 1 -and $failed.Count -eq 0)

# ---- opened again: where it was, as large as it was
$p = Start-App ""
Start-Sleep -Seconds 4
$main = [V]::Find([uint32]$p.Id, "Voice Isolator", $false)
$r = New-Object V+RECT
[void][V]::GetWindowRect($main, [ref]$r)
Report ("opened again the window is where it was ({0},{1}, {2}x{3})" -f $r.L, $r.T, ($r.R - $r.L), ($r.B - $r.T)) (
    [math]::Abs($r.L - 180) -le 12 -and [math]::Abs($r.T - 140) -le 12 -and [math]::Abs(($r.R - $r.L) - 760) -le 24 -and [math]::Abs(($r.B - $r.T) - 640) -le 24)
# ---- the Restart Manager's way: the end of the session with "close the application"
$hidden = [V]::Find([uint32]$p.Id, "VoiceIsolatorSessionEnd", $true)
[void][V]::PostMessage($hidden, 0x0011, [IntPtr]::Zero, [IntPtr]1)   # WM_QUERYENDSESSION, ENDSESSION_CLOSEAPP
[void][V]::PostMessage($hidden, 0x0016, [IntPtr]1, [IntPtr]1)       # WM_ENDSESSION, ending, ENDSESSION_CLOSEAPP
$gone = $p.WaitForExit(6000)
Report "told by an installer that it must close, with its window shown, it ends by itself" $gone
if (-not $gone) { $p.Kill() }
"--- the log:"
Log-Lines | ForEach-Object { "    " + $_ }
