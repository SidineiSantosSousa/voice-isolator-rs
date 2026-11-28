# Removes the installed Voice Isolator and checks that nothing of the package
# is left (files, Start menu shortcut, PATH entry, registry value, product
# registration) and that nothing else was touched (the rest of the user's
# PATH, the settings and cache folder). Then installs the package again, so
# the machine ends as it began.
#
# The removal is made with the program open in the tray and with the value
# it writes for "start with Windows" in the registry: the program must leave
# by itself, and its value must go with it.
#
# The value is written and read, and the program started, by batch files
# opened through the Windows shell (explorer). A shell that runs inside a
# packaged application (an MSIX package, as some terminals and assistants
# are) has a private copy of HKCU and of AppData: a value it writes itself is
# not the one the installer sees, and the test would report a failure that
# is not one. What the shell starts runs as the person's own programs do.
#
#   powershell -ExecutionPolicy Bypass -File test-uninstall.ps1 -Msi <file.msi>
param([string]$Msi)
$ErrorActionPreference = "Stop"
$work = Join-Path $env:USERPROFILE ".cache\vi-msi"
$dir = Join-Path $env:LOCALAPPDATA "Programs\Voice Isolator"
$shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) "Voice Isolator.lnk"
$data = Join-Path $env:LOCALAPPDATA "voice-isolator-rs"
$flags = [Reflection.BindingFlags]

function Products {
    $i = New-Object -ComObject WindowsInstaller.Installer
    $found = @()
    foreach ($p in $i.GetType().InvokeMember('Products', $flags::GetProperty, $null, $i, $null)) {
        if ($i.GetType().InvokeMember('ProductInfo', $flags::GetProperty, $null, $i, @($p, 'ProductName')) -eq 'Voice Isolator') { $found += $p }
    }
    return $found
}
function User-Path { return @(([Environment]::GetEnvironmentVariable('PATH', 'User')) -split ';' | Where-Object { $_ -ne '' }) }
function State([string]$label) {
    $files = 0
    if (Test-Path $dir) { $files = (Get-ChildItem $dir -Recurse -File | Measure-Object).Count }
    "{0}: folder {1} ({2} files), shortcut {3}, registry value {4}, products {5}, PATH entries for it {6}, settings folder {7}" -f $label,
        (Test-Path $dir), $files, (Test-Path $shortcut), (Test-Path 'HKCU:\Software\VoiceIsolatorRs'), @(Products).Count,
        @(User-Path | Where-Object { $_ -like '*Voice Isolator*' }).Count, (Test-Path $data)
}

$installed = @(Products)
if ($installed.Count -ne 1) { throw "expected one installed Voice Isolator, found $($installed.Count)" }
# Runs the lines as a batch file opened by the Windows shell, and waits for it.
$pub = Join-Path $env:PUBLIC "vi-test-uninstall"
New-Item -ItemType Directory -Force $pub | Out-Null
function Outside([string]$name, [string[]]$lines) {
    $cmd = Join-Path $pub "$name.cmd"; $done = Join-Path $pub "$name.done"
    Remove-Item $done -ErrorAction SilentlyContinue
    Set-Content $cmd -Value (@("@echo off") + $lines + @("echo done> `"$done`"")) -Encoding ascii
    Start-Process explorer.exe $cmd
    for ($i = 0; $i -lt 80 -and -not (Test-Path $done); $i++) { Start-Sleep -Milliseconds 250 }
    if (-not (Test-Path $done)) { throw "the batch file $name did not run" }
}
# what the program itself writes: the value that starts it with Windows
$run = "HKCU\Software\Microsoft\Windows\CurrentVersion\Run"
$exe = Join-Path $dir "voice-isolate-gui.exe"
function Run-Value([string]$name) {
    $out = Join-Path $pub "$name.txt"
    Outside $name @("reg query `"$run`" /v VoiceIsolator > `"$out`" 2>&1")
    $text = (Get-Content $out) -join " "
    if ($text -match 'VoiceIsolator\s+REG_SZ\s+(.*)$') { $Matches[1].Trim() } else { $null }
}
$hadRun = Run-Value "had"
# a test that fails half-way must not leave the person starting the program with Windows
trap {
    if ($null -eq $hadRun) { try { Outside "undo" @("reg delete `"$run`" /v VoiceIsolator /f > nul 2>&1") } catch {} }
    break
}
Outside "add" @("reg add `"$run`" /v VoiceIsolator /t REG_SZ /d `"\`"$exe\`" --minimized`" /f > nul")
if ((Run-Value "added") -ne ('"' + $exe + '" --minimized')) { throw "the value could not be written to the registry" }
Outside "start" @("start `"`" `"$exe`" --minimized")
Start-Sleep -Seconds 5
if (@(Get-Process voice-isolate-gui -ErrorAction SilentlyContinue).Count -ne 1) { throw "the installed program did not stay running" }
$pathBefore = @(User-Path | Where-Object { $_ -notlike '*Voice Isolator*' })
$dataBefore = (Get-ChildItem $data -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count
State "before"

$p = Start-Process msiexec.exe -ArgumentList @('/x', $installed[0], '/qn', '/norestart', '/l*v', ('"' + (Join-Path $work 'uninstall.log') + '"')) -Wait -PassThru
"msiexec /x exit code: $($p.ExitCode)"
Start-Sleep -Seconds 1
$left = @(Get-Process voice-isolate-gui -ErrorAction SilentlyContinue)
"the program that was open in the tray left by itself: " + ($left.Count -eq 0)
$left | ForEach-Object { $_.Kill() }
"its value for starting with Windows is gone: " + ($null -eq (Run-Value "after"))
State "after removal"
$pathAfter = @(User-Path)
"the rest of the user's PATH unchanged: " + (($pathBefore -join ';') -eq ($pathAfter -join ';')) + " ($($pathAfter.Count) entries)"
"settings and cache kept: " + ((Get-ChildItem $data -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count -eq $dataBefore) + " ($dataBefore files)"

$p = Start-Process msiexec.exe -ArgumentList @('/i', ('"' + $Msi + '"'), '/qn', '/norestart', '/l*v', ('"' + (Join-Path $work 'reinstall.log') + '"')) -Wait -PassThru
"msiexec /i exit code: $($p.ExitCode)"
State "after installing again"
# as the machine began: with the value, if the person had it
if ($null -ne $hadRun) { Outside "restore" @("reg add `"$run`" /v VoiceIsolator /t REG_SZ /d `"$($hadRun -replace '"', '\"')`" /f > nul") }
Remove-Item -Recurse -Force $pub
