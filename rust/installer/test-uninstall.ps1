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
# what the program itself writes: the value that starts it with Windows
$run = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$hadRun = $null -ne (Get-ItemProperty $run -Name "VoiceIsolator" -ErrorAction SilentlyContinue)
Set-ItemProperty $run -Name "VoiceIsolator" -Value ('"' + (Join-Path $dir "voice-isolate-gui.exe") + '" --minimized')
$open = Start-Process (Join-Path $dir "voice-isolate-gui.exe") -ArgumentList "--minimized" -PassThru
Start-Sleep -Seconds 4
if ($open.HasExited) { throw "the installed program did not stay running" }
$pathBefore = @(User-Path | Where-Object { $_ -notlike '*Voice Isolator*' })
$dataBefore = (Get-ChildItem $data -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count
State "before"

$p = Start-Process msiexec.exe -ArgumentList @('/x', $installed[0], '/qn', '/norestart', '/l*v', ('"' + (Join-Path $work 'uninstall.log') + '"')) -Wait -PassThru
"msiexec /x exit code: $($p.ExitCode)"
$gone = $open.WaitForExit(3000)
"the program that was open in the tray left by itself: $gone"
if (-not $gone) { $open.Kill() }
"its value for starting with Windows is gone: " + ($null -eq (Get-ItemProperty $run -Name "VoiceIsolator" -ErrorAction SilentlyContinue))
State "after removal"
$pathAfter = @(User-Path)
"the rest of the user's PATH unchanged: " + (($pathBefore -join ';') -eq ($pathAfter -join ';')) + " ($($pathAfter.Count) entries)"
"settings and cache kept: " + ((Get-ChildItem $data -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count -eq $dataBefore) + " ($dataBefore files)"

$p = Start-Process msiexec.exe -ArgumentList @('/i', ('"' + $Msi + '"'), '/qn', '/norestart', '/l*v', ('"' + (Join-Path $work 'reinstall.log') + '"')) -Wait -PassThru
"msiexec /i exit code: $($p.ExitCode)"
State "after installing again"
# as the machine began: with the value, if the person had it
if ($hadRun) { Set-ItemProperty $run -Name "VoiceIsolator" -Value ('"' + (Join-Path $dir "voice-isolate-gui.exe") + '" --minimized') }
