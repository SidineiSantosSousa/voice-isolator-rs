# Installs the package, then a copy of it that differs only in its product and
# package codes (what a later build is to the installer), then the package
# again, and checks after each step that every file of the stage is there.
#
# The two upgrades are made with the program open in the tray, as it is on a
# machine where it stays running: the installer must find it, the program
# must leave by itself when asked (without a reboot being asked for), and
# every file must be the new one.
param([string]$Msi)
$ErrorActionPreference = "Stop"
$work = Join-Path $env:USERPROFILE ".cache\vi-msi"
$stage = Join-Path $work "stage"
$dir = Join-Path $env:LOCALAPPDATA "Programs\Voice Isolator"
$flags = [Reflection.BindingFlags]

function Check([string]$label) {
    $missing = 0; $wrong = 0; $n = 0
    Get-ChildItem $stage -Recurse -File | ForEach-Object {
        $n++
        $other = Join-Path $dir $_.FullName.Substring($stage.Length).TrimStart('\')
        if (-not (Test-Path -LiteralPath $other)) { $missing++ }
        elseif ((Get-Item -LiteralPath $other).Length -ne $_.Length) { $wrong++ }
    }
    $extra = (Get-ChildItem $dir -Recurse -File | Measure-Object).Count - ($n - $missing)
    $paths = @(([Environment]::GetEnvironmentVariable('PATH', 'User')) -split ';' | Where-Object { $_ -like '*Voice Isolator*' }).Count
    $i = New-Object -ComObject WindowsInstaller.Installer
    $registered = 0
    foreach ($p in $i.GetType().InvokeMember('Products', $flags::GetProperty, $null, $i, $null)) {
        if ($i.GetType().InvokeMember('ProductInfo', $flags::GetProperty, $null, $i, @($p, 'ProductName')) -eq 'Voice Isolator') { $registered++ }
    }
    "{0}: {1} files expected, {2} missing, {3} of another size, {4} extra; products registered {5}; PATH entries {6}" -f $label, $n, $missing, $wrong, $extra, $registered, $paths
}
function Install([string]$path, [string]$log) {
    $p = Start-Process msiexec.exe -ArgumentList @('/i', ('"' + $path + '"'), '/qn', '/norestart', '/l*v', ('"' + (Join-Path $work $log) + '"')) -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "msiexec exit code $($p.ExitCode) for $path" }
}
# The installed program, in the tray, with no session (it starts one only if
# the person's own settings say "turn on when opened").
function Open-InTray {
    $p = Start-Process (Join-Path $dir "voice-isolate-gui.exe") -ArgumentList "--minimized" -PassThru
    Start-Sleep -Seconds 4
    if ($p.HasExited) { throw "the installed program did not stay running" }
    return $p
}
function Closed([Diagnostics.Process]$p, [string]$label) {
    $gone = $p.WaitForExit(3000)
    "{0}: the program that was open left by itself: {1}" -f $label, $gone
    if (-not $gone) { $p.Kill() }
}

Install $Msi "a1.log"
Check "the package over what was installed"

# the copy: new product code and package code, everything else the same
$copy = Join-Path $work "copy-other-product.msi"
Copy-Item -LiteralPath $Msi -Destination $copy -Force
$installer = New-Object -ComObject WindowsInstaller.Installer
$db = $installer.GetType().InvokeMember('OpenDatabase', $flags::InvokeMethod, $null, $installer, @([string]$copy, [int]1))
$code = [guid]::NewGuid().ToString('B').ToUpper()
$view = $db.GetType().InvokeMember('OpenView', $flags::InvokeMethod, $null, $db, @("UPDATE ``Property`` SET ``Value`` = '$code' WHERE ``Property`` = 'ProductCode'"))
[void]$view.GetType().InvokeMember('Execute', $flags::InvokeMethod, $null, $view, $null)
[void]$view.GetType().InvokeMember('Close', $flags::InvokeMethod, $null, $view, $null)
$summary = $db.GetType().InvokeMember('SummaryInformation', $flags::GetProperty, $null, $db, @(1))
[void]$summary.GetType().InvokeMember('Property', $flags::SetProperty, $null, $summary, @(9, [guid]::NewGuid().ToString('B').ToUpper()))
[void]$summary.GetType().InvokeMember('Persist', $flags::InvokeMethod, $null, $summary, $null)
[void]$db.GetType().InvokeMember('Commit', $flags::InvokeMethod, $null, $db, $null)
foreach ($o in $view, $summary, $db, $installer) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($o) }
[GC]::Collect(); [GC]::WaitForPendingFinalizers()

$open = Open-InTray
Install $copy "b.log"
Closed $open "another build over the package"
Check "another build over the package (an upgrade, the program open in the tray)"
$open = Open-InTray
Install $Msi "a2.log"
Closed $open "the package over that build"
Check "the package over that build (an upgrade, the program open in the tray)"
Remove-Item -LiteralPath $copy -Force
