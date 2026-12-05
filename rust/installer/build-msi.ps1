# Builds a standalone installer (.msi) of the Rust Voice Isolator.
#
#   powershell -ExecutionPolicy Bypass -File build-msi.ps1 [-Version 1.4.0] [-Out <file.msi>]
#
# It needs nothing but Windows itself: the package is written through the
# Windows Installer automation interface and its cabinets by makecab.exe.
#
# What goes in (the "stage" folder, then the package):
#   voice-isolate.exe, voice-isolate-gui.exe   the release build (-Target)
#   models\                                    the Voice Isolator's two models (the repository's models\ folder)
#                                              and the light engines' files (from the download cache)
#   rocm\                                      the open-source ROCm libraries the GPU backend loads (-Rocm):
#                                              hiprtc, comgr, hipBLAS, rocBLAS and its kernels, hipBLASLt's entry library
#   licenses\, LEIA-ME.txt
#
# What stays out, on purpose: the AMD graphics driver (it brings the HIP
# runtime, amdhip64, and the Visual C++ runtime) and VB-CABLE, a third-party
# driver with its own installer and licence.
#
# The package installs for the current user, without elevation, into
# %LOCALAPPDATA%\Programs\Voice Isolator, adds a Start menu shortcut and puts
# the folder on the user's PATH; an older version is removed first.
#
# The program stays running in the tray. An update or a removal finds it
# there and asks it to leave first (the CloseApp action: the installed
# program run with --quit), which it does with the microphone restored. At
# a removal the program also takes out what it wrote in the registry itself
# (the Unregister action).

param(
    [string]$Version = "1.4.0",
    [string]$Target = (Join-Path $env:USERPROFILE ".cache\vi-rs-target\release"),
    [string]$Rocm = "C:\Program Files\AMD\ROCm\7.2",
    [string]$Work = (Join-Path $env:USERPROFILE ".cache\vi-msi"),
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = (Resolve-Path (Join-Path $here "..\..")).Path
$cache = Join-Path $env:LOCALAPPDATA "voice-isolator-rs"
if ($Out -eq "") { $Out = Join-Path $here ("VoiceIsolator-" + $Version + "-x64.msi") }
# the same for every version: it is how an installed copy is found and replaced
$upgradeCode = "{7E1B0C52-3A4D-4E8B-9C61-5D2A8F0B6E13}"

# ---------------------------------------------------------------- the stage
$stage = Join-Path $Work "stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
foreach ($d in "", "models", "rocm\rocblas", "licenses") { New-Item -ItemType Directory -Force (Join-Path $stage $d) | Out-Null }

function Copy-One([string]$from, [string]$to) {
    if (-not (Test-Path $from)) { throw "missing: $from" }
    Copy-Item -LiteralPath $from -Destination (Join-Path $stage $to)
}
function Find-Cached([string]$name) {
    $found = Get-ChildItem -Path $cache -Recurse -Filter $name -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $found) { throw "$name is not in ${cache}: run a session with that engine once, so it is downloaded and verified" }
    return $found.FullName
}

Copy-One (Join-Path $Target "voice-isolate.exe") "voice-isolate.exe"
Copy-One (Join-Path $Target "voice-isolate-gui.exe") "voice-isolate-gui.exe"
Copy-One (Join-Path $repo "models\denoiser.safetensors") "models\denoiser.safetensors"
Copy-One (Join-Path $repo "models\denoiser_realtime.safetensors") "models\denoiser_realtime.safetensors"
Copy-One (Find-Cached "model_1.onnx") "models\model_1.onnx"
Copy-One (Find-Cached "model_2.onnx") "models\model_2.onnx"
Copy-One (Find-Cached "DeepFilterNet3_onnx.tar.gz") "models\DeepFilterNet3_onnx.tar.gz"
foreach ($dll in "hiprtc0702.dll", "hiprtc-builtins0702.dll", "amd_comgr_3.dll", "hipblas.dll", "rocblas.dll", "hipblaslt.dll") {
    Copy-One (Join-Path $Rocm ("bin\" + $dll)) ("rocm\" + $dll)
}
Copy-Item -Recurse -LiteralPath (Join-Path $Rocm "bin\rocblas\library") -Destination (Join-Path $stage "rocm\rocblas")
Copy-One (Join-Path $repo "LICENSE") "licenses\voice-isolator-LICENSE.txt"
Copy-One (Join-Path $repo "NOTICE") "licenses\voice-isolator-NOTICE.txt"
Copy-One (Join-Path $repo "rust\THIRD_PARTY.md") "licenses\THIRD_PARTY.md"
foreach ($f in Get-ChildItem (Join-Path $here "licenses")) { Copy-One $f.FullName ("licenses\" + $f.Name) }
foreach ($p in "hipblas", "hipblaslt", "rocblas") {
    Copy-One (Join-Path $Rocm ("share\doc\" + $p + "\LICENSE.md")) ("licenses\" + $p + "-LICENSE.md")
}
Copy-One (Join-Path $here "LEIA-ME.txt") "LEIA-ME.txt"

# ------------------------------------------------- what the package contains
$script:serial = 0
function Short-Name([string]$name, [string]$prefix) {
    # the installer wants an 8.3 name beside every long one
    if ($name -match '^[A-Za-z0-9_\-]{1,8}(\.[A-Za-z0-9_\-]{1,3})?$') { return $name }
    $script:serial += 1
    $ext = [IO.Path]::GetExtension($name) -replace '[^A-Za-z0-9]', ''
    if ($ext.Length -gt 3) { $ext = $ext.Substring(0, 3) }
    $short = $prefix + $script:serial.ToString("0000000")
    if ($ext -ne "") { $short = $short + "." + $ext }
    return ($short.ToUpper() + "|" + $name)
}
function Stable-Guid([string]$text) {
    $md5 = [Security.Cryptography.MD5]::Create()
    $bytes = $md5.ComputeHash([Text.Encoding]::UTF8.GetBytes("voice-isolator-rs/" + $text))
    return (New-Object Guid (, $bytes)).ToString("B").ToUpper()
}

# The version of a file that carries one ("a.b.c.d"), else "". The installer
# compares it with a copy already on disk: without it, a versioned key file on
# disk beats the package's "unversioned" one and its whole component is left
# out of an upgrade, after which the old version's removal deletes the files.
function File-Version($file) {
    $v = $file.VersionInfo
    $parts = @($v.FileMajorPart, $v.FileMinorPart, $v.FileBuildPart, $v.FilePrivatePart)
    if ([string]::IsNullOrEmpty($v.FileVersion) -and (($parts | Measure-Object -Sum).Sum -eq 0)) { return "" }
    return ($parts -join ".")
}

$directories = New-Object System.Collections.ArrayList   # key, parent, name
$components = New-Object System.Collections.ArrayList    # key, guid, directory, keypath file
$files = New-Object System.Collections.ArrayList         # key, component, name, size, path, stored
$stored = @(".safetensors", ".gz")                       # already dense: put in the cabinet as they are

function Add-Directory([string]$path, [string]$key) {
    $entries = Get-ChildItem -LiteralPath $path -File | Sort-Object Name
    if ($entries) {
        $component = "C_" + $key
        $first = $null
        foreach ($f in $entries) {
            $fileKey = "f" + ($files.Count + 1)
            if (-not $first) { $first = $fileKey }
            [void]$files.Add(@{ Key = $fileKey; Component = $component; Name = (Short-Name $f.Name "F"); Size = $f.Length; Version = (File-Version $f);
                    Path = $f.FullName; Stored = ($stored -contains $f.Extension.ToLower()) })
        }
        [void]$components.Add(@{ Key = $component; Guid = (Stable-Guid $key); Directory = $key; KeyPath = $first })
    }
    foreach ($d in Get-ChildItem -LiteralPath $path -Directory | Sort-Object Name) {
        $childKey = "D" + ($directories.Count + 1)
        [void]$directories.Add(@{ Key = $childKey; Parent = $key; Name = (Short-Name $d.Name "D") })
        Add-Directory $d.FullName $childKey
    }
}
Add-Directory $stage "INSTALLDIR"

# cabinet order is installation order: the compressed files, then the stored ones
$ordered = @($files | Where-Object { -not $_.Stored }) + @($files | Where-Object { $_.Stored })
$compressedCount = @($files | Where-Object { -not $_.Stored }).Count
for ($i = 0; $i -lt $ordered.Count; $i++) { $ordered[$i].Sequence = $i + 1 }

function Make-Cabinet([string]$name, $entries, [bool]$compress) {
    $ddf = Join-Path $Work ($name + ".ddf")
    $lines = @(".OPTION EXPLICIT", ".Set CabinetNameTemplate=$name", ".Set DiskDirectoryTemplate=", ".Set DiskDirectory1=$Work",
        ".Set Cabinet=on", ".Set MaxDiskSize=0", ".Set MaxCabinetSize=0", ".Set CabinetFileCountThreshold=0",
        ".Set FolderFileCountThreshold=0", ".Set FolderSizeThreshold=0", ".Set RptFileName=nul", ".Set InfFileName=nul")
    if ($compress) { $lines += @(".Set Compress=on", ".Set CompressionType=LZX", ".Set CompressionMemory=21") }
    else { $lines += ".Set Compress=off" }
    foreach ($e in $entries) { $lines += ('"' + $e.Path + '" ' + $e.Key) }
    Set-Content -LiteralPath $ddf -Value $lines -Encoding ASCII
    $cab = Join-Path $Work $name
    if (Test-Path $cab) { Remove-Item -Force $cab }
    & makecab.exe /F $ddf | Out-Null
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $cab)) { throw "makecab failed for $name" }
    return $cab
}
Write-Host ("packing {0} files ({1:N0} MB)..." -f $files.Count, (($files | ForEach-Object { $_.Size } | Measure-Object -Sum).Sum / 1MB))
$appCab = Make-Cabinet "app.cab" ($ordered | Select-Object -First $compressedCount) $true
$modelCab = Make-Cabinet "models.cab" ($ordered | Select-Object -Skip $compressedCount) $false

# ------------------------------------------------------------- the database
if (Test-Path $Out) { Remove-Item -Force $Out }
$installer = New-Object -ComObject WindowsInstaller.Installer
$flags = [Reflection.BindingFlags]
function Call($object, [string]$method, $arguments) {
    return $object.GetType().InvokeMember($method, $flags::InvokeMethod, $null, $object, $arguments)
}
function Put($object, [string]$property, $arguments) {
    [void]$object.GetType().InvokeMember($property, $flags::SetProperty, $null, $object, $arguments)
}
$db = Call $installer "OpenDatabase" @($Out, 3)

# Runs one statement; `?` take the values in order: an integer, a text, or a
# file (as a binary stream).
function Sql([string]$query, [object[]]$values) {
    $view = Call $db "OpenView" @($query)
    if ($values -and $values.Count -gt 0) {
        $record = Call $installer "CreateRecord" @($values.Count)
        for ($i = 0; $i -lt $values.Count; $i++) {
            $v = $values[$i]
            if ($v -is [int] -or $v -is [long]) { Put $record "IntegerData" @(($i + 1), [int]$v) }
            elseif ($v -is [IO.FileInfo]) { [void](Call $record "SetStream" @(($i + 1), $v.FullName)) }
            else { Put $record "StringData" @(($i + 1), [string]$v) }
        }
        [void](Call $view "Execute" @($record))
    }
    else { [void](Call $view "Execute" $null) }
    [void](Call $view "Close" $null)
}

$tables = @(
    'CREATE TABLE `Property` (`Property` CHAR(72) NOT NULL, `Value` LONGCHAR NOT NULL LOCALIZABLE PRIMARY KEY `Property`)',
    'CREATE TABLE `Directory` (`Directory` CHAR(72) NOT NULL, `Directory_Parent` CHAR(72), `DefaultDir` CHAR(255) NOT NULL LOCALIZABLE PRIMARY KEY `Directory`)',
    'CREATE TABLE `Component` (`Component` CHAR(72) NOT NULL, `ComponentId` CHAR(38), `Directory_` CHAR(72) NOT NULL, `Attributes` SHORT NOT NULL, `Condition` CHAR(255), `KeyPath` CHAR(72) PRIMARY KEY `Component`)',
    'CREATE TABLE `Feature` (`Feature` CHAR(38) NOT NULL, `Feature_Parent` CHAR(38), `Title` CHAR(64) LOCALIZABLE, `Description` CHAR(255) LOCALIZABLE, `Display` SHORT, `Level` SHORT NOT NULL, `Directory_` CHAR(72), `Attributes` SHORT NOT NULL PRIMARY KEY `Feature`)',
    'CREATE TABLE `FeatureComponents` (`Feature_` CHAR(38) NOT NULL, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Feature_`, `Component_`)',
    'CREATE TABLE `File` (`File` CHAR(72) NOT NULL, `Component_` CHAR(72) NOT NULL, `FileName` CHAR(255) NOT NULL LOCALIZABLE, `FileSize` LONG NOT NULL, `Version` CHAR(72), `Language` CHAR(20), `Attributes` SHORT, `Sequence` SHORT NOT NULL PRIMARY KEY `File`)',
    'CREATE TABLE `Media` (`DiskId` SHORT NOT NULL, `LastSequence` SHORT NOT NULL, `DiskPrompt` CHAR(64) LOCALIZABLE, `Cabinet` CHAR(255), `VolumeLabel` CHAR(32), `Source` CHAR(72) PRIMARY KEY `DiskId`)',
    'CREATE TABLE `Registry` (`Registry` CHAR(72) NOT NULL, `Root` SHORT NOT NULL, `Key` CHAR(255) NOT NULL LOCALIZABLE, `Name` CHAR(255) LOCALIZABLE, `Value` LONGCHAR LOCALIZABLE, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Registry`)',
    'CREATE TABLE `Shortcut` (`Shortcut` CHAR(72) NOT NULL, `Directory_` CHAR(72) NOT NULL, `Name` CHAR(128) NOT NULL LOCALIZABLE, `Component_` CHAR(72) NOT NULL, `Target` CHAR(72) NOT NULL, `Arguments` CHAR(255), `Description` CHAR(255) LOCALIZABLE, `Hotkey` SHORT, `Icon_` CHAR(72), `IconIndex` SHORT, `ShowCmd` SHORT, `WkDir` CHAR(72) PRIMARY KEY `Shortcut`)',
    'CREATE TABLE `Environment` (`Environment` CHAR(72) NOT NULL, `Name` CHAR(255) NOT NULL LOCALIZABLE, `Value` LONGCHAR LOCALIZABLE, `Component_` CHAR(72) NOT NULL PRIMARY KEY `Environment`)',
    'CREATE TABLE `Upgrade` (`UpgradeCode` CHAR(38) NOT NULL, `VersionMin` CHAR(20), `VersionMax` CHAR(20), `Language` CHAR(255), `Attributes` LONG NOT NULL, `Remove` CHAR(255), `ActionProperty` CHAR(72) NOT NULL PRIMARY KEY `UpgradeCode`, `VersionMin`, `VersionMax`, `Language`, `Attributes`)',
    'CREATE TABLE `LaunchCondition` (`Condition` CHAR(255) NOT NULL, `Description` CHAR(255) NOT NULL LOCALIZABLE PRIMARY KEY `Condition`)',
    'CREATE TABLE `CustomAction` (`Action` CHAR(72) NOT NULL, `Type` SHORT NOT NULL, `Source` CHAR(72), `Target` CHAR(255), `ExtendedType` LONG PRIMARY KEY `Action`)',
    'CREATE TABLE `InstallExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)',
    'CREATE TABLE `InstallUISequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)',
    'CREATE TABLE `AdminExecuteSequence` (`Action` CHAR(72) NOT NULL, `Condition` CHAR(255), `Sequence` SHORT PRIMARY KEY `Action`)'
)
foreach ($t in $tables) { Sql $t $null }

$productCode = [guid]::NewGuid().ToString("B").ToUpper()
$properties = [ordered]@{
    ProductCode            = $productCode
    ProductName            = "Voice Isolator"
    ProductVersion         = $Version
    Manufacturer           = "Voice Isolator (Rust port)"
    ProductLanguage        = "1033"
    UpgradeCode            = $upgradeCode
    ARPNOMODIFY            = "1"
    # every file is written again at an installation or a repair, whatever is on disk (a: all)
    REINSTALLMODE          = "amus"
    ARPCOMMENTS            = "Real-time voice isolation and noise suppression"
    SecureCustomProperties = "OLDPRODUCTS"
}
foreach ($p in $properties.Keys) { Sql 'INSERT INTO `Property` (`Property`, `Value`) VALUES (?, ?)' @($p, $properties[$p]) }

Sql 'INSERT INTO `Directory` (`Directory`, `DefaultDir`) VALUES (?, ?)' @("TARGETDIR", "SourceDir")
$fixed = @(
    @("LocalAppDataFolder", "TARGETDIR", "."),
    @("ProgramsDir", "LocalAppDataFolder", "Programs"),
    @("INSTALLDIR", "ProgramsDir", "VOICEI~1|Voice Isolator"),
    @("ProgramMenuFolder", "TARGETDIR", ".")
)
foreach ($d in $fixed) { Sql 'INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES (?, ?, ?)' $d }
foreach ($d in $directories) {
    Sql 'INSERT INTO `Directory` (`Directory`, `Directory_Parent`, `DefaultDir`) VALUES (?, ?, ?)' @($d.Key, $d.Parent, $d.Name)
}

Sql 'INSERT INTO `Feature` (`Feature`, `Title`, `Display`, `Level`, `Directory_`, `Attributes`) VALUES (?, ?, ?, ?, ?, ?)' @("Main", "Voice Isolator", 1, 1, "INSTALLDIR", 0)
# 256: a 64-bit component
foreach ($c in $components) {
    Sql 'INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `KeyPath`) VALUES (?, ?, ?, ?, ?)' @($c.Key, $c.Guid, $c.Directory, 256, $c.KeyPath)
    Sql 'INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (?, ?)' @("Main", $c.Key)
}
# the shortcut, the PATH entry and a registry value that is their key path (4: the key path is in the registry)
Sql 'INSERT INTO `Component` (`Component`, `ComponentId`, `Directory_`, `Attributes`, `KeyPath`) VALUES (?, ?, ?, ?, ?)' @("C_Shell", (Stable-Guid "shell"), "INSTALLDIR", 260, "R_InstallDir")
Sql 'INSERT INTO `FeatureComponents` (`Feature_`, `Component_`) VALUES (?, ?)' @("Main", "C_Shell")
Sql 'INSERT INTO `Registry` (`Registry`, `Root`, `Key`, `Name`, `Value`, `Component_`) VALUES (?, ?, ?, ?, ?, ?)' @("R_InstallDir", 1, "Software\VoiceIsolatorRs", "InstallDir", "[INSTALLDIR]", "C_Shell")
Sql 'INSERT INTO `Shortcut` (`Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `Description`, `WkDir`) VALUES (?, ?, ?, ?, ?, ?, ?)' @("S_Gui", "ProgramMenuFolder", "VOICEI~1|Voice Isolator", "C_Shell", "[INSTALLDIR]voice-isolate-gui.exe", "Voice Isolator", "INSTALLDIR")
# "=-": set at installation, removed at removal; "[~];" keeps what the variable held and adds to its end
Sql 'INSERT INTO `Environment` (`Environment`, `Name`, `Value`, `Component_`) VALUES (?, ?, ?, ?)' @("E_Path", "=-PATH", "[~];[INSTALLDIR]", "C_Shell")

foreach ($f in $ordered) {
    if ($f.Version -ne "") {
        Sql 'INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Version`, `Language`, `Sequence`) VALUES (?, ?, ?, ?, ?, ?, ?)' @($f.Key, $f.Component, $f.Name, [int]$f.Size, $f.Version, "0", [int]$f.Sequence)
    }
    else {
        Sql 'INSERT INTO `File` (`File`, `Component_`, `FileName`, `FileSize`, `Sequence`) VALUES (?, ?, ?, ?, ?)' @($f.Key, $f.Component, $f.Name, [int]$f.Size, [int]$f.Sequence)
    }
}
Sql 'INSERT INTO `Media` (`DiskId`, `LastSequence`, `Cabinet`) VALUES (?, ?, ?)' @(1, $compressedCount, "#app.cab")
Sql 'INSERT INTO `Media` (`DiskId`, `LastSequence`, `Cabinet`) VALUES (?, ?, ?)' @(2, $ordered.Count, "#models.cab")
Sql 'INSERT INTO `_Streams` (`Name`, `Data`) VALUES (?, ?)' @("app.cab", (Get-Item $appCab))
Sql 'INSERT INTO `_Streams` (`Name`, `Data`) VALUES (?, ?)' @("models.cab", (Get-Item $modelCab))

# any installed version, this one included, is removed before the new files go in (768: both ends inclusive)
Sql 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `VersionMax`, `Attributes`, `ActionProperty`) VALUES (?, ?, ?, ?, ?)' @($upgradeCode, "0.0.0", $Version, 768, "OLDPRODUCTS")
Sql 'INSERT INTO `LaunchCondition` (`Condition`, `Description`) VALUES (?, ?)' @("VersionNT64", "Voice Isolator needs a 64-bit Windows.")

$execute = [ordered]@{
    FindRelatedProducts = 25; LaunchConditions = 100; ValidateProductID = 700; CostInitialize = 800; FileCost = 900
    CostFinalize = 1000; MigrateFeatureStates = 1200; InstallValidate = 1400; RemoveExistingProducts = 1401
    InstallInitialize = 1500; ProcessComponents = 1600; UnpublishFeatures = 1800; RemoveRegistryValues = 2600
    RemoveShortcuts = 3200; RemoveEnvironmentStrings = 3300; RemoveFiles = 3500; RemoveFolders = 3600
    CreateFolders = 3700; InstallFiles = 4000; CreateShortcuts = 4500; WriteRegistryValues = 5000
    WriteEnvironmentStrings = 5200; RegisterUser = 6000; RegisterProduct = 6100; PublishFeatures = 6300
    PublishProduct = 6400; InstallFinalize = 6600
}
foreach ($a in $execute.Keys) { Sql 'INSERT INTO `InstallExecuteSequence` (`Action`, `Sequence`) VALUES (?, ?)' @($a, $execute[$a]) }
# What the program itself put in the registry goes with it: the value that starts it with Windows and the
# name of its notifications. The program takes them out (--unregister) before its files are removed, at a
# removal that is not an upgrade's. Type 98: a program run from a folder (34), whose result is not waited
# on to decide anything (64).
Sql 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (?, ?, ?, ?)' @("Unregister", 98, "INSTALLDIR", '"[INSTALLDIR]voice-isolate-gui.exe" --unregister')
Sql 'INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES (?, ?, ?)' @("Unregister", 'REMOVE="ALL" AND NOT UPGRADINGPRODUCTCODE', 3400)
# A copy of the program that is running, in the tray or not, is asked to leave before its files are looked
# at: the installed program is run with --quit, which tells that copy to end as by "Sair" (the session
# ended, the microphone restored) and waits until it is gone. There is a program to run when this product
# is installed (a removal, a repair) and when the version being replaced is one that stays in the tray
# and knows --quit: 1.2.0 on, which the second row of Upgrade finds without removing anything (258:
# detect only, the lower end inclusive). An older version is not run: it would open its window.
Sql 'INSERT INTO `Upgrade` (`UpgradeCode`, `VersionMin`, `Attributes`, `ActionProperty`) VALUES (?, ?, ?, ?)' @($upgradeCode, "1.2.0", 258, "OLDTRAY")
Sql 'INSERT INTO `CustomAction` (`Action`, `Type`, `Source`, `Target`) VALUES (?, ?, ?, ?)' @("CloseApp", 98, "INSTALLDIR", '"[INSTALLDIR]voice-isolate-gui.exe" --quit')
Sql 'INSERT INTO `InstallExecuteSequence` (`Action`, `Condition`, `Sequence`) VALUES (?, ?, ?)' @("CloseApp", 'Installed OR OLDTRAY', 1390)
$ui = [ordered]@{ FindRelatedProducts = 25; LaunchConditions = 100; ValidateProductID = 700; CostInitialize = 800; FileCost = 900
    CostFinalize = 1000; MigrateFeatureStates = 1200; ExecuteAction = 1300 }
foreach ($a in $ui.Keys) { Sql 'INSERT INTO `InstallUISequence` (`Action`, `Sequence`) VALUES (?, ?)' @($a, $ui[$a]) }
$admin = [ordered]@{ CostInitialize = 800; FileCost = 900; CostFinalize = 1000; InstallValidate = 1400; InstallInitialize = 1500
    InstallAdminPackage = 3900; InstallFiles = 4000; InstallFinalize = 6600 }
foreach ($a in $admin.Keys) { Sql 'INSERT INTO `AdminExecuteSequence` (`Action`, `Sequence`) VALUES (?, ?)' @($a, $admin[$a]) }

# the summary: 64-bit, schema 200, files compressed with long names, no elevation (2 + 8)
$summary = $db.GetType().InvokeMember("SummaryInformation", $flags::GetProperty, $null, $db, @(20))
$info = @{ 1 = 1252; 2 = "Installation Database"; 3 = "Voice Isolator"; 4 = "Voice Isolator (Rust port)"; 5 = "Installer"
    6 = "Voice Isolator $Version"; 7 = "x64;1033"; 9 = [guid]::NewGuid().ToString("B").ToUpper(); 14 = 200; 15 = 10
    18 = "build-msi.ps1"; 19 = 2 }
foreach ($k in $info.Keys) { Put $summary "Property" @([int]$k, $info[$k]) }
[void](Call $summary "Persist" $null)
[void](Call $db "Commit" $null)
[void][Runtime.InteropServices.Marshal]::ReleaseComObject($summary)
[void][Runtime.InteropServices.Marshal]::ReleaseComObject($db)
[void][Runtime.InteropServices.Marshal]::ReleaseComObject($installer)
[GC]::Collect()

$size = (Get-Item $Out).Length
Write-Host ("{0}: {1:N0} MB, {2} files, product {3}" -f $Out, ($size / 1MB), $files.Count, $productCode)
Set-Content -LiteralPath (Join-Path $Work "product-code.txt") -Value $productCode -Encoding ASCII
