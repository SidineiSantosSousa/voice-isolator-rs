# Runs a command and stops it if its memory passes a limit, so a run that
# would exhaust the machine ends as a recorded failure instead.
#
#   powershell -File run_guarded.ps1 -LimitGB 22 -Exe <program> -Arguments "<arguments>" [-Log <file>]
#
# Prints the program's output, then one line: the exit code, the peak working
# set and whether the guard stopped it.
param([double]$LimitGB = 22, [string]$Exe, [string]$Arguments, [string]$Log = "")
$ErrorActionPreference = "Stop"
if ($Log -eq "") { $Log = [IO.Path]::GetTempFileName() }
$errLog = $Log + ".err"
$p = Start-Process -FilePath $Exe -ArgumentList $Arguments -NoNewWindow -PassThru -RedirectStandardOutput $Log -RedirectStandardError $errLog
$peak = 0
$killed = $false
while (-not $p.HasExited) {
    Start-Sleep -Milliseconds 200
    try {
        $p.Refresh()
        if ($p.WorkingSet64 -gt $peak) { $peak = $p.WorkingSet64 }
        if ($p.WorkingSet64 -gt $LimitGB * 1GB) {
            $killed = $true
            $p.Kill()
        }
    }
    catch {}
}
$p.WaitForExit()
Get-Content $Log
Get-Content $errLog | Select-Object -Last 6
"guard: exit code {0}, peak working set {1:N1} GB, stopped by the guard: {2}" -f $p.ExitCode, ($peak / 1GB), $killed
