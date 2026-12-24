<#
.SYNOPSIS
  Starts the ATTS-RAG API and console without a window when you log on to Windows, or removes that.

.DESCRIPTION
  Registers two scheduled tasks, "ATTS-RAG API" and "ATTS-RAG Console". Both listen on 127.0.0.1 only. The API's
  default port here is 8100, not 8000, because 8000 is the usual port of other development servers.
  The tasks store the paths of this folder and of Python: register them again after moving either.
  Logs: logs\backend.log. Use -Stop to stop the app: Stop-ScheduledTask ends only the launcher, not the program.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\app_tasks.ps1 -Register -Start
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\app_tasks.ps1 -Stop -Start
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\windows\app_tasks.ps1 -Unregister
#>
param(
    # The ATTS-RAG folder: the code, data\, chroma_db\, logs\ and .env
    [string]$Root = (Resolve-Path "$PSScriptRoot\..\..").Path,
    # Python with the project's packages (default: .venv in Root)
    [string]$Python = "",
    [int]$ApiPort = 8100,
    [int]$ConsolePort = 8501,
    [switch]$Register,
    [switch]$Stop,
    [switch]$Start,
    [switch]$Unregister
)
$ErrorActionPreference = "Stop"
$names = "ATTS-RAG API", "ATTS-RAG Console"

if ($Stop -or $Unregister) {
    # Only this app's own programs: another project may be using the port
    $own = @{ $ApiPort = "app.main:app"; $ConsolePort = "frontend/streamlit_app.py" }
    foreach ($port in $own.Keys) {
        foreach ($id in @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue).OwningProcess | Sort-Object -Unique) {
            $process = Get-CimInstance Win32_Process -Filter "ProcessId=$id"
            if ($process.CommandLine -like "*$($own[$port])*") {
                Stop-Process -Id $id -Force
                Wait-Process -Id $id -Timeout 15 -ErrorAction SilentlyContinue
                Write-Output "Stopped $($own[$port]) on port $port."
            } else {
                Write-Output "Port $port is used by another program ($($process.Name)); left alone."
            }
        }
    }
}

if ($Unregister) {
    foreach ($name in $names) {
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Output "Removed the scheduled task '$name'."
        }
    }
    return
}

if ($Register) {
    if (-not $Python) { $Python = Join-Path $Root ".venv\Scripts\python.exe" }
    $hidden = Join-Path $Root "scripts\windows\run_hidden.vbs"
    foreach ($p in @($Python, $hidden, (Join-Path $Root "app\main.py"), (Join-Path $Root "frontend\streamlit_app.py"))) {
        if (-not (Test-Path $p)) { throw "Not found: $p" }
    }
    $commands = @{
        "ATTS-RAG API"     = "-m uvicorn app.main:app --host 127.0.0.1 --port $ApiPort"
        "ATTS-RAG Console" = "-m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 " +
                             "--server.port $ConsolePort --server.headless true --browser.gatherUsageStats false"
    }
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
    foreach ($name in $names) {
        # ATTS_BEHIND_PROXY: only a tunnel or proxy on this computer can reach the console (frontend\visitor.py)
        $action = New-ScheduledTaskAction -Execute "wscript.exe" -WorkingDirectory $Root `
            -Argument "//B //Nologo `"$hidden`" ATTS_API_URL=http://127.0.0.1:$ApiPort ATTS_BEHIND_PROXY=1 `"$Python`" $($commands[$name])"
        Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
            -Description "Starts at log-on, without a window (scripts\windows\app_tasks.ps1)." -Force | Out-Null
        Write-Output "Registered '$name': starts at log-on."
    }
}

if ($Start) {
    foreach ($port in $ApiPort, $ConsolePort) {
        if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { throw "Port $port is already in use." }
    }
    foreach ($name in $names) { Start-ScheduledTask -TaskName $name }
    Write-Output "Starting. Console: http://127.0.0.1:$ConsolePort (the API needs about a minute to load its models)."
}
