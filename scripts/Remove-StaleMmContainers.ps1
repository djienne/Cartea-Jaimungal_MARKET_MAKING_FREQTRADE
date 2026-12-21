# Removes finished one-off mm-live containers so they cannot pile up.
#
# WHY. On 2026-09-13 a research session ran 17 replays as plain
# `docker run --name cashcat-<x> mm-live:local ...` without `--rm`. The image
# carries the compose labels of whichever service last built it (project +
# `service=cashcat-live`), so every such container inherits them and Docker
# Desktop lists each one as a stopped "cashcat-live" under this project. Nothing
# was broken -- the reports live on bind mounts, not in the containers -- but
# the list is misleading, and each container keeps up to 30 MB of json-file
# logs. This task is the guarantee that holds regardless of how the next
# replay is launched; `--rm` is still the right way to launch one.
#
# WHAT IT REMOVES. Containers built from rust_live/Dockerfile (matched by the
# Dockerfile's own image title label, which is stable across tags, unlike an
# image id) that are exited/dead and have been so for at least $GraceMinutes,
# EXCEPT the two long-lived compose services, matched by container_name.
# A stopped `cashcat-live` or `mm-grid-dryrun` is a deliberate stop or a
# reboot in progress; compose owns those, this script never touches them.
#
# Ceiling: it lists every container with the label each run. Fine for a fleet
# of tens; if that ever hurts, add `--filter status=exited` and drop the grace.
#
# Registered as the scheduled task "MM CASHCAT container janitor" (hourly, at
# startup) by `-Register`; `-WhatIf` prints what would go.
[CmdletBinding(SupportsShouldProcess)]
param(
    [int]$GraceMinutes = 60,
    [switch]$Register
)

$ErrorActionPreference = 'Stop'
$taskName = 'MM CASHCAT container janitor'
$imageTitle = 'CASHCAT Cartea-Jaimungal Rust runtime'
$keep = @('cashcat-live', 'mm-grid-dryrun')

if ($Register) {
    # `conhost --headless` gives powershell a console with no window; launched
    # bare, an interactive task flashes a terminal every hour. The flag is
    # undocumented (Windows 10 1809+); if a Windows update ever breaks it, the
    # fallback is registering with -LogonType S4U, which needs an elevated shell.
    $action = New-ScheduledTaskAction -Execute 'conhost.exe' -Argument (
        "--headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    )
    # AtLogOn rather than AtStartup, and no -RunLevel Highest: both need an
    # elevated shell to register ("Access is denied" otherwise), `docker rm`
    # needs neither, and this host auto-logs on after a reboot, so logon is
    # startup here.
    $logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $hourly = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(5) `
        -RepetitionInterval ([TimeSpan]::FromHours(1)) `
        -RepetitionDuration ([TimeSpan]::FromDays(3650))
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::FromMinutes(10))
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger @($logon, $hourly) `
        -Settings $settings -Force -ErrorAction Stop | Out-Null
    Write-Output "registered '$taskName' (hourly + at logon)"
    return
}

$names = docker ps -a --filter "label=org.opencontainers.image.title=$imageTitle" --format '{{.Names}}'
if ($LASTEXITCODE -ne 0) { throw 'docker ps failed; is Docker running?' }
$now = [DateTimeOffset]::UtcNow
foreach ($name in @($names) | Where-Object { $_ -and $keep -notcontains $_ }) {
    $state = docker inspect $name --format '{{.State.Status}}|{{.State.FinishedAt}}'
    if ($LASTEXITCODE -ne 0) { continue }
    $status, $finished = $state -split '\|', 2
    if ($status -notin @('exited', 'dead')) { continue }
    $finishedAt = [DateTimeOffset]::Parse($finished, [Globalization.CultureInfo]::InvariantCulture)
    if (($now - $finishedAt).TotalMinutes -lt $GraceMinutes) { continue }
    if ($PSCmdlet.ShouldProcess($name, "docker rm ($status since $finished)")) {
        docker rm $name | Out-Null
        Write-Output "removed $name ($status since $finished)"
    }
}
