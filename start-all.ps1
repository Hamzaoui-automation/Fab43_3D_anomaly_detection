<#
    Start the whole PrintSight + PrintGuard stack, each service in its own window.

        .\start-all.ps1              # real printer: connect it from the dashboard
        .\start-all.ps1 -Simulator   # no printer available: also start the Bambu printer simulator
        .\start-all.ps1 -Armed       # allow detections to pause the printer

    Services, in dependency order:

        [sim] Bambu printer simulator  TLS 6000 + 8883 on 127.0.0.1   (-Simulator only)
        1     MQTT broker              tcp 1883 + websocket 9001
        2     Dashboard backend        http://localhost:5000   (local MongoDB + MQTT subscriber)
        3     PrintGuard edge node     http://localhost:8080   (waits for a printer)
        4     Dashboard frontend       http://localhost:3000

    Then sign in -> Connect Node -> Bambu Lab -> IP address, serial number, access code.
    Nothing is streamed until the edge node has verified all three against the printer.
    Close the spawned windows (or Ctrl+C in each) to stop.
#>

param(
    [switch]$Simulator,
    [string]$SimulatorSerial = "01S00SIM0000001",
    [string]$SimulatorAccessCode = "12345678",
    [switch]$Armed,
    [switch]$NoFrontend
)

$ErrorActionPreference = "Stop"
$root       = $PSScriptRoot
$printguard = Join-Path $root "PrintGuard"
$dashboard  = Join-Path $root "printSight"

function Start-ServiceWindow {
    param([string]$Title, [string]$WorkDir, [string]$Command)
    Write-Host "  starting $Title ..." -ForegroundColor Cyan
    Start-Process powershell -ArgumentList @(
        "-NoExit", "-Command",
        "`$host.UI.RawUI.WindowTitle='$Title'; Set-Location '$WorkDir'; $Command"
    ) | Out-Null
}

function Test-Port {
    param([string]$HostName, [int]$Port)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        return ($client.ConnectAsync($HostName, $Port).Wait(700) -and $client.Connected)
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

function Wait-ForPort {
    param([int]$Port, [string]$Label, [int]$TimeoutSec = 90)
    Write-Host "  waiting for $Label on port $Port ..." -NoNewline
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        # Vite may listen on ::1 only and Flask on IPv4 only — accept either.
        if ((Test-Port "127.0.0.1" $Port) -or (Test-Port "::1" $Port)) {
            Write-Host " ready" -ForegroundColor Green
            return $true
        }
        Start-Sleep -Milliseconds 1000
        Write-Host "." -NoNewline
    }
    Write-Host " TIMED OUT" -ForegroundColor Yellow
    return $false
}

Write-Host ""
Write-Host "==================================================================="
Write-Host "  PrintSight + PrintGuard"
Write-Host "==================================================================="
Write-Host "  printer : $(if ($Simulator) { 'SIMULATOR - no real printer' } else { 'real Bambu Lab printer, connected from the dashboard' })"
Write-Host "  safety  : $(if ($Armed) { 'ARMED - detections may pause the printer' } else { 'DRY-RUN - the printer is never commanded' })"
Write-Host "==================================================================="
Write-Host ""

if ($Simulator) {
    Start-ServiceWindow "Bambu printer SIMULATOR" $printguard `
        "python tools/bambu_simulator.py --serial $SimulatorSerial --access-code $SimulatorAccessCode"
    Wait-ForPort 8883 "printer simulator" 40 | Out-Null
}

Start-ServiceWindow "MQTT broker" $printguard "python tools/dev_broker.py"
Wait-ForPort 1883 "MQTT broker" 40 | Out-Null

Start-ServiceWindow "Dashboard backend" (Join-Path $dashboard "backend") "npm run dev"
Wait-ForPort 5000 "dashboard backend" 180 | Out-Null

$safety = if ($Armed) { "" } else { "--dry-run" }
Start-ServiceWindow "PrintGuard edge node" $printguard "python run.py $safety --mqtt-host localhost --http-port 8080"
Wait-ForPort 8080 "PrintGuard edge node" 120 | Out-Null

if (-not $NoFrontend) {
    Start-ServiceWindow "Dashboard frontend" (Join-Path $dashboard "frontend") "npm run dev"
    Wait-ForPort 3000 "dashboard frontend" 90 | Out-Null
}

Write-Host ""
Write-Host "===================================================================" -ForegroundColor Green
Write-Host "  Everything is up" -ForegroundColor Green
Write-Host "===================================================================" -ForegroundColor Green
Write-Host "  Dashboard   http://localhost:3000"
Write-Host "  Edge node   http://localhost:8080"
Write-Host ""
Write-Host "  Sign in, open Connect Node, choose 'Bambu Lab printer' and enter:"
if ($Simulator) {
    Write-Host "      IP address   127.0.0.1" -ForegroundColor Yellow
    Write-Host "      Serial       $SimulatorSerial" -ForegroundColor Yellow
    Write-Host "      Access code  $SimulatorAccessCode" -ForegroundColor Yellow
    Write-Host "  (simulated printer: its camera shows a watermarked test scene)"
} else {
    Write-Host "      IP address   printer screen: Settings > WLAN"
    Write-Host "      Serial       printer screen: Settings > Device"
    Write-Host "      Access code  printer screen: Settings > General > LAN Only Mode"
}
Write-Host "==================================================================="
Write-Host ""
