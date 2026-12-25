# Start the Cut! backend (FastAPI :8000) and web app (Next.js :3000) on Windows.
#   powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

# Ports 8000/3000: a leftover Cut! from this folder is stopped; anything else is reported, never killed.
foreach ($port in 8000, 3000) {
  $held = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($held) {
    $owner = $held.OwningProcess
    # The venv's python.exe is a launcher, so check the listening process and its parent.
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$owner" -ErrorAction SilentlyContinue
    $parent = if ($proc) { Get-CimInstance Win32_Process -Filter "ProcessId=$($proc.ParentProcessId)" -ErrorAction SilentlyContinue }
    $cmd = "$($proc.CommandLine) $($parent.CommandLine)"
    if ($cmd.Contains($Root)) {
      Write-Host "  Stopping an older Cut! on port $port (PID $owner)."
      cmd /c "taskkill /PID $owner /T /F >nul 2>&1"
      Start-Sleep -Milliseconds 500
    } else {
      $name = (Get-Process -Id $owner -ErrorAction SilentlyContinue).ProcessName
      Write-Host "  Port $port is in use by $name (PID $owner), which isn't this Cut! folder." -ForegroundColor Yellow
      Write-Host "  Close that program and run this again."
      exit 1
    }
  }
}

$venv = Join-Path $Root "backend\.venv"
$py = Join-Path $venv "Scripts\python.exe"
$req = Join-Path $Root "backend\requirements.txt"
if (-not (Test-Path $py)) { python -m venv $venv }
# Reinstall whenever requirements.txt changes (a fresh pull can add packages).
$stamp = Join-Path $venv "cut-requirements.sha256"
$want = (Get-FileHash $req -Algorithm SHA256).Hash
$have = if (Test-Path $stamp) { Get-Content $stamp } else { "" }
if ($want -ne $have) {
  Write-Host "  Installing backend packages (includes the local speech engine)..."
  & $py -m pip install -q --disable-pip-version-check -r $req
  if ($LASTEXITCODE -eq 0) { Set-Content -Path $stamp -Value $want } else { Write-Host "  pip install failed; see the messages above." -ForegroundColor Yellow }
}
# ffmpeg: PATH, FFMPEG/FFPROBE in backend\.env, or `pip install static-ffmpeg` into the venv.
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  & $py -m pip install -q static-ffmpeg
}
# The speech model is downloaded once into backend\models and then works offline.
Push-Location (Join-Path $Root "backend"); & $py -m cut.models; Pop-Location

# Web packages: reinstall whenever package.json or the lockfile changes (e.g. a security override).
$webDir = Join-Path $Root "web"
$webStamp = Join-Path $webDir "node_modules\.cut-packages.sha256"
$webWant = ((Get-FileHash (Join-Path $webDir "package.json")).Hash + (Get-FileHash (Join-Path $webDir "package-lock.json")).Hash)
$webHave = if (Test-Path $webStamp) { Get-Content $webStamp } else { "" }
if (-not (Test-Path (Join-Path $webDir "node_modules")) -or $webWant -ne $webHave) {
  Push-Location $webDir; npm install --no-fund; $ok = $LASTEXITCODE -eq 0; Pop-Location
  if ($ok) { Set-Content -Path $webStamp -Value $webWant }
}
if (-not (Test-Path (Join-Path $Root "voiceos-integration\node_modules"))) { Push-Location (Join-Path $Root "voiceos-integration"); bun install; Pop-Location }

$backend = Start-Process -PassThru -NoNewWindow -WorkingDirectory (Join-Path $Root "backend") $py `
  -ArgumentList "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000", "--ws-max-size", "65536"
$web = Start-Process -PassThru -NoNewWindow -WorkingDirectory (Join-Path $Root "web") "npm.cmd" -ArgumentList "run", "dev"

Write-Host ""
Write-Host "  Cut! backend  http://localhost:8000"
Write-Host "  Cut! editor   http://localhost:3000/studio"
Write-Host "  Press Ctrl+C to stop."
try { Wait-Process -Id $backend.Id, $web.Id } finally {
  # /T also stops the node and python children, so the ports are free next time.
  cmd /c "taskkill /PID $($backend.Id) /T /F >nul 2>&1"
  cmd /c "taskkill /PID $($web.Id) /T /F >nul 2>&1"
}
