$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location $projectRoot
try {
  Write-Host "Installing frontend and API packages..."
  npm install
  if ($LASTEXITCODE -ne 0) { throw "npm install failed with exit code $LASTEXITCODE" }
  $python = Get-Command python -ErrorAction Stop
  $venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
  if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "Creating Python worker environment..."
    & $python.Source -m venv --system-site-packages (Join-Path $projectRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Python virtual environment creation failed." }
  }
  Write-Host "Installing Python worker requirements..."
  & $venvPython -m pip install --disable-pip-version-check -r (Join-Path $projectRoot "backend\requirements.txt")
  if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed." }
  Write-Host "Setup complete. Run npm run dev."
}
finally {
  Pop-Location
}
