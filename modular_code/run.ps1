# Uses the activated Python; falls back to this machine's existing pytorch env.
$ErrorActionPreference = 'Stop'
$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($pythonCommand) { $python = $pythonCommand.Source }
else { $python = Join-Path $env:USERPROFILE 'anaconda3\envs\pytorch\python.exe' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Activate a conda environment with numpy, opencv-python and scipy.' }
Push-Location $PSScriptRoot
try { & $python -m kinect_pipeline @args; $result = $LASTEXITCODE }
finally { Pop-Location }
if ($result -ne 0) { throw "Pipeline exited with code $result" }
