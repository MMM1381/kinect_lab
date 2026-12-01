[CmdletBinding()]
param([ValidateSet('v1', 'v2', 'both')][string]$Sensor = 'v1')
$ErrorActionPreference = 'Stop'
$vswhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Install Visual Studio C++ x64 build tools.' }
$build = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force -Path $build | Out-Null
$dev = Join-Path $vs 'Common7\Tools\VsDevCmd.bat'
$commands = @("@echo off", "call `"$dev`" -arch=x64 -host_arch=x64", 'if errorlevel 1 exit /b 1')
if ($Sensor -in @('v1', 'both')) {
    $sdk = $env:KINECTSDK10_DIR
    if (-not $sdk) { $sdk = 'C:\Program Files\Microsoft SDKs\Kinect\v1.8' }
    if (-not (Test-Path "$sdk\inc\NuiApi.h")) { throw 'Install Kinect SDK 1.8 or set KINECTSDK10_DIR.' }
    $source = Join-Path $PSScriptRoot 'native\capture.cpp'
    $commands += "cl /nologo /EHsc /std:c++17 /W4 /O2 /I`"$sdk\inc`" `"$source`" /Fe:capture.exe /link /LIBPATH:`"$sdk\lib\amd64`" Kinect10.lib OleAut32.lib"
    $commands += 'if errorlevel 1 exit /b 1'
}
if ($Sensor -in @('v2', 'both')) {
    $sdk = $env:KINECTSDK20_DIR
    if (-not $sdk) { $sdk = 'C:\Program Files\Microsoft SDKs\Kinect\v2.0_1409' }
    if (-not (Test-Path "$sdk\inc\Kinect.h")) { throw 'Install Kinect SDK 2.0 or set KINECTSDK20_DIR.' }
    $source = Join-Path $PSScriptRoot 'native\capture_v2.cpp'
    $commands += "cl /nologo /EHsc /std:c++17 /W4 /O2 /I`"$sdk\inc`" `"$source`" /Fe:capture_v2.exe /link /LIBPATH:`"$sdk\Lib\x64`" Kinect20.lib"
    $commands += 'if errorlevel 1 exit /b 1'
}
$batchPath = Join-Path $build 'compile.cmd'
Set-Content -LiteralPath $batchPath -Value $commands -Encoding ascii
Push-Location $build
try { & $env:ComSpec /d /c compile.cmd; if ($LASTEXITCODE -ne 0) { throw 'C++ build failed.' } }
finally { Pop-Location }
