[CmdletBinding()]
param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

if (-not $Python) {
    $Python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
}

try {
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT -or
        -not [Environment]::Is64BitOperatingSystem) {
        throw "Build INADM with Windows x64 and Python 3.12 x64."
    }
    $processors = @(Get-CimInstance -ClassName Win32_Processor)
    if (-not $processors -or ($processors | Where-Object { $_.Architecture -ne 9 })) {
        throw "INADM requires a native Windows x64 build host."
    }
    $root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
    $pythonExe = (Get-Command -Name $Python -CommandType Application | Select-Object -First 1).Source
    $preflight = @'
import struct
import sys

if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
    raise SystemExit("Use Python 3.12 x64.")

import PyInstaller
import PySide6.QtWidgets
import joblib
import numpy
import pandas
import scipy
import sklearn
import torch
from inadm.desktop.localization import catalog

if torch.version.cuda is not None or torch.version.hip is not None:
    raise SystemExit("Install the CPU-only PyTorch wheel.")
if catalog().get("Dashboard") == "Dashboard" or not catalog().get("Dashboard"):
    raise SystemExit("The installed INADM package is missing its Ukrainian catalog.")
'@
    $preflight | & $pythonExe -
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency check failed. Install the Windows build dependencies from README.md."
    }

    $work = Join-Path $root ("build\windows-" + [guid]::NewGuid())
    $staging = Join-Path $work "dist"
    $dist = Join-Path $root "dist"
    $package = Join-Path $staging "INADM"
    $exe = Join-Path $package "INADM.exe"
    $archive = "INADM-Windows-x64.zip"
    $stagedZip = Join-Path $staging $archive
    New-Item -ItemType Directory -Path $work -Force | Out-Null

    Push-Location $root
    try {
        & $pythonExe -m PyInstaller --clean --distpath $staging --workpath (Join-Path $work "work") `
            (Join-Path $root "packaging\INADM.spec")
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
            throw "PyInstaller failed to produce INADM.exe."
        }
    }
    finally {
        Pop-Location
    }

    # Smoke test checks packaged resources and launches the EXE outside the project.
    & (Join-Path $PSScriptRoot "smoke_windows.ps1") -Exe $exe
    if (-not $?) {
        throw "The Windows GUI smoke test did not pass."
    }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory(
        $package, $stagedZip, [IO.Compression.CompressionLevel]::Optimal, $true
    )
    New-Item -ItemType Directory -Path $dist -Force | Out-Null
    $previous = Join-Path $dist ("previous\" + (Split-Path -Leaf $work))
    $published = @()
    $backedUp = @()
    try {
        foreach ($name in @("INADM", $archive)) {
            $existing = Join-Path $dist $name
            if (Test-Path -LiteralPath $existing) {
                New-Item -ItemType Directory -Path $previous -Force | Out-Null
                Move-Item -LiteralPath $existing -Destination (Join-Path $previous $name)
                $backedUp += $name
            }
        }
        foreach ($name in @("INADM", $archive)) {
            Move-Item -LiteralPath (Join-Path $staging $name) -Destination (Join-Path $dist $name)
            $published += $name
        }
    }
    catch {
        foreach ($name in $published) {
            Move-Item -LiteralPath (Join-Path $dist $name) -Destination (Join-Path $staging $name)
        }
        foreach ($name in $backedUp) {
            Move-Item -LiteralPath (Join-Path $previous $name) -Destination (Join-Path $dist $name)
        }
        throw
    }
    Write-Host "Executable: $(Join-Path $dist 'INADM\INADM.exe')"
    Write-Host "ZIP: $(Join-Path $dist $archive)"
    if ($backedUp.Count) {
        Write-Host "Previous build preserved at: $previous"
    }
}
catch {
    Write-Error -Message "INADM build failed: $($_.Exception.Message)" -ErrorAction Continue
    exit 1
}
