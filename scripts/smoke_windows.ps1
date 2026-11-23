[CmdletBinding()]
param(
    [string]$Exe = "",
    [ValidateRange(1, 600)][int]$TimeoutSeconds = 90
)

$ErrorActionPreference = "Stop"

if (-not $Exe) {
    $Exe = Join-Path $PSScriptRoot "..\dist\INADM\INADM.exe"
}

try {
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
        throw "The Windows EXE smoke test must run on Windows."
    }
    $exePath = (Resolve-Path -LiteralPath $Exe).Path
    $internal = Join-Path (Split-Path -Parent $exePath) "_internal"
    $locales = Join-Path $internal "inadm\desktop\locales"
    foreach ($name in @("uk.json", "qtbase_uk.qm")) {
        if (-not (Test-Path -LiteralPath (Join-Path $locales $name) -PathType Leaf)) {
            throw "Missing packaged localization resource: $name"
        }
    }
    foreach ($name in @("qwindows.dll", "torch_cpu.dll")) {
        if (-not (Get-ChildItem -LiteralPath $internal -Recurse -File -Filter $name |
                  Select-Object -First 1)) {
            throw "Missing packaged runtime DLL: $name"
        }
    }

    $scratch = Join-Path ([IO.Path]::GetTempPath()) ("inadm-smoke-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $scratch | Out-Null
    try {
        $receipt = Join-Path $scratch "smoke.json"
        $quoteReceipt = '"{0}"' -f $receipt
        $process = Start-Process -FilePath $exePath -ArgumentList @("--smoke-test", $quoteReceipt) `
                                 -WorkingDirectory $scratch -PassThru
        try {
            if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
                Stop-Process -Id $process.Id -Force
                $process.WaitForExit()
                throw "INADM.exe did not finish its GUI smoke test within $TimeoutSeconds seconds."
            }
            if (-not (Test-Path -LiteralPath $receipt -PathType Leaf)) {
                throw "INADM.exe exited with code $($process.ExitCode) without a startup receipt."
            }
            $result = Get-Content -LiteralPath $receipt -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($process.ExitCode -ne 0 -or $result.status -ne "ok" -or
                $result.platform -ne "windows" -or $result.pages -ne 6 -or
                -not $result.csv_unchanged -or (@($result.languages) -join ",") -ne "uk,en") {
                throw "INADM.exe smoke test failed: $($result | ConvertTo-Json -Compress)"
            }
        }
        finally {
            $process.Dispose()
        }
        Write-Host "Smoke test passed: Windows Qt GUI, Ukrainian startup, live language switching, stable CSV export, clean exit."
    }
    finally {
        Remove-Item -LiteralPath $scratch -Recurse -Force
    }
}
catch {
    Write-Error -Message "INADM Windows smoke test failed: $($_.Exception.Message)" -ErrorAction Continue
    exit 1
}
