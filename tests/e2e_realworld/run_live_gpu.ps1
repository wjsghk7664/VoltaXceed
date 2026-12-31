# SPDX-License-Identifier: MIT
# Lane C: Windows Live GPU runner (local RTX 3060 12GB WDDM, sm_86).
# Compatible with Windows PowerShell 5.1+. Keeps all temp/cache directories on D:\ (never C:).
[CmdletBinding()]
param(
    [string]$VxBin = $env:VX_BIN,
    [string]$VxdBin = $env:VXD_BIN,
    [string]$MoeModel = $env:E2E_MOE_MODEL,
    [string]$DenseModel = $env:E2E_DENSE_MODEL,
    [string]$Ds41Model = $env:E2E_DS41_MODEL,
    [string]$Hy4Model = $env:E2E_HY4_MODEL,
    [string]$DflashPath = $env:E2E_DFLASH_PATH,
    [string]$MtpPath = $env:E2E_MTP_PATH,
    [string]$Mmproj = $env:E2E_MMPROJ,
    [string]$RouterModelsDir = $env:E2E_ROUTER_MODELS_DIR,
    [string]$SparkdashDir = $env:E2E_SPARKDASH_DIR,
    [string]$CudaVisibleDevices = $(if ($env:CUDA_VISIBLE_DEVICES) { $env:CUDA_VISIBLE_DEVICES } else { "0" }),
    [int]$Ctx = $(if ($env:E2E_CTX) { [int]$env:E2E_CTX } else { 4096 }),
    [int]$Slots = $(if ($env:E2E_SLOTS) { [int]$env:E2E_SLOTS } else { 4 }),
    [string]$PythonBin = $(if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }),
    [string]$TempRoot = $(if ($env:E2E_TEMP_DIR) { $env:E2E_TEMP_DIR } else { "D:\xceed-v1\campaign\e2e_realworld_staging\.tmp" }),
    [string[]]$PytestArgs = @()
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $VxBin) {
    $candidates = @(
        (Join-Path $ScriptDir "..\..\build\Release\vx.exe"),
        (Join-Path $ScriptDir "..\..\build\vx.exe"),
        "D:\xceed-v1\cudaxceed\build\Release\vx.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) {
            $VxBin = (Resolve-Path -LiteralPath $c).Path
            break
        }
    }
}

if (-not $VxBin -or -not (Test-Path -LiteralPath $VxBin)) {
    Write-Error "VX_BIN not found. Pass -VxBin <path\to\vx.exe> or set `$env:VX_BIN."
    exit 2
}

if (-not $MoeModel -and -not $DenseModel -and -not $Ds41Model -and -not $Hy4Model -and -not $env:E2E_MODEL -and -not $env:E2E_BASE_URL) {
    Write-Error "Provide -DenseModel, -MoeModel, -Ds41Model, -Hy4Model, or set `$env:E2E_BASE_URL before running Lane C."
    exit 2
}

# Ensure all scratch/temp/cache paths stay on D:\ (avoid OS C: SSD)
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
$CacheDir = Join-Path $TempRoot "pytest_cache"
New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

$env:TMP = $TempRoot
$env:TEMP = $TempRoot
$env:E2E_TEMP_DIR = $TempRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:E2E_LANE = "live_windows"
$env:VX_BIN = $VxBin
if ($VxdBin) { $env:VXD_BIN = $VxdBin }
if ($MoeModel) { $env:E2E_MOE_MODEL = $MoeModel }
if ($DenseModel) { $env:E2E_DENSE_MODEL = $DenseModel }
if ($Ds41Model) { $env:E2E_DS41_MODEL = $Ds41Model }
if ($Hy4Model) { $env:E2E_HY4_MODEL = $Hy4Model }
if ($DflashPath) { $env:E2E_DFLASH_PATH = $DflashPath }
if ($MtpPath) { $env:E2E_MTP_PATH = $MtpPath }
if ($Mmproj) { $env:E2E_MMPROJ = $Mmproj }
if ($RouterModelsDir) { $env:E2E_ROUTER_MODELS_DIR = $RouterModelsDir }
if ($SparkdashDir) { $env:E2E_SPARKDASH_DIR = $SparkdashDir }
$env:CUDA_VISIBLE_DEVICES = $CudaVisibleDevices
$env:E2E_CTX = "$Ctx"
$env:E2E_SLOTS = "$Slots"

$markers = @()
if (-not $DflashPath -and -not $MtpPath -and -not $Hy4Model) {
    $markers += "not spec_decode"
}
if (-not $Mmproj) {
    $markers += "not vision"
}
$markerExpr = if ($markers.Count -gt 0) { $markers -join " and " } else { "" }

Write-Host "[Lane C: Windows Live GPU] VX_BIN=$VxBin CUDA_VISIBLE_DEVICES=$CudaVisibleDevices TMP=$TempRoot"
if ($markerExpr) {
    Write-Host "[Lane C: Windows Live GPU] MARKERS=($markerExpr)"
}

$VxBin = (Resolve-Path -LiteralPath $VxBin).Path
$argsList = @(
    "-m", "pytest",
    "-c", (Join-Path $ScriptDir "pytest.ini"),
    "-o", "cache_dir=$CacheDir",
    "--lane=live_windows",
    "--vx-bin=$VxBin",
    "--ctx=$Ctx",
    "--slots=$Slots"
)
if ($markerExpr) {
    $argsList += @("-m", $markerExpr)
}
$argsList += $ScriptDir
if ($PytestArgs.Count -gt 0) {
    $argsList += $PytestArgs
}

Push-Location $ScriptDir
try {
    & $PythonBin @argsList
    $rc = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $rc
