<#
.SYNOPSIS
  Package a CUDAXceed Windows x64 CUDA release archive (.zip + .sha256).

.DESCRIPTION
  Runs `cmake --install` from an existing Ninja/Visual Studio release build directory
  (default: build-cuda), bundles executables, assets, helper scripts, licenses, and
  a Windows quick-start note into `dist\cudaxceed-<Tag>-windows-x64-<ArchLabel>.zip`,
  computes its SHA-256 digest, and optionally uploads both files to a GitHub Release via `gh`.

.EXAMPLE
  .\scripts\package_windows_release.ps1 -Tag v0.7.0 -BuildDir build-cuda
  .\scripts\package_windows_release.ps1 -Tag v0.7.0 -BuildDir build-cuda -ArchLabel allarch -Upload
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$Tag,

  [string]$BuildDir = "build-cuda",

  [string]$ArchLabel = "allarch",

  [string]$Config = "Release",

  [string]$OutDir = "",

  [switch]$SkipTests,

  [switch]$Upload
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
  $OutDir = Join-Path $RepoRoot "dist"
}

if (-not (Test-Path $BuildDir)) {
  throw "Build directory not found: $BuildDir"
}

function Resolve-CMakeTool([string]$ToolName) {
  $cmd = Get-Command $ToolName -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  foreach ($root in @("C:\Program Files\CMake\bin", "C:\Program Files\Microsoft Visual Studio", "C:\Program Files (x86)\Microsoft Visual Studio")) {
    if (-not (Test-Path $root)) { continue }
    $hit = Get-ChildItem -Path $root -Recurse -Filter "$ToolName.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if ($hit) { return $hit }
  }
  throw "$ToolName.exe not found on PATH or in Visual Studio CMake installation."
}

$CmakeExe = Resolve-CMakeTool "cmake"
$CtestExe = Resolve-CMakeTool "ctest"

if (-not $SkipTests) {
  Write-Host "[package] Running CTest suite in $BuildDir (config=$Config) ..."
  & $CtestExe --test-dir $BuildDir -C $Config --output-on-failure
  if ($LASTEXITCODE -ne 0) {
    throw "CTest failed (exit $LASTEXITCODE); aborting release packaging."
  }
}

$SafeTag = ($Tag -replace '[^A-Za-z0-9._-]', '-')
$SafeArch = ($ArchLabel -replace '[^A-Za-z0-9._-]', '-')
$PkgName = "cudaxceed-$SafeTag-windows-x64-$SafeArch"
$StageDir = Join-Path $OutDir $PkgName
$ZipPath = Join-Path $OutDir "$PkgName.zip"
$ShaPath = Join-Path $OutDir "$PkgName.sha256"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
if (Test-Path $ShaPath) { Remove-Item -Force $ShaPath }

Write-Host "[package] Installing from $BuildDir (config=$Config) -> $StageDir ..."
& $CmakeExe --install $BuildDir --config $Config --prefix $StageDir
if ($LASTEXITCODE -ne 0) {
  throw "cmake --install failed (exit $LASTEXITCODE)."
}

# Verify expected binaries and assets exist.
foreach ($rel in @("bin\vx.exe", "bin\vx-serve.exe", "bin\vx-spec.exe", "share\licenses\cudaxceed\LICENSE")) {
  $p = Join-Path $StageDir $rel
  if (-not (Test-Path $p)) {
    throw "Expected release file missing after install: $p"
  }
}

# Bundle a concise Windows quick-start note.
$WinReadme = @"
CUDAXceed $SafeTag (Windows x64, $SafeArch)
====================================================

Quick Start (PowerShell / cmd):
  .\bin\vx.exe --version
  .\bin\vx.exe arch-matrix
  .\bin\vx.exe probe
  .\bin\vx.exe serve C:\path\to\model.gguf --port 8080

Notes:
  - CUDA runtime is statically linked. For cuBLAS prefill acceleration, install
    the NVIDIA CUDA Runtime / Toolkit (cublas64_12.dll or cublas64_13.dll on PATH
    or set VX_CUBLAS_LIB).
  - On 8-12 GB RTX 3060 / 3060 Ti / 3070 / 3080 cards, single-user serving defaults
    to 1 slot with 8K-16K context out of the box. Override with --slots N --ctx N.
  - Documentation: https://github.com/wjsghk7664/CUDAXceed
"@
Set-Content -Path (Join-Path $StageDir "README-Windows.txt") -Value $WinReadme -Encoding UTF8

Write-Host "[package] Creating $ZipPath ..."
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal

$Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$ShaLine = "$Hash  $PkgName.zip"
Set-Content -Path $ShaPath -Value $ShaLine -Encoding ASCII

Write-Host "[package] Done:"
Write-Host "  ZIP   : $ZipPath"
Write-Host "  SHA256: $ShaLine"

if ($Upload) {
  $ghCmd = Get-Command gh -ErrorAction SilentlyContinue
  if (-not $ghCmd) {
    $ghCandidate = Join-Path $env:ProgramFiles "GitHub CLI\gh.exe"
    if (Test-Path $ghCandidate) { $ghCmd = Get-Command $ghCandidate }
  }
  if (-not $ghCmd) {
    throw "gh CLI not found; install GitHub CLI or omit -Upload."
  }
  Write-Host "[package] Uploading to GitHub Release $Tag ..."
  & $ghCmd.Source release upload $Tag $ZipPath $ShaPath --clobber
  if ($LASTEXITCODE -ne 0) {
    throw "gh release upload failed (exit $LASTEXITCODE)."
  }
  Write-Host "[package] Uploaded to release $Tag."
}
