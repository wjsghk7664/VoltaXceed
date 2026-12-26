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

  [string]$AssetPrefix = "cudaxceed",

  [string]$Repo = "",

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
$SafePrefix = ($AssetPrefix -replace '[^A-Za-z0-9._-]', '-').ToLowerInvariant()
$PkgName = "$SafePrefix-$SafeTag-windows-x64-$SafeArch"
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
  Write-Host "[package] Merging SHA256SUMS.txt for release $Tag ..."
  $shaTmpDir = Join-Path $OutDir ("sha-merge-" + [guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory -Force -Path $shaTmpDir | Out-Null
  try {
    $repoArgs = @()
    if (-not [string]::IsNullOrWhiteSpace($Repo)) {
      $repoArgs = @("--repo", $Repo)
    }

    # Fail-closed asset check: query existing release assets BEFORE touching SHA256SUMS.txt so a
    # transient download error can NEVER clobber Linux/other-arch checksums with a partial file!
    $assetQueryOut = & $ghCmd.Source release view $Tag @repoArgs --json assets --jq '.assets[].name' 2>&1
    if ($LASTEXITCODE -ne 0) {
      throw "gh release view $Tag failed (exit $LASTEXITCODE); refusing to update SHA256SUMS.txt: $assetQueryOut"
    }
    $existingAssets = @($assetQueryOut | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ -ne "" })
    $hasRemoteSha = ($existingAssets -contains "SHA256SUMS.txt")

    $mergedMap = @{}
    if ($hasRemoteSha) {
      $dlOut = & $ghCmd.Source release download $Tag @repoArgs -p "SHA256SUMS.txt" -D $shaTmpDir 2>&1
      if ($LASTEXITCODE -ne 0) {
        throw "gh release download SHA256SUMS.txt failed for release $Tag (exit $LASTEXITCODE); refusing to clobber existing checksums: $dlOut"
      }
      $existingSha = Join-Path $shaTmpDir "SHA256SUMS.txt"
      if (-not (Test-Path -LiteralPath $existingSha -PathType Leaf) -or (Get-Item -LiteralPath $existingSha).Length -le 0) {
        throw "Downloaded SHA256SUMS.txt for release $Tag is missing or empty; refusing to clobber existing checksums."
      }
      foreach ($line in (Get-Content -LiteralPath $existingSha)) {
        $t = $line.Trim()
        if ($t -match '^([0-9a-fA-F]{64})\s+\*?\.?/?(.+)$') {
          $mergedMap[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
        }
      }
      if ($mergedMap.Count -eq 0) {
        throw "Existing SHA256SUMS.txt for release $Tag contained no valid SHA-256 entries; refusing to overwrite."
      }
    }
    $mergedMap["$PkgName.zip"] = $Hash
    $mergedLines = @($mergedMap.Keys | Sort-Object | ForEach-Object { "$($mergedMap[$_])  $_" })
    $mergedShaPath = Join-Path $shaTmpDir "SHA256SUMS.txt"
    [System.IO.File]::WriteAllText(
      $mergedShaPath,
      ($mergedLines -join "`n") + "`n",
      [System.Text.UTF8Encoding]::new($false)
    )

    Write-Host "[package] Uploading to GitHub Release $Tag ..."
    & $ghCmd.Source release upload $Tag @repoArgs $ZipPath $ShaPath $mergedShaPath --clobber
    if ($LASTEXITCODE -ne 0) {
      throw "gh release upload failed (exit $LASTEXITCODE)."
    }
    Write-Host "[package] Uploaded $PkgName.zip, $PkgName.sha256, and merged SHA256SUMS.txt to release $Tag."
  } finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $shaTmpDir
  }
}
