<#
.SYNOPSIS
  VoltaXceed (`vx`) Windows x64 Installer
.DESCRIPTION
  Queries GitHub Releases for wjsghk7664/VoltaXceed, verifies SHA256SUMS.txt,
  and installs vx.exe (and vx-serve.exe if bundled) from a Windows .zip or .exe release asset.
  If the selected release does not yet publish a prebuilt Windows asset, exits cleanly
  with instructions to build from source or check GitHub Releases.
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\VoltaXceed",
  [string]$Repo = "wjsghk7664/VoltaXceed",
  [string]$Asset = "",
  [switch]$HostOnly,
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "VoltaXceed requires 64-bit Windows (x64)."
}

$ApiHeaders = @{
  "Accept"     = "application/vnd.github+json"
  "User-Agent" = "VoltaXceed-Installer"
}
$ReleaseApiUrl = if ($Version -eq "latest") {
  "https://api.github.com/repos/$Repo/releases/latest"
} else {
  "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

$Release = $null
try {
  $Release = Invoke-RestMethod -Uri $ReleaseApiUrl -Headers $ApiHeaders -UseBasicParsing
} catch {
  if (-not $Asset) {
    Write-Warning "[vx] Could not query GitHub Releases API for $Repo ($Version): $($_.Exception.Message)"
    Write-Host "Check available releases at: https://github.com/$Repo/releases"
    return
  }
}

$Tag = if ($Release -and $Release.tag_name) { [string]$Release.tag_name } else { $Version }
$ReleaseAssets = if ($Release -and $Release.assets) { @($Release.assets) } else { @() }

$SelectedAssetObj = $null
$SelectedAssetName = $Asset
$DownloadUrl = $null
$SumsUrl = $null

if ($ReleaseAssets.Count -gt 0) {
  $SumsObj = $ReleaseAssets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1
  if ($SumsObj) { $SumsUrl = [string]$SumsObj.browser_download_url }

  if ($Asset) {
    $SelectedAssetObj = $ReleaseAssets | Where-Object { $_.name -eq $Asset } | Select-Object -First 1
    if ($SelectedAssetObj) {
      $SelectedAssetName = [string]$SelectedAssetObj.name
      $DownloadUrl = [string]$SelectedAssetObj.browser_download_url
    }
  } else {
    $WinCandidates = @($ReleaseAssets | Where-Object {
      $_.name -match '(?i)(win64|windows.*(x86_64|x64|amd64)).*\.(zip|exe)$'
    })
    if ($HostOnly) {
      $SelectedAssetObj = $WinCandidates | Where-Object { $_.name -match '(?i)host' } | Select-Object -First 1
    } else {
      $SelectedAssetObj = $WinCandidates | Where-Object { $_.name -match '(?i)cuda' } | Select-Object -First 1
    }
    if (-not $SelectedAssetObj -and $WinCandidates.Count -gt 0) {
      $SelectedAssetObj = $WinCandidates | Select-Object -First 1
    }
    if ($SelectedAssetObj) {
      $SelectedAssetName = [string]$SelectedAssetObj.name
      $DownloadUrl = [string]$SelectedAssetObj.browser_download_url
    }
  }
}

if (-not $DownloadUrl) {
  if ($Asset) {
    $BaseUrl = if ($Tag -eq "latest") {
      "https://github.com/$Repo/releases/latest/download"
    } else {
      "https://github.com/$Repo/releases/download/$Tag"
    }
    $DownloadUrl = "$BaseUrl/$Asset"
    if (-not $SumsUrl) { $SumsUrl = "$BaseUrl/SHA256SUMS.txt" }
  } else {
    Write-Host "[vx] No prebuilt Windows binary/archive is published in $Repo release '$Tag' yet."
    Write-Host ""
    Write-Host "Available options:"
    Write-Host "  1. Check GitHub Releases for newer Windows builds:"
    Write-Host "       https://github.com/$Repo/releases"
    Write-Host "  2. Build from source on Windows (Visual Studio 2022 + CMake + Ninja + CUDA 12.9):"
    Write-Host "       git clone https://github.com/$Repo.git"
    Write-Host "       cd VoltaXceed"
    Write-Host "       cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON -DVX_CUDA_ARCH=70-real"
    Write-Host "       cmake --build build --target vx vx-serve -j"
    return
  }
}

if (-not $SumsUrl) {
  $BaseUrl = if ($Tag -eq "latest") {
    "https://github.com/$Repo/releases/latest/download"
  } else {
    "https://github.com/$Repo/releases/download/$Tag"
  }
  $SumsUrl = "$BaseUrl/SHA256SUMS.txt"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vx-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $AssetPath = Join-Path $TmpDir $SelectedAssetName
  $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"

  Write-Host "[vx] Downloading $SelectedAssetName ($Tag) from $Repo..."
  Invoke-WebRequest -Uri $DownloadUrl -OutFile $AssetPath -UseBasicParsing
  Invoke-WebRequest -Uri $SumsUrl -OutFile $SumPath -UseBasicParsing

  $Expected = $null
  foreach ($line in Get-Content -Path $SumPath) {
    $trim = $line.Trim()
    if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(\./)?(.+)$') {
      if ($Matches[3].Trim() -eq $SelectedAssetName) {
        $Expected = $Matches[1].ToLowerInvariant()
        break
      }
    }
  }
  if (-not $Expected) {
    throw "Could not find $SelectedAssetName checksum in SHA256SUMS.txt"
  }

  $Actual = (Get-FileHash -Path $AssetPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $SelectedAssetName! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[vx] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $DestExe = Join-Path $InstallDir "vx.exe"

  if ($SelectedAssetName -match '(?i)\.zip$') {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $AssetPath -DestinationPath $ExtractDir -Force
    $VxExe = Get-ChildItem -Path $ExtractDir -Recurse -Filter "vx.exe" -File | Select-Object -First 1
    if (-not $VxExe) {
      throw "Archive $SelectedAssetName did not contain vx.exe"
    }
    $BinSrcDir = $VxExe.Directory.FullName
    $BundleRoot = if ((Split-Path -Leaf $BinSrcDir) -ieq "bin") {
      Split-Path -Parent $BinSrcDir
    } else {
      $BinSrcDir
    }

    # P1-11: Preserve CMake install layout (`bin/*` + `scripts/` + `assets/` + `licenses/`)
    # matching `cli.cpp` (`find_bundled_script`) and `gpu_backend.cpp` (`public_asset_dirs`) so `vx pull --list` works out-of-tree.
    foreach ($BinName in @("vx.exe", "vx-serve.exe", "vx-spec.exe", "vx-tier.exe", "vx-prefill.exe")) {
      $Cand = Join-Path $BinSrcDir $BinName
      if (-not (Test-Path $Cand -PathType Leaf)) {
        $Found = Get-ChildItem -Path $ExtractDir -Recurse -Filter $BinName -File | Select-Object -First 1
        if ($Found) { $Cand = $Found.FullName } else { $Cand = $null }
      }
      if ($Cand) {
        $DestBin = Join-Path $InstallDir $BinName
        Copy-Item -Path $Cand -Destination $DestBin -Force
        Write-Host "[vx] Installed to $DestBin"
      }
    }
    foreach ($Dll in Get-ChildItem -Path $BinSrcDir -Filter "*.dll" -File -ErrorAction SilentlyContinue) {
      Copy-Item -Path $Dll.FullName -Destination (Join-Path $InstallDir $Dll.Name) -Force
    }

    $InstallTrim = $InstallDir.TrimEnd('\', '/')
    if ((Split-Path -Leaf $InstallTrim) -ieq "bin") {
      $PrefixDir = Split-Path -Parent $InstallTrim
      $ScriptsDst = Join-Path $PrefixDir "share\voltaxceed\scripts"
      $AssetsDst = Join-Path $PrefixDir "share\voltaxceed\assets"
      $LicensesDst = Join-Path $PrefixDir "share\licenses\voltaxceed"
    } else {
      $ScriptsDst = Join-Path $InstallTrim "scripts"
      $AssetsDst = Join-Path $InstallTrim "assets"
      $LicensesDst = Join-Path $InstallTrim "licenses"
    }

    $CopyTree = {
      param([string]$Src, [string]$Dst)
      if (Test-Path $Src -PathType Container) {
        New-Item -ItemType Directory -Path $Dst -Force | Out-Null
        Copy-Item -Path (Join-Path $Src "*") -Destination $Dst -Recurse -Force
        Write-Host "[vx] Installed $Dst"
      }
    }

    $ScriptsSrc = Join-Path $BundleRoot "share\voltaxceed\scripts"
    if (-not (Test-Path $ScriptsSrc -PathType Container)) { $ScriptsSrc = Join-Path $BundleRoot "scripts" }
    & $CopyTree $ScriptsSrc $ScriptsDst

    $AssetsSrc = Join-Path $BundleRoot "share\voltaxceed\assets"
    if (-not (Test-Path $AssetsSrc -PathType Container)) { $AssetsSrc = Join-Path $BundleRoot "assets" }
    & $CopyTree $AssetsSrc $AssetsDst

    $LicensesSrc = Join-Path $BundleRoot "share\licenses\voltaxceed"
    & $CopyTree $LicensesSrc $LicensesDst
  } else {
    Copy-Item -Path $AssetPath -Destination $DestExe -Force
    Write-Host "[vx] Installed to $DestExe"
  }

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $InstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$InstallDir"
      Write-Host "[vx] Added $InstallDir to User PATH (restart terminal if needed)."
    }
  }

  & $DestExe --version
  Write-Host ""
  Write-Host "Quick Start:"
  Write-Host "  vx probe"
  Write-Host "  vx pull --list"
  Write-Host "  vx list"
  Write-Host "  vx serve <model.gguf|dir>"
} finally {
  Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
