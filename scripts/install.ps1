<#
.SYNOPSIS
  VoltaXceed (`vx`) Windows x64 Installer
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\VoltaXceed",
  [string]$Repo = "wjsghk7664/VoltaXceed",
  [string]$Asset = "vx-win64-cuda.exe",
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "VoltaXceed requires 64-bit Windows (x64)."
}

if ($Version -eq "latest") {
  $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
  $BaseUrl = "https://github.com/$Repo/releases/download/$Version"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vx-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $BinPath = Join-Path $TmpDir $Asset
  $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"

  Write-Host "[vx] Downloading $Asset ($Version) from $Repo..."
  Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $BinPath -UseBasicParsing
  Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumPath -UseBasicParsing

  $Expected = $null
  foreach ($line in Get-Content -Path $SumPath) {
    $trim = $line.Trim()
    if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
      if ($Matches[2].Trim() -eq $Asset) {
        $Expected = $Matches[1].ToLowerInvariant()
        break
      }
    }
  }
  if (-not $Expected) {
    throw "Could not find $Asset checksum in SHA256SUMS.txt"
  }

  $Actual = (Get-FileHash -Path $BinPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $Asset! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[vx] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $DestExe = Join-Path $InstallDir "vx.exe"
  Copy-Item -Path $BinPath -Destination $DestExe -Force
  Write-Host "[vx] Installed to $DestExe"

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
