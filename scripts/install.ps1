<#
.SYNOPSIS
    CUDAXceed (`vx`) One-Line Windows Installer
.EXAMPLE
    irm https://raw.githubusercontent.com/wjsghk7664/CUDAXceed/main/scripts/install.ps1 | iex
#>
param(
    [string]$Version = "latest",
    [string]$InstallDir = "$env:LOCALAPPDATA\CUDAXceed\bin",
    [string]$Repo = "wjsghk7664/CUDAXceed",
    [switch]$HostOnly
)

$ErrorActionPreference = "Stop"

$apiUrl = if ($Version -eq "latest") {
    "https://api.github.com/repos/$Repo/releases/latest"
} else {
    "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

Write-Host "[CUDAXceed] Querying GitHub release metadata ($Version)..." -ForegroundColor Cyan
try {
    $headers = @{ "User-Agent" = "CUDAXceed-Installer/0.4" }
    $release = Invoke-RestMethod -Uri $apiUrl -Headers $headers -UseBasicParsing
} catch {
    Write-Error "[CUDAXceed] Failed querying release metadata from $apiUrl : $_"
    exit 1
}

$tag = $release.tag_name
$assets = @($release.assets)

# Match published Windows release archives or executables dynamically:
#   cudaxceed-*-windows-*-cuda*.zip / cudaxceed-*-windows-*-host.zip / vx-win64-*.exe
$winAssets = @($assets | Where-Object {
    $_.name -match '(?i)(windows|win64).*\.(zip|exe)$'
})

if ($winAssets.Count -eq 0) {
    Write-Host "[CUDAXceed] Release '$tag' currently publishes Linux archives only (no prebuilt Windows binary asset found)." -ForegroundColor Yellow
    Write-Host "[CUDAXceed] Check https://github.com/$Repo/releases or build from source on Windows:" -ForegroundColor Yellow
    Write-Host "  git clone https://github.com/$Repo.git && cd CUDAXceed"
    Write-Host "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON"
    Write-Host "  cmake --build build --target vx"
    exit 1
}

$chosen = $null
if ($HostOnly) {
    $chosen = $winAssets | Where-Object { $_.name -match '(?i)host' } | Select-Object -First 1
} else {
    $chosen = $winAssets | Where-Object { $_.name -match '(?i)cuda' } | Select-Object -First 1
}
if (-not $chosen) { $chosen = $winAssets | Select-Object -First 1 }

$shaAsset = $assets | Where-Object { $_.name -ieq "SHA256SUMS.txt" } | Select-Object -First 1

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$tmpDir = Join-Path $env:TEMP ("cudaxceed-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    $tmpFile = Join-Path $tmpDir $chosen.name
    Write-Host "[CUDAXceed] Downloading $($chosen.name) ($tag)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $chosen.browser_download_url -OutFile $tmpFile -UseBasicParsing

    if (-not $shaAsset) {
        throw "SHA256SUMS.txt asset is missing from release '$tag'; refusing unverified install."
    }
    Write-Host "[CUDAXceed] Verifying SHA-256 via SHA256SUMS.txt..." -ForegroundColor Cyan
    $shaText = (Invoke-WebRequest -Uri $shaAsset.browser_download_url -UseBasicParsing).Content
    $expected = $null
    foreach ($line in ($shaText -split "`r?`n")) {
        $t = $line.Trim()
        if ($t -match '^([0-9a-fA-F]{64})\s+\*?\.?/?(.+)$') {
            if ($Matches[2].Trim() -ieq $chosen.name) {
                $expected = $Matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $expected) {
        throw "Checksum entry for '$($chosen.name)' not found in SHA256SUMS.txt."
    }
    $got = (Get-FileHash -Path $tmpFile -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $expected) {
        throw "SHA-256 mismatch for $($chosen.name)! expected=$expected got=$got"
    }
    Write-Host "[CUDAXceed] SHA-256 verified ($got)." -ForegroundColor Green

    $installedCount = 0
    if ($chosen.name -match '(?i)\.zip$') {
        $extractDir = Join-Path $tmpDir "extract"
        Expand-Archive -Path $tmpFile -DestinationPath $extractDir -Force
        $vxFile = Get-ChildItem -Path $extractDir -Recurse -File -Filter "vx.exe" | Select-Object -First 1
        if (-not $vxFile) {
            throw "Archive '$($chosen.name)' did not contain vx.exe."
        }
        $binSrcDir = $vxFile.Directory.FullName
        $pkgRoot = if ((Split-Path -Leaf $binSrcDir) -ieq "bin") { Split-Path -Parent $binSrcDir } else { $binSrcDir }
        foreach ($binName in @("vx.exe", "vx-serve.exe", "vx-spec.exe", "vx-tier.exe", "vx-prefill.exe")) {
            $cand = Join-Path $binSrcDir $binName
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                $dst = Join-Path $InstallDir $binName
                Copy-Item -LiteralPath $cand -Destination $dst -Force
                Write-Host "[CUDAXceed] Installed $dst" -ForegroundColor Green
                $installedCount++
            }
        }
        if ($installedCount -eq 0) {
            throw "Archive '$($chosen.name)' did not install any binaries."
        }
        # Preserve relative CMake install layout: <prefix>/bin/* + <prefix>/share/cudaxceed/* + <prefix>/share/licenses/cudaxceed/*
        $installLeaf = Split-Path -Leaf ($InstallDir.TrimEnd('\', '/'))
        $shareDir = if ($installLeaf -ieq "bin") {
            Join-Path (Split-Path -Parent ($InstallDir.TrimEnd('\', '/'))) "share"
        } else {
            Join-Path $InstallDir "share"
        }
        $srcShareCx = Join-Path $pkgRoot "share\cudaxceed"
        if (Test-Path -LiteralPath $srcShareCx -PathType Container) {
            $dstShareCx = Join-Path $shareDir "cudaxceed"
            New-Item -ItemType Directory -Force -Path $dstShareCx | Out-Null
            Copy-Item -Path (Join-Path $srcShareCx "*") -Destination $dstShareCx -Recurse -Force
            if ($installLeaf -ine "bin") {
                $srcScripts = Join-Path $srcShareCx "scripts"
                if (Test-Path -LiteralPath $srcScripts -PathType Container) {
                    $dstScripts = Join-Path $InstallDir "scripts"
                    New-Item -ItemType Directory -Force -Path $dstScripts | Out-Null
                    Copy-Item -Path (Join-Path $srcScripts "*") -Destination $dstScripts -Recurse -Force
                }
            }
            Write-Host "[CUDAXceed] Installed companion assets/scripts into $dstShareCx" -ForegroundColor Green
        }
        $srcLic = Join-Path $pkgRoot "share\licenses\cudaxceed"
        if (Test-Path -LiteralPath $srcLic -PathType Container) {
            $dstLic = Join-Path $shareDir "licenses\cudaxceed"
            New-Item -ItemType Directory -Force -Path $dstLic | Out-Null
            Copy-Item -Path (Join-Path $srcLic "*") -Destination $dstLic -Recurse -Force
        }
    } else {
        $dst = Join-Path $InstallDir "vx.exe"
        Move-Item -LiteralPath $tmpFile -Destination $dst -Force
        Write-Host "[CUDAXceed] Installed $dst" -ForegroundColor Green
        $installedCount = 1
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    $parts = @($userPath -split ';' | Where-Object { $_ -and $_.Trim() -ne "" })
    if ($parts -notcontains $InstallDir) {
        $newPath = (@($parts) + @($InstallDir)) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        $env:Path = "$InstallDir;$env:Path"
        Write-Host "[CUDAXceed] Added $InstallDir to user PATH." -ForegroundColor Green
    }

    Write-Host "`n[CUDAXceed] Ready! Open a new terminal or run:" -ForegroundColor Green
    Write-Host "  vx --version"
    Write-Host "  vx serve <model.gguf|model.fitq|dir> --ctx auto"
    Write-Host "  vx dense pull hf:<org>/<repo>:Q4_K_M"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}
