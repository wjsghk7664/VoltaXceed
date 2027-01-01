<#
.SYNOPSIS
    VoltaXceed (`vx`) One-Line Windows Installer
.EXAMPLE
    irm https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.ps1 | iex
    & ([scriptblock]::Create((irm https://raw.githubusercontent.com/wjsghk7664/VoltaXceed/main/scripts/install.ps1))) -Arch sm80-sm86
#>
param(
    [string]$Version = "latest",
    [string]$InstallDir = "$env:LOCALAPPDATA\VoltaXceed\bin",
    [string]$Repo = "wjsghk7664/VoltaXceed",
    [string]$Brand = "VoltaXceed",
    [string]$AssetPrefix = "voltaxceed",
    [string]$PrimaryBin = "vx.exe",
    [string]$Arch = "",
    [switch]$HostOnly
)

$ErrorActionPreference = "Stop"
$UserAgent = "CUDAXceed-Installer/1.2.4"

function Resolve-LatestTag([string]$RepoSlug) {
    # Prefer HTTP redirect on /releases/latest to avoid unauthenticated 60 req/hr GitHub API limits.
    try {
        $req = [System.Net.HttpWebRequest]::Create("https://github.com/$RepoSlug/releases/latest")
        $req.Method = "HEAD"
        $req.AllowAutoRedirect = $false
        $req.UserAgent = $UserAgent
        $resp = $req.GetResponse()
        try {
            $loc = $resp.Headers["Location"]
            if ($loc -and $loc -match '/releases/tag/([^/?#]+)') {
                return $Matches[1]
            }
        } finally {
            $resp.Close()
        }
    } catch [System.Net.WebException] {
        if ($_.Exception.Response) {
            try {
                $loc = $_.Exception.Response.Headers["Location"]
                if ($loc -and $loc -match '/releases/tag/([^/?#]+)') {
                    return $Matches[1]
                }
            } finally {
                $_.Exception.Response.Close()
            }
        }
    } catch {
        # Fall through to GitHub REST API fallback.
    }

    $apiUrl = "https://api.github.com/repos/$RepoSlug/releases/latest"
    $release = Invoke-RestMethod -Uri $apiUrl -Headers @{ "User-Agent" = $UserAgent } -UseBasicParsing
    return [string]$release.tag_name
}

function Detect-GpuComputeCap {
    $candidates = @()
    $cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
    if ($env:SystemRoot) { $candidates += (Join-Path $env:SystemRoot "System32\nvidia-smi.exe") }
    if ($env:ProgramFiles) { $candidates += (Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe") }

    foreach ($exe in $candidates) {
        if (-not $exe -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) { continue }
        try {
            $out = & $exe --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1
            if ($out -and $out.Trim() -match '^(\d+)\.(\d+)$') {
                return ([int]$Matches[1] * 10 + [int]$Matches[2])
            }
        } catch {
            continue
        }
    }
    return $null
}

$tag = $Version
if ($tag -eq "latest") {
    Write-Host "[$Brand] Resolving latest release tag from $Repo..." -ForegroundColor Cyan
    $tag = Resolve-LatestTag $Repo
    if (-not $tag) {
        Write-Error "[$Brand] Failed to resolve latest release tag from https://github.com/$Repo/releases"
        exit 1
    }
}

$baseUrl = "https://github.com/$Repo/releases/download/$tag"
$shaUrl = "$baseUrl/SHA256SUMS.txt"

Write-Host "[$Brand] Fetching release manifest ($tag)..." -ForegroundColor Cyan
$shaText = $null
try {
    $shaResp = Invoke-WebRequest -Uri $shaUrl -Headers @{ "User-Agent" = $UserAgent } -UseBasicParsing
    $shaText = [string]$shaResp.Content
} catch {
    Write-Error "[$Brand] Failed downloading SHA256SUMS.txt from $shaUrl; refusing unverified install."
    exit 1
}

$shaMap = @{}
$assetNames = New-Object System.Collections.Generic.List[string]
foreach ($line in ($shaText -split "`r?`n")) {
    $t = $line.Trim()
    if ($t -match '^([0-9a-fA-F]{64})\s+\*?\.?/?(.+)$') {
        $fname = $Matches[2].Trim()
        $shaMap[$fname.ToLowerInvariant()] = $Matches[1].ToLowerInvariant()
        $assetNames.Add($fname)
    }
}

$winAssets = @($assetNames | Where-Object { $_ -match '(?i)(windows|win64).*\.(zip|exe)$' })
if ($winAssets.Count -eq 0) {
    Write-Host "[$Brand] Release '$tag' has no prebuilt Windows archive in SHA256SUMS.txt." -ForegroundColor Yellow
    Write-Host "[$Brand] Check https://github.com/$Repo/releases or build from source on Windows:" -ForegroundColor Yellow
    Write-Host "  git clone https://github.com/$Repo.git"
    Write-Host "  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_CUDA=ON"
    Write-Host "  cmake --build build"
    exit 1
}

$chosenName = $null
if ($HostOnly) {
    $chosenName = $winAssets | Where-Object { $_ -match '(?i)-host\.(zip|exe)$' } | Select-Object -First 1
    if (-not $chosenName) {
        $chosenName = $winAssets | Where-Object { $_ -match '(?i)host' } | Select-Object -First 1
    }
} else {
    $cudaWin = @($winAssets | Where-Object { $_ -match '(?i)cuda' })
    if (-not [string]::IsNullOrWhiteSpace($Arch)) {
        $archTrim = $Arch.Trim()
        $esc = [regex]::Escape($archTrim)
        $chosenName = $cudaWin | Where-Object { $_ -match "(?i)-$esc\.(zip|exe)$" } | Select-Object -First 1
        if (-not $chosenName) {
            $chosenName = $cudaWin | Where-Object { $_ -match "(?i)$esc" } | Select-Object -First 1
        }
        if (-not $chosenName -and $archTrim -match '(?i)^sm(70|75|80|86|89|90a?|120a?)(-sm(75|86|90a?|120a?))?$') {
            $chosenName = $cudaWin | Where-Object { $_ -match '(?i)(allarch|all-arch)\.(zip|exe)$' } | Select-Object -First 1
        }
        if (-not $chosenName) {
            Write-Host "[$Brand] No Windows CUDA archive matched -Arch '$archTrim' in release '$tag'." -ForegroundColor Red
            Write-Host "[$Brand] Available Windows assets in SHA256SUMS.txt:" -ForegroundColor Yellow
            foreach ($a in $winAssets) { Write-Host "  $a" }
            exit 1
        }
    } elseif ($cudaWin.Count -eq 1) {
        $chosenName = $cudaWin[0]
    } elseif ($cudaWin.Count -gt 1) {
        $cc = Detect-GpuComputeCap
        if ($null -ne $cc) {
            if ($cc -ge 100) {
                $bucket = "sm120a"
                $legacyBucket = "sm89-sm120a"
            } elseif ($cc -ge 89) {
                $bucket = "sm89-sm90a"
                $legacyBucket = "sm89-sm120a"
            } elseif ($cc -ge 80) {
                $bucket = "sm80-sm86"
                $legacyBucket = "sm70-sm86"
            } else {
                $bucket = "sm70-sm75"
                $legacyBucket = "sm70-sm86"
            }
            Write-Host "[$Brand] Detected GPU compute capability sm_$cc (preferred pack: $bucket)." -ForegroundColor Cyan
            $chosenName = $cudaWin | Where-Object { $_ -match "(?i)-$([regex]::Escape($bucket))\.(zip|exe)$" } | Select-Object -First 1
            if (-not $chosenName) {
                $chosenName = $cudaWin | Where-Object { $_ -match "(?i)$([regex]::Escape($bucket))" } | Select-Object -First 1
            }
            if (-not $chosenName) {
                $chosenName = $cudaWin | Where-Object { $_ -match "(?i)sm$cc" } | Select-Object -First 1
            }
            if (-not $chosenName) {
                $chosenName = $cudaWin | Where-Object { $_ -match "(?i)$([regex]::Escape($legacyBucket))" } | Select-Object -First 1
            }
        } else {
            $chosenName = $cudaWin | Where-Object { $_ -match '(?i)sm89-sm90a' } | Select-Object -First 1
            if (-not $chosenName) {
                $chosenName = $cudaWin | Where-Object { $_ -match '(?i)sm80-sm86' } | Select-Object -First 1
            }
            if ($chosenName) {
                Write-Host "[$Brand] Note: nvidia-smi not found; selected $chosenName (override with -Arch sm70-sm75|sm80-sm86|sm89-sm90a|sm120a or -HostOnly)." -ForegroundColor Yellow
            }
        }
        if (-not $chosenName) { $chosenName = $cudaWin[0] }
    } else {
        $chosenName = $winAssets[0]
    }
}

if (-not $chosenName) {
    Write-Host "[$Brand] Could not match a Windows release asset for tag '$tag' (Arch='$Arch', HostOnly=$HostOnly)." -ForegroundColor Red
    Write-Host "[$Brand] Available Windows assets in SHA256SUMS.txt:" -ForegroundColor Yellow
    foreach ($a in $winAssets) { Write-Host "  $a" }
    exit 1
}

$expected = $shaMap[$chosenName.ToLowerInvariant()]
if (-not $expected) {
    Write-Error "[$Brand] Checksum entry for '$chosenName' not found in SHA256SUMS.txt."
    exit 1
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$tmpDir = Join-Path $env:TEMP ("$AssetPrefix-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    $tmpFile = Join-Path $tmpDir $chosenName
    $downloadUrl = "$baseUrl/$chosenName"
    Write-Host "[$Brand] Downloading $chosenName ($tag)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $downloadUrl -Headers @{ "User-Agent" = $UserAgent } -OutFile $tmpFile -UseBasicParsing

    Write-Host "[$Brand] Verifying SHA-256 via SHA256SUMS.txt..." -ForegroundColor Cyan
    $got = (Get-FileHash -Path $tmpFile -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $expected) {
        throw "SHA-256 mismatch for $chosenName! expected=$expected got=$got"
    }
    Write-Host "[$Brand] SHA-256 verified ($got)." -ForegroundColor Green

    $installedCount = 0
    if ($chosenName -match '(?i)\.zip$') {
        $extractDir = Join-Path $tmpDir "extract"
        Expand-Archive -Path $tmpFile -DestinationPath $extractDir -Force
        $primaryFile = Get-ChildItem -Path $extractDir -Recurse -File | Where-Object {
            $_.Name -ieq $PrimaryBin -or $_.Name -ieq "vx.exe"
        } | Select-Object -First 1
        if (-not $primaryFile) {
            throw "Archive '$chosenName' did not contain $PrimaryBin or vx.exe."
        }
        $binSrcDir = $primaryFile.Directory.FullName
        $pkgRoot = if ((Split-Path -Leaf $binSrcDir) -ieq "bin") { Split-Path -Parent $binSrcDir } else { $binSrcDir }

        $knownBins = @(
            "vx.exe", "vx-serve.exe", "vx-spec.exe", "vx-tier.exe", "vx-prefill.exe",
            "vxd.exe", "txd.exe", "axd.exe", "adx.exe", "hxd.exe", "bxd.exe"
        )
        foreach ($binName in $knownBins) {
            $cand = Join-Path $binSrcDir $binName
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                $dst = Join-Path $InstallDir $binName
                Copy-Item -LiteralPath $cand -Destination $dst -Force
                Write-Host "[$Brand] Installed $dst" -ForegroundColor Green
                $installedCount++
            }
        }
        if ($installedCount -eq 0) {
            throw "Archive '$chosenName' did not install any binaries."
        }

        # Copy companion DLLs (fitq_encoder.dll, vtq_encoder.dll, etc.) alongside executables.
        foreach ($dllDir in @($binSrcDir, (Join-Path $pkgRoot "lib"))) {
            if (Test-Path -LiteralPath $dllDir -PathType Container) {
                Get-ChildItem -Path $dllDir -File -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
                    $dstDll = Join-Path $InstallDir $_.Name
                    Copy-Item -LiteralPath $_.FullName -Destination $dstDll -Force
                    Write-Host "[$Brand] Installed $dstDll" -ForegroundColor Green
                }
            }
        }

        # Preserve relative CMake install layout: <prefix>\bin\* + <prefix>\share\<slug>\* + <prefix>\share\licenses\*
        $installLeaf = Split-Path -Leaf ($InstallDir.TrimEnd('\', '/'))
        $shareDir = if ($installLeaf -ieq "bin") {
            Join-Path (Split-Path -Parent ($InstallDir.TrimEnd('\', '/'))) "share"
        } else {
            Join-Path $InstallDir "share"
        }
        $srcShare = Join-Path $pkgRoot "share"
        if (Test-Path -LiteralPath $srcShare -PathType Container) {
            Get-ChildItem -Path $srcShare -Directory | ForEach-Object {
                $dstSub = Join-Path $shareDir $_.Name
                New-Item -ItemType Directory -Force -Path $dstSub | Out-Null
                Copy-Item -Path (Join-Path $_.FullName "*") -Destination $dstSub -Recurse -Force
                if ($_.Name -ine "licenses") {
                    $srcScripts = Join-Path $_.FullName "scripts"
                    if ($installLeaf -ine "bin" -and (Test-Path -LiteralPath $srcScripts -PathType Container)) {
                        $dstScripts = Join-Path $InstallDir "scripts"
                        New-Item -ItemType Directory -Force -Path $dstScripts | Out-Null
                        Copy-Item -Path (Join-Path $srcScripts "*") -Destination $dstScripts -Recurse -Force
                    }
                    Write-Host "[$Brand] Installed companion assets/scripts into $dstSub" -ForegroundColor Green
                }
            }
        }
    } else {
        $dst = Join-Path $InstallDir $PrimaryBin
        Move-Item -LiteralPath $tmpFile -Destination $dst -Force
        Write-Host "[$Brand] Installed $dst" -ForegroundColor Green
        $installedCount = 1
    }

    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $userPath) { $userPath = "" }
    $parts = @($userPath -split ';' | Where-Object { $_ -and $_.Trim() -ne "" })
    if ($parts -notcontains $InstallDir) {
        $newPath = (@($parts) + @($InstallDir)) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        $env:Path = "$InstallDir;$env:Path"
        Write-Host "[$Brand] Added $InstallDir to user PATH." -ForegroundColor Green
    }

    $cmdBase = [System.IO.Path]::GetFileNameWithoutExtension($PrimaryBin)
    Write-Host "`n[$Brand] Ready! Open a new terminal or run:" -ForegroundColor Green
    Write-Host "  $cmdBase --version"
    Write-Host "  $cmdBase serve <model.gguf|model.fitq|dir> --ctx auto"
    Write-Host "  $cmdBase pull --list"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}
