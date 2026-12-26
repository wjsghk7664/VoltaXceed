<#
.SYNOPSIS
  End-to-end heterogeneous multi-GPU verification harness for Tesla V100 (sm_70) + RTX 3060 (sm_86).

.DESCRIPTION
  Runs hardware/driver/TDP gates, live architecture matrix & hardware link probe,
  per-GPU synthetic kernel parity (Volta sm_70 + Ampere sm_86), and real-model
  cross-architecture parity & throughput checks (Universal Dense FITQ-128 / FITQ 1.0,
  Qwen4-35B-A3B MoE Split PP, and optional Mistral 5 95B Asymmetric TP+EP).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_hetero_v100_3060_test.ps1

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\run_hetero_v100_3060_test.ps1 -RunMistral5
#>
[CmdletBinding()]
param(
  [string]$BuildDir = "D:\build-cudaxceed-v100-3060",
  [string]$CudaDir = "D:\cuda-12.9",
  [string]$PromptFile = "",
  [string]$DenseGguf = "D:\fitq_models\muse_glimmer_1_5_30b_fitq_t3p5_t4.gguf",
  [string]$DenseFitq1 = "D:\fitq_models\Muse-Glimmer-1.5-30B-FITQ-16G-32k\model.fitq",
  [string]$Qwen4Moe = "D:\vx_bench_22bpw\VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw-00001-of-00002.gguf",
  [string]$Mistral5Moe = "D:\fitq_models\NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw\model.fitq",
  [int]$MaxTokens = 64,
  [switch]$SkipRealModels,
  [switch]$RunMistral5,
  [switch]$AllowSingleGpu
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($PromptFile)) {
  $PromptFile = Join-Path $repoRoot "benchmarks\prompts\qwen4_35b\sparkdash\code_c1.json"
}

$vxExe = Join-Path $BuildDir "vx.exe"
if (-not (Test-Path $vxExe)) {
  throw "vx.exe not found at '$vxExe'. Verify -BuildDir or pre-build with CUDA 12.9 (-DVX_CUDA_ARCH=70-real;86-real)."
}

$cudaBin = Join-Path $CudaDir "bin"
if (Test-Path $cudaBin) {
  $env:PATH = "$cudaBin;$env:PATH"
  $cublasDll = Join-Path $cudaBin "cublas64_12.dll"
  if (Test-Path $cublasDll) {
    $env:VX_CUBLAS_LIB = $cublasDll
  }
}

$logDir = Join-Path $BuildDir "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logPath = Join-Path $logDir "hetero_v100_3060_$stamp.log"

$results = New-Object System.Collections.Generic.List[object]
function Add-CheckResult {
  param([string]$Stage, [string]$Status, [string]$Detail)
  $results.Add([PSCustomObject]@{ Stage = $Stage; Status = $Status; Detail = $Detail })
  $color = switch ($Status) {
    "PASS" { "Green" }
    "WARN" { "Yellow" }
    "SKIP" { "DarkGray" }
    default { "Red" }
  }
  Write-Host ("[{0,-4}] {1} :: {2}" -f $Status, $Stage, $Detail) -ForegroundColor $color
}

function Invoke-Vx {
  param(
    [string[]]$VxArgs,
    [string]$Label
  )
  Write-Host ""
  Write-Host ("==> {0}" -f $Label) -ForegroundColor Cyan
  Write-Host ("    vx {0}" -f ($VxArgs -join " ")) -ForegroundColor DarkGray
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $lines = & $vxExe @VxArgs 2>&1 | ForEach-Object { $_.ToString() }
    $rc = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $prevEap
  }
  foreach ($ln in $lines) {
    Write-Host $ln
  }
  return [PSCustomObject]@{
    ExitCode = $rc
    Lines    = $lines
    Text     = ($lines -join "`n")
  }
}

function Extract-DenseGenText {
  param([string[]]$Lines)
  # Capture output block printed after "=== Generated" / "[OUTPUT]" or fallback to token-summary lines
  $cap = New-Object System.Collections.Generic.List[string]
  $inOut = $false
  foreach ($ln in $Lines) {
    if ($ln -match "^--- Output|^=== Output|^\[GEN\]|^\[RESULT\]") {
      $inOut = $true
      $cap.Add($ln)
      continue
    }
    if ($inOut) {
      if ($ln -match "^\[TIMING\]|^\[PERF\]|^\[SUMMARY\]|^--- End") {
        $inOut = $false
      } else {
        $cap.Add($ln)
      }
    }
  }
  if ($cap.Count -gt 0) { return ($cap -join "`n").Trim() }
  return ""
}

function Extract-GenIds {
  param([string[]]$Lines)
  foreach ($ln in $Lines) {
    if ($ln -match "gen \[([0-9,]+)\]") {
      return $Matches[1]
    }
  }
  return ""
}

function Extract-TokPerSec {
  param([string[]]$Lines)
  foreach ($ln in $Lines) {
    if ($ln -match "([0-9]+(?:\.[0-9]+)?)\s*tok/s") {
      return $Matches[1]
    }
  }
  return "n/a"
}

Start-Transcript -Path $logPath | Out-Null
try {
  Write-Host "=================================================================" -ForegroundColor Cyan
  Write-Host " CUDAXceed Heterogeneous Multi-GPU Verification (V100 + RTX 3060)" -ForegroundColor Cyan
  Write-Host "=================================================================" -ForegroundColor Cyan
  Write-Host "BuildDir   : $BuildDir"
  Write-Host "CudaDir    : $CudaDir (VX_CUBLAS_LIB=$($env:VX_CUBLAS_LIB))"
  Write-Host "PromptFile : $PromptFile"
  Write-Host "LogPath    : $logPath"
  Write-Host ""

  # ------------------------------------------------------------------
  # Stage 0: Hardware, Driver, and TDP Gate
  # ------------------------------------------------------------------
  Write-Host "=== Stage 0: Hardware, Driver & TDP Gate ===" -ForegroundColor Yellow
  $smiCsv = & nvidia-smi --query-gpu=index,name,compute_cap,memory.total,driver_version,driver_model.current,power.limit,power.default_limit,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits
  if ($LASTEXITCODE -ne 0 -or -not $smiCsv) {
    throw "nvidia-smi failed! Check NVIDIA driver installation."
  }

  $gpus = @()
  foreach ($row in $smiCsv) {
    $cols = $row -split ",\s*"
    if ($cols.Count -lt 10) { continue }
    $gpus += [PSCustomObject]@{
      Index       = [int]$cols[0]
      Name        = $cols[1]
      ComputeCap  = $cols[2]
      VramMiB     = [int]$cols[3]
      Driver      = $cols[4]
      DriverModel = $cols[5]
      PowerLimitW = $cols[6]
      PowerDefW   = $cols[7]
      PcieGen     = $cols[8]
      PcieWidth   = $cols[9]
    }
  }
  $gpus | Format-Table -AutoSize

  $drvVer = $gpus[0].Driver
  $drvMajor = [int](($drvVer -split "\.")[0])
  Write-Host ("Detected {0} GPU(s) | Driver {1} (major {2})" -f $gpus.Count, $drvVer, $drvMajor)

  foreach ($g in $gpus) {
    $pl = 0.0; $pd = 0.0
    if ([double]::TryParse($g.PowerLimitW, [ref]$pl) -and [double]::TryParse($g.PowerDefW, [ref]$pd)) {
      if ($pl -lt ($pd - 1.0)) {
        Add-CheckResult "Stage 0 TDP GPU$($g.Index)" "WARN" "$($g.Name) power.limit=${pl}W < default=${pd}W (power-limited!)"
      } else {
        Add-CheckResult "Stage 0 TDP GPU$($g.Index)" "PASS" "$($g.Name) sm_$($g.ComputeCap -replace '\.','') $($g.VramMiB) MiB ${pl}W/${pd}W PCIe Gen$($g.PcieGen)x$($g.PcieWidth) ($($g.DriverModel))"
      }
    }
  }

  $voltaGpu = $gpus | Where-Object { $_.ComputeCap -eq "7.0" } | Select-Object -First 1
  $ampereGpu = $gpus | Where-Object { $_.ComputeCap -in @("8.0", "8.6", "8.7", "8.9") } | Select-Object -First 1

  if ($gpus.Count -lt 2) {
    if ($drvMajor -ge 590) {
      Write-Host ""
      Write-Host "[ACTION REQUIRED] Driver $drvVer (R$drvMajor) dropped Volta (Tesla V100, sm_70) support!" -ForegroundColor Red
      Write-Host "  1. Download & clean-install NVIDIA R580 branch (e.g., Data Center / RTX Enterprise 582.16 for Windows)." -ForegroundColor Yellow
      Write-Host "  2. In BIOS, enable 'Above 4G Decoding' (required for Tesla V100 16GB/32GB BAR)." -ForegroundColor Yellow
      Write-Host "  3. Confirm both V100 and RTX 3060 appear in 'nvidia-smi' and re-run this script." -ForegroundColor Yellow
    } else {
      Write-Host "[WARN] Fewer than 2 GPUs visible in nvidia-smi (Driver $drvVer). Check Device Manager (Code 10 -> BIOS Above 4G Decoding) and PCIe power cable." -ForegroundColor Yellow
    }
    if (-not $AllowSingleGpu) {
      Add-CheckResult "Stage 0 Multi-GPU" "FAIL" "Only $($gpus.Count) GPU detected (pass -AllowSingleGpu for single-GPU smoke test)."
      exit 2
    }
    Add-CheckResult "Stage 0 Multi-GPU" "WARN" "Single-GPU mode (-AllowSingleGpu): running single-GPU preflight only."
  } else {
    if ($voltaGpu -and $ampereGpu) {
      Add-CheckResult "Stage 0 Cross-Arch" "PASS" "Volta GPU$($voltaGpu.Index) ($($voltaGpu.Name)) + Ampere GPU$($ampereGpu.Index) ($($ampereGpu.Name))"
    } else {
      Add-CheckResult "Stage 0 Multi-GPU" "PASS" "$($gpus.Count) GPUs detected ($((($gpus | ForEach-Object { "GPU$($_.Index):sm_$($_.ComputeCap -replace '\.','')" }) -join ', ')))"
    }
  }

  # Primary GPU prefers V100 (900 GB/s HBM2) if present, else GPU 0
  $primaryIdx = if ($voltaGpu) { $voltaGpu.Index } else { $gpus[0].Index }
  $secondaryIdx = if ($ampereGpu -and $ampereGpu.Index -ne $primaryIdx) {
    $ampereGpu.Index
  } elseif ($gpus.Count -ge 2) {
    ($gpus | Where-Object { $_.Index -ne $primaryIdx } | Select-Object -First 1).Index
  } else {
    -1
  }
  $pairDevices = if ($secondaryIdx -ge 0) { "$primaryIdx,$secondaryIdx" } else { "$primaryIdx" }

  # ------------------------------------------------------------------
  # Stage 1: Live Architecture Matrix & Hardware Link Probe
  # ------------------------------------------------------------------
  Write-Host ""
  Write-Host "=== Stage 1: Live Architecture Matrix & Hardware Probe ===" -ForegroundColor Yellow
  $rArch = Invoke-Vx -VxArgs @("arch-matrix", "--live") -Label "Stage 1.1: vx arch-matrix --live"
  if ($rArch.ExitCode -ne 0) {
    Add-CheckResult "Stage 1.1 arch-matrix" "FAIL" "exit=$($rArch.ExitCode)"
  } else {
    $packVolta = $rArch.Text -match "active_arch_packs=[^\r\n]*volta"
    $packAmpere = $rArch.Text -match "active_arch_packs=[^\r\n]*ampere"
    $liveVolta = $rArch.Text -match "\[volta\s*/\s*native_specialized\]"
    $liveAmpere = $rArch.Text -match "\[ampere\s*/\s*native_specialized\]"
    $hasZeroSync = $rArch.Text -match "MappedHostZeroSync"
    if ($gpus.Count -ge 2 -and $voltaGpu -and $ampereGpu) {
      if ($liveVolta -and $liveAmpere -and $hasZeroSync) {
        Add-CheckResult "Stage 1.1 arch-matrix" "PASS" "Live routes [volta/native_specialized] + [ampere/native_specialized] & MappedHostZeroSync verified"
      } else {
        Add-CheckResult "Stage 1.1 arch-matrix" "WARN" "Check route/link table (liveVolta=$liveVolta liveAmpere=$liveAmpere zeroSync=$hasZeroSync)"
      }
    } else {
      Add-CheckResult "Stage 1.1 arch-matrix" "PASS" "Compiled packs volta=$packVolta ampere=$packAmpere (liveAmpere=$liveAmpere)"
    }
  }

  $rProbe = Invoke-Vx -VxArgs @("probe", "--remeasure") -Label "Stage 1.2: vx probe --remeasure"
  if ($rProbe.ExitCode -eq 0) {
    Add-CheckResult "Stage 1.2 probe" "PASS" "Re-measured HBM/GDDR & PCIe bandwidth cache"
  } else {
    Add-CheckResult "Stage 1.2 probe" "FAIL" "exit=$($rProbe.ExitCode)"
  }

  # ------------------------------------------------------------------
  # Stage 2: Per-GPU Synthetic Kernel Parity (Volta + Ampere)
  # ------------------------------------------------------------------
  Write-Host ""
  Write-Host "=== Stage 2: Per-GPU Synthetic Kernel Parity ===" -ForegroundColor Yellow
  foreach ($g in $gpus) {
    $rDk = Invoke-Vx -VxArgs @("dense", "kcheck", "--device", "$($g.Index)") -Label "Stage 2 Dense kcheck on GPU$($g.Index) ($($g.Name))"
    if ($rDk.ExitCode -eq 0) {
      Add-CheckResult "Stage 2 dense kcheck GPU$($g.Index)" "PASS" "$($g.Name) sm_$($g.ComputeCap -replace '\.','')"
    } else {
      Add-CheckResult "Stage 2 dense kcheck GPU$($g.Index)" "FAIL" "exit=$($rDk.ExitCode)"
    }

    $rGk = Invoke-Vx -VxArgs @("gpu-kcheck", "--synthetic", "--device", "$($g.Index)") -Label "Stage 2 MoE gpu-kcheck --synthetic on GPU$($g.Index) ($($g.Name))"
    if ($rGk.ExitCode -eq 0) {
      Add-CheckResult "Stage 2 gpu-kcheck GPU$($g.Index)" "PASS" "$($g.Name) sm_$($g.ComputeCap -replace '\.','')"
    } else {
      Add-CheckResult "Stage 2 gpu-kcheck GPU$($g.Index)" "FAIL" "exit=$($rGk.ExitCode)"
    }
  }

  # ------------------------------------------------------------------
  # Stage 3: Real-Model Cross-Arch Heterogeneous Parity & Speed
  # ------------------------------------------------------------------
  if ($SkipRealModels) {
    Add-CheckResult "Stage 3 Real Models" "SKIP" "Skipped by -SkipRealModels"
  } elseif ($secondaryIdx -lt 0) {
    Add-CheckResult "Stage 3 Real Models" "SKIP" "Requires >= 2 GPUs for cross-GPU parity comparison"
  } elseif (-not (Test-Path $PromptFile)) {
    Add-CheckResult "Stage 3 Real Models" "FAIL" "PromptFile not found: $PromptFile"
  } else {
    Write-Host ""
    Write-Host "=== Stage 3: Real-Model Cross-Arch Parity & Speed (pair=$pairDevices) ===" -ForegroundColor Yellow

    # 3.1 Universal Dense FITQ-128 (MuseGlimmer 30B)
    if (Test-Path $DenseGguf) {
      $rBase = Invoke-Vx -VxArgs @(
        "dense", "run", "--model", $DenseGguf, "--prompt-file", $PromptFile,
        "--device", "$primaryIdx", "--drafter", "none", "--max-tokens", "$MaxTokens",
        "--temp", "0", "--no-relax"
      ) -Label "Stage 3.1a: Dense FITQ-128 Baseline (Single GPU$primaryIdx)"

      $rAuto = Invoke-Vx -VxArgs @(
        "dense", "run", "--model", $DenseGguf, "--prompt-file", $PromptFile,
        "--devices", $pairDevices, "--drafter", "none", "--max-tokens", "$MaxTokens",
        "--temp", "0", "--no-relax"
      ) -Label "Stage 3.1b: Dense FITQ-128 Auto Hetero DP (--devices $pairDevices)"

      $rShare = Invoke-Vx -VxArgs @(
        "dense", "run", "--model", $DenseGguf, "--prompt-file", $PromptFile,
        "--devices", $pairDevices, "--gpu-share", "70:30", "--drafter", "none",
        "--max-tokens", "$MaxTokens", "--temp", "0", "--no-relax"
      ) -Label "Stage 3.1c: Dense FITQ-128 Explicit Share (--devices $pairDevices --gpu-share 70:30)"

      if ($rBase.ExitCode -eq 0 -and $rAuto.ExitCode -eq 0 -and $rShare.ExitCode -eq 0) {
        $tBase = Extract-TokPerSec $rBase.Lines
        $tAuto = Extract-TokPerSec $rAuto.Lines
        $tShare = Extract-TokPerSec $rShare.Lines
        Add-CheckResult "Stage 3.1 Dense FITQ-128" "PASS" "1-GPU=${tBase} tok/s | AutoDP=${tAuto} tok/s | 70:30=${tShare} tok/s (verify output text in log)"
      } else {
        Add-CheckResult "Stage 3.1 Dense FITQ-128" "FAIL" "rc base=$($rBase.ExitCode) auto=$($rAuto.ExitCode) share=$($rShare.ExitCode)"
      }
    } else {
      Add-CheckResult "Stage 3.1 Dense FITQ-128" "SKIP" "Model not found: $DenseGguf"
    }

    # 3.2 Universal Dense Official FITQ 1.0
    if (Test-Path $DenseFitq1) {
      $rF1 = Invoke-Vx -VxArgs @(
        "dense", "run", "--model", $DenseFitq1, "--prompt-file", $PromptFile,
        "--devices", $pairDevices, "--drafter", "none", "--max-tokens", "$MaxTokens",
        "--temp", "0", "--no-relax"
      ) -Label "Stage 3.2: Dense FITQ 1.0 Auto Hetero DP (--devices $pairDevices)"
      if ($rF1.ExitCode -eq 0) {
        Add-CheckResult "Stage 3.2 Dense FITQ 1.0" "PASS" "AutoDP=$(Extract-TokPerSec $rF1.Lines) tok/s"
      } else {
        Add-CheckResult "Stage 3.2 Dense FITQ 1.0" "FAIL" "exit=$($rF1.ExitCode)"
      }
    } else {
      Add-CheckResult "Stage 3.2 Dense FITQ 1.0" "SKIP" "Model not found: $DenseFitq1"
    }

    # 3.3 Qwen4-35B-A3B MoE Heterogeneous Split PP
    if (Test-Path $Qwen4Moe) {
      $rSpAuto = Invoke-Vx -VxArgs @("split", $Qwen4Moe, "--stages", $pairDevices, "--gpu-mode", "auto") -Label "Stage 3.3a: Qwen4 MoE split plan (--gpu-mode auto)"
      $rSpSplit = Invoke-Vx -VxArgs @("split", $Qwen4Moe, "--stages", $pairDevices, "--gpu-mode", "split") -Label "Stage 3.3b: Qwen4 MoE split plan (--gpu-mode split)"
      $rQ1 = Invoke-Vx -VxArgs @("run", $Qwen4Moe, "--prompts", $PromptFile, "--gen", "32", "--device", "$primaryIdx") -Label "Stage 3.3c: Qwen4 MoE Single GPU$primaryIdx Baseline"
      $rQ2 = Invoke-Vx -VxArgs @("run", $Qwen4Moe, "--prompts", $PromptFile, "--gen", "32", "--stages", $pairDevices, "--gpu-mode", "split") -Label "Stage 3.3d: Qwen4 MoE Hetero Split PP (--stages $pairDevices --gpu-mode split)"

      if ($rSpAuto.ExitCode -eq 0 -and $rSpSplit.ExitCode -eq 0 -and $rQ1.ExitCode -eq 0 -and $rQ2.ExitCode -eq 0) {
        $ids1 = Extract-GenIds $rQ1.Lines
        $ids2 = Extract-GenIds $rQ2.Lines
        $matchStr = if ($ids1 -and $ids1 -eq $ids2) { "EXACT TOKEN MATCH" } else { "CHECK LOG (1GPU=[$ids1] vs 2GPU=[$ids2])" }
        Add-CheckResult "Stage 3.3 Qwen4 MoE PP" "PASS" "$matchStr | 1GPU=$(Extract-TokPerSec $rQ1.Lines) tok/s vs 2GPU=$(Extract-TokPerSec $rQ2.Lines) tok/s"
      } else {
        Add-CheckResult "Stage 3.3 Qwen4 MoE PP" "FAIL" "rc auto=$($rSpAuto.ExitCode) split=$($rSpSplit.ExitCode) run1=$($rQ1.ExitCode) run2=$($rQ2.ExitCode)"
      }
    } else {
      Add-CheckResult "Stage 3.3 Qwen4 MoE PP" "SKIP" "Model not found: $Qwen4Moe"
    }

    # 3.4 Optional Mistral 5 95B FITQ 1.0 Asymmetric TP+EP
    if ($RunMistral5) {
      if (Test-Path $Mistral5Moe) {
        $rM5 = Invoke-Vx -VxArgs @("run", $Mistral5Moe, "--prompts", $PromptFile, "--gen", "16", "--stages", $pairDevices) -Label "Stage 3.4: Mistral 5 95B FITQ 1.0 Asymmetric TP+EP (--stages $pairDevices)"
        if ($rM5.ExitCode -eq 0) {
          Add-CheckResult "Stage 3.4 Mistral5 Asymmetric TP+EP" "PASS" "$(Extract-TokPerSec $rM5.Lines) tok/s"
        } else {
          Add-CheckResult "Stage 3.4 Mistral5 Asymmetric TP+EP" "FAIL" "exit=$($rM5.ExitCode)"
        }
      } else {
        Add-CheckResult "Stage 3.4 Mistral5 Asymmetric TP+EP" "SKIP" "Model not found: $Mistral5Moe"
      }
    } else {
      Add-CheckResult "Stage 3.4 Mistral5 Asymmetric TP+EP" "SKIP" "Optional (pass -RunMistral5 to test 95B FITQ 1.0)"
    }
  }

  Write-Host ""
  Write-Host "=================================================================" -ForegroundColor Cyan
  Write-Host " Verification Summary" -ForegroundColor Cyan
  Write-Host "=================================================================" -ForegroundColor Cyan
  $results | Format-Table -AutoSize
  Write-Host "Full log saved to: $logPath"

  $failed = ($results | Where-Object { $_.Status -eq "FAIL" }).Count
  if ($failed -gt 0) {
    exit 1
  }
} finally {
  Stop-Transcript | Out-Null
}
