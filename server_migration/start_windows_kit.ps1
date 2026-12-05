# Native Windows entrypoint for frozen Phase 2 payload. No auto-authorization.
param(
    [ValidateSet("verify","plan","smoke","stage0","run","final","export","campaign")]
    [string]$Mode = "plan",
    [string]$Python = "python",
    [string]$Destination = (Join-Path $PSScriptRoot "work"),
    [string]$Stage0Receipt = "",
    [string]$HpoApproval = "",
    [string]$FinalApproval = "",
    [ValidateSet("local","cloud")]
    [string]$ExecutionTarget = "local",
    [string]$BudgetConfig = "",
    [double]$Stage0MaxMinutes = 0,
    [int]$Stage0Steps = 128,
    [string]$Campaign = "",
    [string]$Output = ""
)
$ErrorActionPreference = "Stop"
if ($Mode -in @("run","final","campaign","stage0")) { throw "BLOCKED: current 380-epoch paired plan is deferred." }
function Invoke-Python([string[]]$Arguments) {
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE): $($Arguments -join ' ')" }
}
function Evidence([string]$Path,[string]$Name) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw "BLOCKED: missing $Name" }
    $f=Get-Item -LiteralPath $Path
    if ($f.Length -eq 0) { throw "BLOCKED: empty $Name" }
    return $f.FullName
}
# Resolve evidence paths before changing directory.
if ($Mode -eq "campaign") { $Campaign=Evidence $Campaign "owner campaign approval" }
if ($Mode -in @("run","final")) {
    $Stage0Receipt=Evidence $Stage0Receipt "Stage0 receipt"
    if ($ExecutionTarget -eq "cloud") { $BudgetConfig=Evidence $BudgetConfig "owner cloud budget config" }
    elseif ($BudgetConfig) { throw "BLOCKED: local execution does not use a cloud rental budget." }
    if ($Mode -eq "run") { $HpoApproval=Evidence $HpoApproval "owner HPO approval" }
    else { $FinalApproval=Evidence $FinalApproval "owner final approval" }
}
if ($Mode -eq "stage0" -and ($Stage0MaxMinutes -le 0 -or $Stage0MaxMinutes -gt 360 -or [double]::IsNaN($Stage0MaxMinutes))) {
    throw "BLOCKED: supply an explicitly approved -Stage0MaxMinutes (0..360)."
}
$Destination=[IO.Path]::GetFullPath($Destination)
if ($Output) { $Output=[IO.Path]::GetFullPath($Output) }
$Python=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
Invoke-Python -Arguments @("-c","import sys; assert sys.version_info >= (3,10), 'Python >=3.10 required'")
$prep=@((Join-Path $PSScriptRoot "prepare_windows.py"),"--dest",$Destination)
if ($Mode -eq "verify") { Invoke-Python -Arguments ($prep+@("--verify-only")); exit 0 }
Invoke-Python -Arguments $prep
$root=Join-Path $Destination "AI4science"
Push-Location $root
$oldPythonPath=$env:PYTHONPATH
try {
    # Use frozen package source without changing the user's installed environment.
    $env:PYTHONPATH=(Join-Path $root "xrd_robustness\src")
    if ($oldPythonPath) { $env:PYTHONPATH += [IO.Path]::PathSeparator + $oldPythonPath }
    Invoke-Python -Arguments @("server_migration/verify_payload.py","--root",".","--check-records")
    Invoke-Python -Arguments @("server_migration/verify_peak_cache.py","--root",".","--fast")
    if ($Mode -eq "plan") {
        Invoke-Python -Arguments @("server_migration/one_click_v11.py","--mode","plan")
        Write-Host "PLAN PASS. No formal training."
        exit 0
    }
    if ($Mode -eq "export") {
        if (-not $Output) { $Output=Join-Path $Destination "hpo_handoff.zip" }
        Invoke-Python -Arguments @("server_migration/hpo_handoff.py","export","--root",$root,"--archive",$Output)
        exit 0
    }
    Invoke-Python -Arguments @("-c","import torch,optuna,pymatgen,numpy,scipy,spglib,pytest,yaml; assert torch.cuda.is_available(), 'CUDA PyTorch required'; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))")
    if ($Mode -eq "campaign") {
        if (-not $Output) { $Output=Join-Path $Destination "phase2_results.zip" }
        Invoke-Python -Arguments @("server_migration/phase2_campaign.py","--campaign",$Campaign,"--output",$Output)
        exit 0
    }
    if ($Mode -eq "stage0") {
        if (-not $Output) { $Output=Join-Path $Destination ("stage0_"+(Get-Date -Format "yyyyMMdd_HHmmss")) }
        $minutes=$Stage0MaxMinutes.ToString([Globalization.CultureInfo]::InvariantCulture)
        Invoke-Python -Arguments @("server_migration/phase2_stage0.py","--output",$Output,"--max-minutes",$minutes,"--steps",[string]$Stage0Steps)
        Write-Host "Stage 0 completed. Review evidence before any formal execution."
        exit 0
    }
    Invoke-Python -Arguments @("server_migration/one_click_v11.py","--mode","smoke")
    Invoke-Python -Arguments @("server_migration/smoke_prefetch.py","--workers","12","--batch-size","8")
    if ($Mode -eq "smoke") { Write-Host "Bounded smoke complete; NOT Stage 0."; exit 0 }
    $argsForRunner=@("server_migration/one_click_v11.py","--mode",$Mode,"--stage0-receipt",$Stage0Receipt,"--execution-target",$ExecutionTarget)
    if ($ExecutionTarget -eq "cloud") { $argsForRunner+=@("--cloud-budget-config",$BudgetConfig) }
    if ($Mode -eq "run") {
        $argsForRunner+=@("--hpo-approval",$HpoApproval)
        $result="final_recommendation.json"
    } else {
        $argsForRunner+=@("--final-approval",$FinalApproval)
        $result="final_training_summary.json"
    }
    Invoke-Python -Arguments $argsForRunner
    if (-not (Test-Path (Join-Path $root "server_runs\v11_a0_js_optuna\$result"))) {
        throw "INCOMPLETE: resume using identical command and verified approvals."
    }
    Write-Host "$Mode completed; held-out scoring not launched."
} finally {
    $env:PYTHONPATH=$oldPythonPath
    Pop-Location
}
