<#
.SYNOPSIS
    Reproduce all Version 2 PUMA-560 RL benchmarks, evaluations, plots, and tests.
.DESCRIPTION
    Executes the documented training budgets, seeds, independent evaluations
    (seeds 10000..10099), 7-suite generalisation benchmarks, visualisations, and
    pytest verification using configs/v2_config.json.

    Computational cost (CPU, 10-core laptop with --torch-threads 1):
    - Verification + demos + plots: ~30 seconds
    - Full 3-seed V2 PPO (350k x 3) + V2 SAC (100k x 3): ~3.5 hours sequential
    - Obstacle experiments (150k PPO x 2, 60k SAC x 2): ~1.5 hours sequential
    - Generalisation benchmarks (700 episodes x 2): ~8 minutes
.PARAMETER Force
    Allow replacing existing Version 2 benchmark CSVs, plots, and V2 model checkpoints.
    Version 1 results, source code, and configs are never deleted or overwritten.
.PARAMETER VerifyOnly
    Run only checkpoint-free verification (compileall, ruff, pytest, dynamics demo, plots).
#>

[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment not found at '$Py'. Create it first via: py -3.11 -m venv .venv"
}

function Invoke-Python {
    <#
    .SYNOPSIS
        Execute the selected Python interpreter, forward all arguments, and fail immediately on non-zero exit code.
    #>
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Arguments
    )
    $cmdDisplay = "$Py " + ($Arguments -join " ")
    & $Py @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code ${LASTEXITCODE}: $cmdDisplay"
    }
}

Write-Host "=== 1. Automated Verification Suite ===" -ForegroundColor Cyan
Invoke-Python -m compileall -q src scripts tests
Invoke-Python -m ruff check src tests scripts
Invoke-Python -m pytest -v
Invoke-Python scripts/v2_dynamics_demo.py

if ($VerifyOnly) {
    Invoke-Python scripts/v2_plot_results.py
    Write-Host "VerifyOnly completed successfully." -ForegroundColor Green
    exit 0
}

# Overwrite protection for V2 benchmark outputs (preserves V1 results, src/, configs/)
$ExpectedV2Outputs = @(
    "results/v2/v2_eval_ppo_seed7.csv",
    "results/v2/v2_eval_ppo_seed42.csv",
    "results/v2/v2_eval_ppo_seed123.csv",
    "results/v2/v2_eval_sac_seed7.csv",
    "results/v2/v2_eval_sac_seed42.csv",
    "results/v2/v2_eval_sac_seed123.csv",
    "results/v2/v2_obs_eval_ppo_seed7.csv",
    "results/v2/v2_obs_eval_ppo_seed42.csv",
    "results/v2/v2_obs_eval_sac_seed7.csv",
    "results/v2/v2_obs_eval_sac_seed42.csv",
    "results/v2/v2_generalisation_ppo.csv",
    "results/v2/v2_generalisation_sac.csv"
)

$ExistingOutputs = $ExpectedV2Outputs | Where-Object { Test-Path $_ }
if ($ExistingOutputs.Count -gt 0 -and -not $Force) {
    Write-Warning "Existing Version 2 benchmark files detected ($($ExistingOutputs.Count) files). Stopping safely without overwriting:"
    foreach ($file in $ExistingOutputs) {
        Write-Host "  - $file" -ForegroundColor Yellow
    }
    Write-Host "Re-run with -Force to replace V2 benchmark outputs (V1 results, src/, and configs/ are always preserved)." -ForegroundColor Cyan
    exit 0
}

if ($ExistingOutputs.Count -gt 0 -and $Force) {
    Write-Warning "Force mode enabled: existing Version 2 benchmark outputs will be replaced. Version 1 results, src/, and configs/ remain untouched."
}

Write-Host "=== 2. Obstacle-Free V2 PPO (350k, seeds 7, 42, 123) ===" -ForegroundColor Cyan
foreach ($seed in @(7, 42, 123)) {
    Invoke-Python scripts/v2_train.py --algo PPO --seed $seed --timesteps 350000 --eval-freq 25000 --torch-threads 1
    Invoke-Python scripts/v2_evaluate.py --algo PPO --model "models/v2/v2_ppo_seed${seed}_best/best_model" --episodes 100 --seed 10000 --output "results/v2/v2_eval_ppo_seed${seed}.csv"
}

Write-Host "=== 3. Obstacle-Free V2 SAC (100k, seeds 7, 42, 123) ===" -ForegroundColor Cyan
foreach ($seed in @(7, 42, 123)) {
    Invoke-Python scripts/v2_train.py --algo SAC --seed $seed --timesteps 100000 --eval-freq 10000 --torch-threads 1
    Invoke-Python scripts/v2_evaluate.py --algo SAC --model "models/v2/v2_sac_seed${seed}_best/best_model" --episodes 100 --seed 10000 --output "results/v2/v2_eval_sac_seed${seed}.csv"
}

Write-Host "=== 4. Separate Obstacle-Enabled Experiments (seeds 7, 42) ===" -ForegroundColor Cyan
foreach ($seed in @(7, 42)) {
    Invoke-Python scripts/v2_train.py --algo PPO --obstacles --seed $seed --timesteps 150000 --eval-freq 25000 --torch-threads 1
    Invoke-Python scripts/v2_evaluate.py --algo PPO --obstacles --model "models/v2/v2_obs_ppo_seed${seed}_best/best_model" --episodes 100 --seed 10000 --output "results/v2/v2_obs_eval_ppo_seed${seed}.csv"

    Invoke-Python scripts/v2_train.py --algo SAC --obstacles --seed $seed --timesteps 60000 --eval-freq 10000 --torch-threads 1
    Invoke-Python scripts/v2_evaluate.py --algo SAC --obstacles --model "models/v2/v2_obs_sac_seed${seed}_best/best_model" --episodes 100 --seed 10000 --output "results/v2/v2_obs_eval_sac_seed${seed}.csv"
}

Write-Host "=== 5. 7-Suite Generalisation & Robustness Benchmarks ===" -ForegroundColor Cyan
Invoke-Python scripts/v2_generalisation.py --algo PPO --model models/v2/v2_ppo_seed123_best/best_model --episodes 100 --output results/v2/v2_generalisation_ppo.csv
Invoke-Python scripts/v2_generalisation.py --algo SAC --model models/v2/v2_sac_seed42_best/best_model --episodes 100 --output results/v2/v2_generalisation_sac.csv

Write-Host "=== 6. Visualisations & Summary Plots ===" -ForegroundColor Cyan
Invoke-Python scripts/v2_visualize.py --algo PPO --model models/v2/v2_ppo_seed123_best/best_model --seed 10004
Invoke-Python scripts/v2_visualize.py --algo SAC --model models/v2/v2_sac_seed42_best/best_model --seed 10004
Invoke-Python scripts/v2_visualize.py --algo PPO --obstacles --model models/v2/v2_obs_ppo_seed42_best/best_model --seed 10004
Invoke-Python scripts/v2_visualize.py --algo SAC --obstacles --model models/v2/v2_obs_sac_seed7_best/best_model --seed 10004
Invoke-Python scripts/v2_plot_results.py
Invoke-Python scripts/v2_make_media.py

Write-Host "All Version 2 benchmarks and visualisations completed." -ForegroundColor Green
