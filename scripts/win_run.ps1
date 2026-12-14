<#
.SYNOPSIS
    Single-command Windows PowerShell launcher for Pinkie Pie & Nanachi Persona LLM.

.DESCRIPTION
    Eliminates repeated multi-command sequences for setup, adapter downloads, Chat Studio,
    Terminal REPL, formal Gemma-4 evaluations, local training, RunPod cloud jobs, testing,
    and reporting by delegating cleanly to `scripts/manage.py` inside the project's `uv` venv.

.EXAMPLE
    .\scripts\win_run.ps1 install
    .\scripts\win_run.ps1 dashboard --download all
    .\scripts\win_run.ps1 chat nanachi
    .\scripts\win_run.ps1 eval-nanachi
    .\scripts\win_run.ps1 reproduce-pinkie
    .\scripts\win_run.ps1 runpod M1_oct
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    if ($args.Count -eq 0 -or $args[0] -in @("-h", "--help", "help")) {
        @"
Windows / NVIDIA CUDA One-Command Runner (PowerShell)

Setup & Verification:
  .\scripts\win_run.ps1 install [--skip-verify] [--force-env]
  .\scripts\win_run.ps1 verify                Verify GPU, bitsandbytes, CPU tests, & build_all
  .\scripts\win_run.ps1 test                  Run full GPU-masked CPU unit test suite
  .\scripts\win_run.ps1 reports               Regenerate tables, figures, GIFs, & docs/data.json

Chat Studio & Adapters:
  .\scripts\win_run.ps1 download [all|nanachi|nanachi-abliterated|pinkie|pinkie-abliterated]
  .\scripts\win_run.ps1 dashboard [--download all] [--host 127.0.0.1] [--port 8765]
  .\scripts\win_run.ps1 chat [nanachi|nanachi-abliterated|pinkie|pinkie-stage1|pinkie-abliterated|b1-nanachi|b1|b0|--list]

Data, Evaluations, Training, & RunPod:
  .\scripts\win_run.ps1 prepare-data          Prepare Pinkie Pie & Nanachi datasets + classifiers
  .\scripts\win_run.ps1 eval-nanachi          Run all 6 Nanachi Gemma-4 evals + build_all (add --publish for HF)
  .\scripts\win_run.ps1 eval-pinkie-stage2-local  Finish local offline M1_oct Stage 2 SFT + evals
  .\scripts\win_run.ps1 reproduce-pinkie      Train & evaluate M1_oct + M2_opcd + pairwise + reports
  .\scripts\win_run.ps1 runpod <M1_oct|M1_oct_abliterated|M1_oct_nanachi_abliterated>
  .\scripts\win_run.ps1 pipeline <args...>    Run any raw `src.pipeline` subcommand
"@
        exit 0
    }

    if ($args[0] -eq "install") {
        $rest = if ($args.Count -gt 1) { $args[1..($args.Count - 1)] } else { @() }
        $skipVerify = $rest -contains "--skip-verify"
        $forceEnv = $rest -contains "--force-env"

        Write-Host "==> [1/3] Syncing Python 3.12 CUDA environment via uv..."
        & uv sync --python 3.12
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host "==> [2/3] Ensuring storage directories & .env..."
        $envArgs = @("scripts/manage.py", "setup-env", "--quantize-4bit", "1")
        if ($forceEnv) { $envArgs += "--force" }
        & uv run python @envArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        if (-not $skipVerify) {
            Write-Host "==> [3/3] Running CPU unit tests & report verification..."
            & uv run python scripts/manage.py verify --skip-gpu
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } else {
            Write-Host "==> [3/3] Skipping verification (--skip-verify)."
        }
        Write-Host "`nSetup complete! Launch Chat Studio with: .\scripts\win_run.ps1 dashboard --download all"
        exit 0
    }

    & uv run python scripts/manage.py @args
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
