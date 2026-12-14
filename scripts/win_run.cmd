@echo off
REM Single-command Windows launcher for Pinkie Pie & Nanachi Persona LLM.
REM Global context:
REM   Invokes `uv` and `scripts/manage.py` directly so it runs out of the box in BOTH
REM   default Windows PowerShell (even under Restricted ExecutionPolicy) and Command Prompt
REM   (`cmd.exe`) with zero repeated setup or environment boilerplate.
setlocal EnableExtensions

pushd "%~dp0.." >nul || exit /b 1

if "%~1"=="" goto :usage
if /i "%~1"=="-h" goto :usage
if /i "%~1"=="--help" goto :usage
if /i "%~1"=="help" goto :usage
if /i "%~1"=="install" goto :install

uv run python scripts/manage.py %*
set "EXIT_CODE=%ERRORLEVEL%"
popd >nul
exit /b %EXIT_CODE%

:install
set "SKIP_VERIFY=0"
set "FORCE_FLAG="
shift
:parse_install
if "%~1"=="" goto :run_install
if /i "%~1"=="--skip-verify" set "SKIP_VERIFY=1"
if /i "%~1"=="--force-env" set "FORCE_FLAG=--force"
shift
goto :parse_install

:run_install
echo ==^> [1/3] Syncing Python 3.12 CUDA environment via uv...
uv sync --python 3.12
if errorlevel 1 goto :fail

echo ==^> [2/3] Ensuring storage directories ^& .env...
uv run python scripts/manage.py setup-env --quantize-4bit 1 %FORCE_FLAG%
if errorlevel 1 goto :fail

if "%SKIP_VERIFY%"=="1" (
    echo ==^> [3/3] Skipping verification ^(--skip-verify^).
) else (
    echo ==^> [3/3] Running CPU unit tests ^& report verification...
    uv run python scripts/manage.py verify --skip-gpu
    if errorlevel 1 goto :fail
)

echo.
echo Setup complete! Launch Chat Studio with: .\scripts\win_run.cmd dashboard --download all
popd >nul
exit /b 0

:usage
echo Windows / NVIDIA CUDA One-Command Runner (PowerShell ^& Command Prompt)
echo.
echo Setup ^& Verification:
echo   .\scripts\win_run.cmd install [--skip-verify] [--force-env]
echo   .\scripts\win_run.cmd verify                Verify GPU, bitsandbytes, CPU tests, ^& build_all
echo   .\scripts\win_run.cmd test                  Run full GPU-masked CPU unit test suite
echo   .\scripts\win_run.cmd reports               Regenerate tables, figures, GIFs, ^& docs/data.json
echo.
echo Chat Studio ^& Adapters:
echo   .\scripts\win_run.cmd download [all^|nanachi^|nanachi-abliterated^|pinkie^|pinkie-abliterated]
echo   .\scripts\win_run.cmd dashboard [--download all] [--host 127.0.0.1] [--port 8765]
echo   .\scripts\win_run.cmd chat [nanachi^|nanachi-abliterated^|pinkie^|pinkie-stage1^|pinkie-abliterated^|b1-nanachi^|b1^|b0^|--list]
echo.
echo Data, Evaluations, Training, ^& RunPod:
echo   .\scripts\win_run.cmd prepare-data          Prepare Pinkie Pie ^& Nanachi datasets + classifiers
echo   .\scripts\win_run.cmd eval-nanachi          Run all 6 Nanachi Gemma-4 evals + build_all ^(add --publish for HF^)
echo   .\scripts\win_run.cmd eval-pinkie-stage2-local  Finish local offline M1_oct Stage 2 SFT + evals
echo   .\scripts\win_run.cmd reproduce-pinkie      Train ^& evaluate M1_oct + M2_opcd + pairwise + reports
echo   .\scripts\win_run.cmd runpod ^<M1_oct^|M1_oct_abliterated^|M1_oct_nanachi_abliterated^>
echo   .\scripts\win_run.cmd pipeline ^<args...^>    Run any raw `src.pipeline` subcommand
popd >nul
exit /b 0

:fail
set "EXIT_CODE=%ERRORLEVEL%"
popd >nul
exit /b %EXIT_CODE%
