@echo off
REM ===================================================================
REM  Open Finance dashboard — overnight resume (stages 8, 9, 10)
REM
REM  Just run this file. Everything is shard-checkpointed, so it is safe
REM  to kill at any time and re-run: completed work is skipped and the
REM  run picks up exactly where it stopped.
REM
REM    stage  8  bilateral network   ~43,400 requests  ~12.0 h
REM    stage  9  endpoint tensor     ~65,700 requests  ~18.3 h
REM    stage 10  consistency checks  offline, seconds
REM
REM  One night (~10 h) gets through stage 8 and starts 9; run it again
REM  the next night to continue. Nothing is lost between runs.
REM
REM  Rate is pinned to 1 req/s ON PURPOSE: this machine's IP is shared,
REM  and ~8 req/s tripped the dashboard's CloudFront WAF on 2026-08-06,
REM  which 403-blocked the whole site for everyone behind this IP.
REM  Do not raise --max-rps to make it finish sooner.
REM
REM  Progress:  Open_Finance_Competition\logs\run_of_dashboard.log
REM             Open_Finance_Debt\logs\network.log
REM             Open_Finance_Debt\logs\endpoint_tensor.log
REM ===================================================================

cd /d "%~dp0.."

python Open_Finance_Competition\run_of_dashboard_scrapes.py ^
    --from 8 ^
    --force ^
    --max-rps 1.0 ^
    --pause-below-gb 1.5 ^
    --resume-above-gb 2.0

echo.
echo ==== finished with exit code %ERRORLEVEL% ====
echo (exit 2 = some requests could not be fetched; just re-run this file)
pause
