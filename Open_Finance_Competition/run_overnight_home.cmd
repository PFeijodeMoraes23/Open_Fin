@echo off
setlocal enabledelayedexpansion
REM ===================================================================
REM  Open Finance dashboard — overnight run FROM HOME (stages 8, 9, 10)
REM
REM  Use this one when you are NOT on the Yale network. It:
REM    1. probes this connection to find the best sustainable rate (~5 min)
REM    2. runs stages 8 -> 9 -> 10 at whatever rate the probe recommends
REM
REM  Why probe: the rate ceiling is per source IP, so a home connection has
REM  its own budget. But faster is not automatically better — the server
REM  degrades under load, so the probe scores GOODPUT (successful req/s),
REM  not just "did it survive". It writes logs\recommended_rate.txt.
REM
REM  Safe to kill and re-run at any time: all work is shard-checkpointed,
REM  completed shards are skipped. If a 403 does happen mid-run, the
REM  scraper pauses 7 min and HALVES its own rate automatically — no
REM  supervision needed.
REM
REM  Rough guide: stages 8+9 are ~109k requests total
REM      1 req/s -> ~30 h      2 req/s -> ~15 h      3 req/s -> ~10 h
REM ===================================================================

cd /d "%~dp0.."

echo.
echo === Step 1/2: probing this connection for the best rate ===
python Open_Finance_Competition\probe_rate.py
if errorlevel 1 (
    echo Probe failed; falling back to the conservative 1.0 req/s.
    set RATE=1.0
) else (
    set RATE=1.0
    for /f "usebackq delims=" %%r in ("Open_Finance_Competition\logs\recommended_rate.txt") do set RATE=%%r
)

echo.
echo === Step 2/2: running stages 8 -^> 9 -^> 10 at !RATE! req/s ===
python Open_Finance_Competition\run_of_dashboard_scrapes.py ^
    --from 8 ^
    --force ^
    --max-rps !RATE! ^
    --pause-below-gb 1.5 ^
    --resume-above-gb 2.0

echo.
echo ==== finished with exit code %ERRORLEVEL% ====
echo (exit 2 = some requests could not be fetched; just re-run this file)
pause
