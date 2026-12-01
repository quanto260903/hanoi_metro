@echo off
REM Khoi dong dich vu hoi dap 1 luot "Hanoi Metro" cho LibreChat (http://127.0.0.1:8766/v1).
REM Can: Docker Desktop dang chay (Qdrant hanoi_metro_qdrant), Ollama dang chay (embedding bge-m3).
REM Thuong chay qua start_all.bat. Gateway loi/dung bat thuong thi tu khoi dong lai sau 10 giay.
REM Nhat ky: data\gateway_run.log (ghi noi tiep). Dung han: dong cua so nay hoac Ctrl+C roi chon Y.
title Hanoi Metro Gateway
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set /a RESTARTS=0
REM nhat ky qua 20 MB: doi thanh .old (giu 1 ban cu)
if exist data\gateway_run.log for %%F in (data\gateway_run.log) do if %%~zF GTR 20000000 move /y data\gateway_run.log data\gateway_run.log.old >nul
:run
echo [%date% %time%] Khoi dong gateway (lan %RESTARTS%)>> data\gateway_run.log
.venv\Scripts\python.exe -m src.gateway.server >> data\gateway_run.log 2>&1
set CODE=%errorlevel%
echo [%date% %time%] Gateway dung, ma thoat %CODE%>> data\gateway_run.log
set /a RESTARTS+=1
if %RESTARTS% GEQ 20 goto give_up
echo Gateway dung (ma %CODE%). Tu khoi dong lai sau 10 giay... Xem loi trong data\gateway_run.log
timeout /t 10 /nobreak >nul
goto run
:give_up
echo Gateway da dung 20 lan lien tiep. Xem loi trong data\gateway_run.log roi chay lai file nay.
pause
