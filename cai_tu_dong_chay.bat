@echo off
REM Dang ky / go bo tu dong khoi dong Tro ly tai lieu Hanoi Metro khi dang nhap Windows.
REM   cai_tu_dong_chay.bat          dang ky
REM   cai_tu_dong_chay.bat /go      go bo
REM Dat file HanoiMetro_TuDongChay.bat vao thu muc Startup cua tai khoan hien tai (khong can quyen quan tri).
REM File do cho 60 giay roi chay start_all.bat /nobrowser: bat Docker, Ollama, gateway; khong mo trinh duyet.
setlocal
set "LINK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\HanoiMetro_TuDongChay.bat"
if /i "%~1"=="/go" goto remove
(
  echo @echo off
  echo REM Tao boi hanoi_metro_agent\cai_tu_dong_chay.bat. Go bo: chay "cai_tu_dong_chay.bat /go".
  echo timeout /t 60 /nobreak ^>nul
  echo start "Hanoi Metro" /min cmd /c ""%~dp0start_all.bat" /nobrowser"
) > "%LINK%"
if not exist "%LINK%" goto fail
echo Da dang ky: tro ly tu khoi dong 1 phut sau khi dang nhap.
echo File: %LINK%
echo Go bo: cai_tu_dong_chay.bat /go
goto end
:remove
if exist "%LINK%" del "%LINK%"
echo Da go bo tu dong khoi dong.
goto end
:fail
echo Khong tao duoc file trong thu muc Startup.
:end
endlocal
