@echo off
cd /d "%~dp0"
echo ==========================================================
echo   PlateVision ANPR Indonesia (YOLOv8 + EasyOCR)
echo ==========================================================
echo Memulai server Python di http://127.0.0.1:8001 ...
echo Tunggu sebentar sampai EasyOCR dan YOLOv8 siap...
echo.
start "" cmd /c "timeout /t 5 /nobreak >nul && start http://127.0.0.1:8001"
python server.py
pause
