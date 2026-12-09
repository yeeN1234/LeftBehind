@echo off
rem 場域雜物偵測服務：雙擊啟動，開 http://127.0.0.1:8090
rem 要讓區網其他電腦連：start_service.bat --host 0.0.0.0
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
python -u clutter_service.py %*
pause
