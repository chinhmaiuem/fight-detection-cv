@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:6006', timeout=1).status == 200 else 1)" >nul 2>&1
if %errorlevel%==0 (
    echo TensorBoard dang chay san! Dang mo trinh duyet tai http://127.0.0.1:6006 ...
    start "" "http://127.0.0.1:6006"
    exit /b 0
)
echo Dang khoi dong TensorBoard tai http://127.0.0.1:6006 ...
start "" "http://127.0.0.1:6006"
".venv\Scripts\tensorboard.exe" --logdir "tb_logs" --host 127.0.0.1 --port 6006
pause
