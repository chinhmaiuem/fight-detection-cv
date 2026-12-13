@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=1).status == 200 else 1)" >nul 2>&1
if %errorlevel%==0 (
    echo Web Demo dang chay san! Dang mo trinh duyet tai http://127.0.0.1:8501 ...
    start "" "http://127.0.0.1:8501"
    exit /b 0
)
echo Dang khoi dong Web Demo Streamlit (http://127.0.0.1:8501)...
".venv\Scripts\streamlit.exe" run "app_demo.py" --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
pause
