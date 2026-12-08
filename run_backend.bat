@echo off
echo ====================================================================
echo  Starting Semantic Search Backend (FastAPI + PyTorch + FAISS)
echo ====================================================================
cd /d %~dp0
set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment python not found at "%PYTHON_EXE%"
    pause
    exit /b 1
)
cd backend
"%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
