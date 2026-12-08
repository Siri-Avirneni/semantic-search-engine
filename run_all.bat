@echo off
echo ====================================================================
echo  Launching Full Semantic Search Engine (Backend + Frontend)
echo ====================================================================
start "Search Engine Backend (FastAPI)" cmd /c "run_backend.bat"
timeout /t 3 /nobreak >nul
start "Search Engine Frontend (React)" cmd /c "run_frontend.bat"
echo System started! Open http://localhost:5173 in your web browser.
