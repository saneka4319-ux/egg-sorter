@echo off
cd /d "%~dp0"
set EGG_MODEL_PATH=%~dp0models\best.pt
set EGG_PX_PER_CM=10.0
call .venv\Scripts\activate.bat
uvicorn backend.app:app --host 127.0.0.1 --port 8000