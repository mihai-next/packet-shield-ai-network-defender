@echo off
cd /d "%~dp0"
start "FastAPI" cmd /k ".venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000"
start "Streamlit" cmd /k ".venv\Scripts\python.exe -m streamlit run app_v2.py --server.address 127.0.0.1 --server.port 8502"
pause
