@echo off
echo Installing dependencies...
pip install -r requirements.txt
echo Starting AI Password Strength Analyzer at http://127.0.0.1:8000 ...
start http://127.0.0.1:8000
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
pause
