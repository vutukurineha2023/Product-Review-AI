@echo off
REM Start backend (port 8000) and frontend (port 3000) on Windows.
cd /d %~dp0
python -m pip install -r backend\requirements.txt
start "ProductReview AI backend" cmd /k "cd backend && python -m uvicorn app.main:app --reload --port 8000"
cd frontend
if not exist node_modules call npm install
if not exist .env.local copy .env.example .env.local
npm run dev
