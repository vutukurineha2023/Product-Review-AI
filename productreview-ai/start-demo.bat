@echo off
REM ProductReview AI - fast "presentation" mode (production build: pages open instantly).
REM First run builds the frontend (1-3 minutes). Later runs start in seconds.
cd /d %~dp0
python -m pip install -q -r backend\requirements.txt
start "ProductReview AI backend" cmd /k "cd backend && python -m uvicorn app.main:app --port 8000"
cd frontend
if not exist node_modules call npm install
if not exist .env.local copy .env.example .env.local
if not exist .next\BUILD_ID call npm run build
if "%1"=="--rebuild" call npm run build
echo.
echo  Open http://localhost:3000
echo.
npm start
