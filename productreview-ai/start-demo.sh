#!/usr/bin/env bash
# ProductReview AI - fast "presentation" mode (production build: pages open instantly).
# First run builds the frontend (1-3 minutes). Later runs start in seconds. Use --rebuild after code changes.
set -e
cd "$(dirname "$0")"
python3 -m pip install -q -r backend/requirements.txt
(cd backend && python3 -m uvicorn app.main:app --port 8000) &
BACK=$!
trap "kill $BACK" EXIT
cd frontend
[ -d node_modules ] || npm install
[ -f .env.local ] || cp .env.example .env.local
if [ ! -f .next/BUILD_ID ] || [ "$1" = "--rebuild" ]; then npm run build; fi
echo "Open http://localhost:3000"
npm start
