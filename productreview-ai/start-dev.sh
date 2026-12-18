#!/usr/bin/env bash
# Start backend (port 8000) and frontend (port 3000) for local development.
set -e
cd "$(dirname "$0")"
python3 -m pip install -r backend/requirements.txt
(cd backend && python3 -m uvicorn app.main:app --reload --port 8000) &
BACK=$!
trap "kill $BACK" EXIT
cd frontend
[ -d node_modules ] || npm install
[ -f .env.local ] || cp .env.example .env.local
npm run dev
