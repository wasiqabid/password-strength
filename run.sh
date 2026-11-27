#!/usr/bin/env bash
set -e
echo "Installing dependencies..."
pip install -r requirements.txt
echo "Starting AI Password Strength Analyzer at http://127.0.0.1:8000 ..."
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
