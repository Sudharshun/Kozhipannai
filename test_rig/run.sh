#!/usr/bin/env bash
# Run the chatbot using the project venv (so peft, transformers, torch are available).
# Usage: from project root, run:  ./test_rig/run.sh
#    or: bash test_rig/run.sh

cd "$(dirname "$0")/.." || exit 1
VENV_PYTHON=".venv/bin/python"
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Project venv not found. Create it first:"
  echo "  python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi
exec "$VENV_PYTHON" -m streamlit run test_rig/app.py --server.headless true "$@"
