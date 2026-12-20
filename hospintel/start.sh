#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m pip install -r hospintel/requirements.txt
python -m pip check
python -m unittest discover -s tests -p 'test_hospintel.py' -v
if ! python -m hospintel.verify; then
    echo 'Some local checks failed. Inspect FAIL lines. Available sections can still be previewed.'
fi
echo 'Dashboard at http://127.0.0.1:8012  |  Ctrl+C to stop'
python -m uvicorn hospintel.api:app --host 127.0.0.1 --port 8012
