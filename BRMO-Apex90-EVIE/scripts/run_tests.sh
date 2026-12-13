#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest -v tests/test_apex90.py tests/test_hieromath.py tests/test_pvram_hrm.py training/test_evie_ce.py
