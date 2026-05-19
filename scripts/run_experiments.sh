#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/msmarco_judged_full.yaml}"
python -m agentic_search.cli --config "$CONFIG"
