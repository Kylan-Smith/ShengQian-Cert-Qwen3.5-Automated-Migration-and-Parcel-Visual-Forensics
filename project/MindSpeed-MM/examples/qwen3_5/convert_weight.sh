#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 HF_MODEL_DIR DCP_OUTPUT_DIR" >&2
    exit 2
fi

python3 checkpoint/convert_cli.py GenericDCPConverter hf_to_dcp \
    --hf_dir "$1" \
    --dcp_dir "$2"
