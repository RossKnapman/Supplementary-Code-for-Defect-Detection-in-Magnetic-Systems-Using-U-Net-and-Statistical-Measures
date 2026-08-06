#!/bin/sh

currentDir=$(pwd)

# Resolve simulation directory from env or GenerateData.config (single source of truth)
SIM_DIR="${SIMULATIONS_DIRECTORY}"
if [ -z "$SIM_DIR" ]; then
  SIM_DIR=$(python3 - <<'PY'
import os, sys
# Ensure project root on sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)
from GenerateData.config import SIMULATIONS_DIRECTORY
print(SIMULATIONS_DIRECTORY)
PY
)
fi

if [ -z "$SIM_DIR" ]; then
  echo "Error: SIMULATIONS_DIRECTORY is not set and could not be resolved from config." >&2
  exit 1
fi

cd "$SIM_DIR" || { echo "Error: cannot cd to $SIM_DIR"; exit 1; }

# Run MuMax3 for each .mx3 file, if any
set -- *.mx3
if [ "$1" != "*.mx3" ]; then
  for i in *.mx3; do
    echo "$i"
    mumax3 "$i" > /dev/null 2>&1
  done
else
  echo "No .mx3 files found in $SIM_DIR"
fi

cd "$currentDir"
