#!/usr/bin/env bash
# Dense (unpruned) reference for every model of the paper.
source "$(dirname "$0")/_common.sh"
for spec in "${MODELS_SPEC[@]}"; do
  IFS=':' read -r model name _ <<< "$spec"
  run_one "$model" "${name}_dense" 0
done
