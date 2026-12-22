#!/usr/bin/env bash
# WRP on every model and prune budget of the paper (see scripts/_common.sh).
source "$(dirname "$0")/_common.sh"
for spec in "${MODELS_SPEC[@]}"; do
  IFS=':' read -r model name budgets <<< "$spec"
  for p in $budgets; do run_one "$model" "${name}_${p}_wrp" "$p"; done
done
