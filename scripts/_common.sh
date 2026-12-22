#!/usr/bin/env bash
# Shared sweep config: the paper's three models x two prune budgets.
# Resume-safe: a run is skipped when all nine task files already exist.
#
# Environment overrides:
#   CACHE_DIR             HuggingFace cache   (default: <repo>/llm_weights)
#   OUTROOT               results root        (default: results)
#   CUDA_VISIBLE_DEVICES  GPU for evaluation  (default: 0)

set -e
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CACHE_DIR="${CACHE_DIR:-$REPO_DIR/llm_weights}"
OUTROOT="${OUTROOT:-results}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_DATASETS_TRUST_REMOTE_CODE=1
cd "$REPO_DIR"

# hf_id : shortname : "budgets"   (blocks to remove)
MODELS_SPEC=(
  "meta-llama/Llama-3.1-8B:llama3.1-8b:6 8"                 # L=32
  "Qwen/Qwen3-14B:qwen3-14b:8 10"                           # L=40
  "mistralai/Mistral-Nemo-Base-2407:mistral-nemo:8 10"      # L=40
)
EVAL_TASKS="arc_easy,arc_challenge,hellaswag,winogrande,boolq,openbookqa,rte,copa,race"

run_one() {  # model exp num_prune
  local dir="$OUTROOT/$2" done=1 t
  mkdir -p "$dir"
  for t in ${EVAL_TASKS//,/ }; do [ -s "$dir/$t.txt" ] || done=0; done
  if [ "$done" = 1 ]; then echo "[SKIP] $2"; return; fi
  echo "[RUN]  $2  ($1)"
  python main.py --model "$1" --cache_dir "$CACHE_DIR" --total_num_prune "$3" \
    --eval_tasks "$EVAL_TASKS" --outdir "$OUTROOT" --exp_name "$2" 2>&1 | tee "$dir/run.log"
}
