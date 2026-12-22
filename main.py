import argparse
import json
import os
import random

import numpy as np
import torch

from lib.wrp import select_blocks

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS

TASKS = "arc_easy,arc_challenge,hellaswag,winogrande,boolq,openbookqa,rte,copa,race"


def load_model(model_name, cache_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, cache_dir=cache_dir,
        low_cpu_mem_usage=True, device_map="cuda", attn_implementation="sdpa").eval()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir,
                                                  use_fast=False, legacy=False)
    except Exception:   # fast-only tokenizers
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def remove_blocks(model, removed):
    """Delete the given decoder blocks and re-index the rest (keeps KV-cache generation valid)."""
    drop = set(removed)
    keep = [i for i in range(len(model.model.layers)) if i not in drop]
    model.model.layers = torch.nn.ModuleList([model.model.layers[i] for i in keep])
    for new_idx, block in enumerate(model.model.layers):
        if hasattr(block.self_attn, "layer_idx"):
            block.self_attn.layer_idx = new_idx
    model.config.num_hidden_layers = len(keep)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = [model.config.layer_types[i] for i in keep]
    return model


@torch.no_grad()
def evaluate(model, tokenizer, tasks, out_dir):
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.utils import make_table

    model.config.use_cache = False
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, device="cuda")
    results = lm_eval.simple_evaluate(model=lm, tasks=task_list, num_fewshot=0)
    print(make_table(results))

    scores = {}
    for task in task_list:
        r = results.get("results", {}).get(task, {})
        val = r.get("acc_norm,none", r.get("acc,none"))
        if val is None:
            continue
        scores[task] = val
        with open(os.path.join(out_dir, f"{task}.txt"), "w") as f:
            f.write(f"{val:.6f}\n")
    if scores:
        scores["avg"] = float(np.mean(list(scores.values())))
        print(f"[EVAL] {len(scores) - 1}-task average: {100 * scores['avg']:.2f}")
        with open(os.path.join(out_dir, "scores.json"), "w") as f:
            json.dump(scores, f, indent=2)


def main():
    p = argparse.ArgumentParser(description="WRP: forward-free LLM depth pruning")
    p.add_argument("--model", required=True,
                   help="HuggingFace model id or local checkpoint directory")
    p.add_argument("--cache_dir", default="llm_weights", help="HuggingFace cache directory")
    p.add_argument("--total_num_prune", type=int, required=True,
                   help="number of Transformer blocks to remove (0 = dense evaluation)")
    p.add_argument("--num_clusters", type=int, default=None,
                   help="force K (default: chosen from S by Eq. 5)")
    p.add_argument("--seed", type=int, default=0, help="k-means seed of spectral clustering")
    p.add_argument("--gram_device", default="cpu",
                   help="device for the W W^T Grams during selection (cpu | cuda)")
    p.add_argument("--low_mem", action="store_true",
                   help="keep the Grams in a temporary file instead of RAM")
    p.add_argument("--select_only", action="store_true",
                   help="only print and save the removal set (no GPU used)")
    p.add_argument("--save_dir", default=None, help="save the pruned model here")
    p.add_argument("--eval_tasks", default=TASKS,
                   help="comma-separated lm-eval tasks (empty string disables evaluation)")
    p.add_argument("--outdir", default="results")
    p.add_argument("--exp_name", required=True)
    args = p.parse_args()

    out_dir = os.path.join(args.outdir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    removed = []
    if args.total_num_prune > 0:
        sel = select_blocks(args.model, args.total_num_prune, num_clusters=args.num_clusters,
                            seed=args.seed, cache_dir=args.cache_dir,
                            device=args.gram_device, low_mem=args.low_mem)
        removed = sel["removed"]
        with open(os.path.join(out_dir, "selection.json"), "w") as f:
            json.dump({k: sel[k] for k in ("removed", "K", "rho", "clusters", "num_layers")},
                      f, indent=2)
        np.save(os.path.join(out_dir, "similarity.npy"), sel["S"])
    if args.select_only:
        return

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    model, tokenizer = load_model(args.model, args.cache_dir)
    n_before, L = sum(p.numel() for p in model.parameters()), len(model.model.layers)
    if removed:
        remove_blocks(model, removed)
    n_after = sum(p.numel() for p in model.parameters())
    print(f"[PRUNE] blocks {L} -> {len(model.model.layers)}  "
          f"params {n_before / 1e9:.2f}B -> {n_after / 1e9:.2f}B")

    if args.save_dir:
        model.save_pretrained(args.save_dir)
        tokenizer.save_pretrained(args.save_dir)
        print(f"[SAVE] {args.save_dir}")
    if args.eval_tasks:
        evaluate(model, tokenizer, args.eval_tasks, out_dir)


if __name__ == "__main__":
    main()
