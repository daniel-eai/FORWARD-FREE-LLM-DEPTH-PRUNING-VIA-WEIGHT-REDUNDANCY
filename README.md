# WRP: Forward-Free LLM Depth Pruning via Weight Redundancy

[![arXiv](https://img.shields.io/badge/arXiv-2609.09883-b31b1b.svg)](https://arxiv.org/abs/2609.09883)

Training-free, **forward-free**, one-shot depth pruning for large language models.
WRP chooses which Transformer blocks to remove from the **checkpoint weights alone**.
It needs no calibration data, no forward pass, no gradients, and no GPU.
Activation-based selectors such as ShortGPT, LLM-Streamline, and LoRP must run the
full model on calibration data first (16–19 GB of GPU memory for LLaMA-3.1-8B).

<img width="100%" alt="WRP overview" src="assets/overview.png" />

The key quantity is an all-pairs **weight-space layer similarity** `S ∈ ℝ^{L×L}`:

```
S_ij = ½ ( S^proj_ij + S^scale_ij ),   S_ii = 1

S^proj_ij  = ½ Σ_{a ∈ {o, down}}  ⟨G^a_i, G^a_j⟩_F / ( ‖G^a_i‖_F ‖G^a_j‖_F ),
             G^a_ℓ = W̃^a_ℓ (W̃^a_ℓ)ᵀ,   W̃^a_ℓ = H_d W^a_ℓ

S^scale_ij = cos( f̃_i, f̃_j ),   f_ℓ = ( ‖W^a_ℓ‖_F )_{a ∈ {q,k,v,o,gate,up,down}},   f̃_ℓ = f_ℓ − mean_m f_m
```

- `S^proj` compares the attention output and MLP down projections. These two write into the
  hidden-state space that every block shares, so they can be compared across layers. The
  comparison uses linear CKA of their centered output-space Grams.
- `S^scale` compares the relative scales of a block's seven projections.

---

## Method

1. **Weight-space descriptors.** Build `S` from `W_o`, `W_down`, and the Frobenius norms of all
   seven projections (Eqs. 1–3). Weights are read one tensor at a time.
2. **Choose K ∈ {2, 4} from S.** Let `A = (S+1)/2`, and let `d_2, d_3` be the eigengaps of its
   normalized Laplacian.
   - `S0` is a depth-only null: each `S_ij` is replaced by the mean similarity at distance `|i−j|`.
   - `S0` gives reference gaps `n_2, n_3`, and `e_j = max(d_j − n_j, 0)`.
   - `ρ = e_2 / (e_2 + e_3)`, and `K = 2` if `ρ ≥ ½`, otherwise `K = 4` (Eqs. 4–5).

   | Model | ρ | K |
   |---|---|---|
   | LLaMA-3.1-8B | 0.778 | 2 |
   | Qwen3-14B | 0.084 | 4 |
   | Mistral-Nemo-12B | 1.000 | 2 |

3. **Layer clustering.** Spectral clustering of `A` into `K` clusters (k-means, fixed seed),
   ordered by the depth of each cluster's shallowest block.
4. **Two-stage allocation** (from [LoRP](https://github.com/daniel-eai/LoRP-Locality-Aware-Redundancy-Pruning)):
   - *Stage 1:* remove the most redundant eligible block of each cluster.
   - *Stage 2:* repeatedly remove the next block from the cluster whose remaining blocks are the
     most similar to each other.

   The first and last blocks are protected. Selected blocks are removed and nothing else is
   changed: no recovery, no fine-tuning.

---

## Repository layout

```
.
├── main.py              Selection, block removal, saving, evaluation
├── lib/
│   └── wrp.py           WRP: weight similarity, K rule, clustering, allocation
├── scripts/
│   ├── _common.sh       Models and prune budgets from the paper
│   ├── wrp.sh           WRP sweep
│   └── dense.sh         Dense reference
├── assets/              README figures
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt   # torch, transformers, safetensors, scikit-learn, lm-eval, ...
```

The paper used torch 2.5.1, transformers 4.57.1, scikit-learn 1.6.0, and lm-eval 0.4.5.
Evaluation uses [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
on one GPU in fp16. Any model with Llama-style blocks is supported, i.e. one that has
`self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj` (LLaMA, Qwen, Mistral, ...).

---

## Usage

**Select blocks (CPU only, no GPU used):**

```bash
python main.py --model meta-llama/Llama-3.1-8B --total_num_prune 8 \
    --select_only --exp_name llama3.1-8b_8_wrp
# [WRP] L=32  rho=0.778  K=2  removed=[3, 10, 22, 23, 24, 25, 26, 27]
```

This writes `selection.json` (removed blocks, K, ρ, clusters) and `similarity.npy` (`S`)
to `results/<exp_name>/`.

**Prune and evaluate** (the nine zero-shot tasks of the paper):

```bash
python main.py --model meta-llama/Llama-3.1-8B --total_num_prune 8 \
    --exp_name llama3.1-8b_8_wrp --save_dir pruned/llama3.1-8b_8_wrp
```

Each task's accuracy goes to `results/<exp_name>/<task>.txt`, and all scores with their
average go to `scores.json`. With `--save_dir`, the pruned model can be reloaded with
`AutoModelForCausalLM.from_pretrained`.

| Flag | Meaning |
|---|---|
| `--total_num_prune` | number of blocks to remove (`0` = dense evaluation) |
| `--num_clusters` | force K (default: chosen from `S` by Eq. 5) |
| `--select_only` | stop after selection |
| `--save_dir` | save the pruned model and tokenizer |
| `--eval_tasks` | lm-eval task list (empty string disables evaluation) |
| `--gram_device` | `cpu` (default) or `cuda` for the `W Wᵀ` Grams |
| `--low_mem` | keep the Grams in a temporary file instead of RAM |

Selection takes about 1–4 minutes on 16 CPU threads for the 8–14B models of the paper.
By default the Grams stay in RAM: about 4.3 GB for LLaMA-3.1-8B and 8.4 GB for 12–14B models.

### Reproduce the paper

```bash
bash scripts/dense.sh   # dense references
bash scripts/wrp.sh     # WRP, 3 models x 2 budgets
```

Override the GPU, cache, or output root with environment variables, for example
`CUDA_VISIBLE_DEVICES=1 CACHE_DIR=/data/hf OUTROOT=out bash scripts/wrp.sh`.

---

## Results (from the paper)

### Zero-shot accuracy (%, ↑), average of nine tasks, no recovery (Table 1)

Tasks: ARC-e, ARC-c, HellaSwag, WinoGrande, BoolQ, OBQA, RTE, COPA, RACE.

| Model | Lp/Lt | LLM-Streamline | ShortGPT | LoRP | Mag+ | **WRP (ours)** |
|---|---|---|---|---|---|---|
| *needs forward pass* | | ✓ | ✓ | ✓ | ✗ | ✗ |
| LLaMA-3.1-8B (dense 67.71) | 6/32 | 58.96 | 59.19 | 60.14 | 46.12 | 59.09 |
| | 8/32 | 42.11 | 42.11 | 54.33 | 43.14 | 53.82 |
| Qwen3-14B (dense 71.27) | 8/40 | 56.29 | 57.44 | 58.61 | 44.99 | 59.04 |
| | 10/40 | 44.83 | 50.46 | 57.59 | 38.82 | 55.97 |
| Mistral-Nemo-12B (dense 69.58) | 8/40 | 59.07 | 60.57 | 59.80 | 43.62 | 59.91 |
| | 10/40 | 57.22 | 56.59 | 57.09 | 41.51 | 56.62 |

- WRP beats the forward-free Mag+ in all six settings by 10.68–17.15 points (14.38 on average).
- Averaged over the six settings, WRP scores 57.41 and the activation-based LoRP scores 57.93.
- WRP has the best pruned average on Qwen3-14B at 8/40.

Removing 25% of the blocks cuts prefill latency by 21–23%, decode latency by 23–25%, and peak
GPU memory by 21–22% (RTX 6000 Ada, FP16, batch size 1). No custom kernels are needed.

### Removed blocks (0-based, scikit-learn 1.6.0)

| Model | Lp/Lt | WRP removal set |
|---|---|---|
| LLaMA-3.1-8B | 6/32 | 10, 23, 24, 25, 26, 27 |
| | 8/32 | 3, 10, 22, 23, 24, 25, 26, 27 |
| Qwen3-14B | 8/40 | 3, 13, 18, 22, 26, 29, 31, 32 |
| | 10/40 | 3, 13, 18, 21, 22, 26, 29, 31, 32, 33 |
| Mistral-Nemo-12B | 8/40 | 10, 13, 29, 30, 31, 32, 33, 34 |
| | 10/40 | 10, 11, 13, 29, 30, 31, 32, 33, 34, 36 |

<img width="100%" alt="Removal patterns at 25% depth reduction" src="assets/removal_patterns.png" />

---

## Citation

```bibtex
@article{yun2026wrp,
  title   = {Forward-Free {LLM} Depth Pruning via Weight Redundancy},
  author  = {Yun, Vincent-Daniel and Lim, Woosang},
  journal = {arXiv preprint arXiv:2609.09883},
  year    = {2026}
}
```
