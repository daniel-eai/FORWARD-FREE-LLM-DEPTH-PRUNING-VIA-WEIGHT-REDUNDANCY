"""WRP: Weight-Redundancy Pruning (forward-free LLM depth pruning).

WRP picks the Transformer blocks to remove from the checkpoint weights alone.
It reads one weight tensor at a time from the safetensors files, so it needs
no calibration data, no forward pass, no gradients, and no GPU.

    1. Layer similarity  S = (S_proj + S_scale) / 2                  (Eqs. 1-3)
         S_proj : linear CKA between the centered output-space Grams of
                  W_o and W_down, averaged over the two projections
         S_scale: cosine between mean-centered Frobenius-norm profiles of
                  the seven projections (q, k, v, o, gate, up, down)
    2. Number of clusters K in {2, 4} from the excess eigengap share rho  (Eqs. 4-5)
    3. Spectral clustering of A = (S + 1) / 2 into K depth-ordered clusters
    4. LoRP's two-stage allocation (blocks 0 and L-1 protected)

The selection assumes Llama-style blocks: `self_attn.{q,k,v,o}_proj` and
`mlp.{gate,up,down}_proj` (Llama, Qwen, Mistral, ...).
"""
import glob
import os
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from sklearn.cluster import SpectralClustering

EPS = 1e-12
# W_o and W_down write into the hidden-state space shared by all blocks.
PROJ_KEYS = ("self_attn.o_proj", "mlp.down_proj")
SCALE_KEYS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
              "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_CHUNK = 1 << 18   # Gram columns per step when accumulating <G_i, G_j>_F


class Checkpoint:
    """Reads single weight tensors from a safetensors checkpoint.

    The model is never built: each call reads one tensor, so CPU memory stays
    at roughly one projection matrix plus the stored Grams.
    """

    def __init__(self, model, cache_dir=None):
        if os.path.isdir(model):
            path = model
        else:
            from huggingface_hub import snapshot_download
            path = snapshot_download(model, cache_dir=cache_dir,
                                     allow_patterns=["*.safetensors", "*.json"])
        files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no *.safetensors files in {path}")
        self._files = {}
        for f in files:
            with safe_open(f, framework="pt") as sf:
                for name in sf.keys():
                    self._files[name] = f
        probe = next((n for n in self._files
                      if ".layers." in n and n.endswith("self_attn.o_proj.weight")), None)
        if probe is None:
            raise ValueError("no '<prefix>.layers.<i>.self_attn.o_proj.weight' tensors found")
        self.prefix = probe.split(".layers.")[0] + ".layers."
        self.num_layers = 1 + max(int(n[len(self.prefix):].split(".")[0])
                                  for n in self._files if n.startswith(self.prefix))
        self._open = {}

    def weight(self, layer, key):
        """fp32 copy of `<prefix>.layers.<layer>.<key>.weight`."""
        name = f"{self.prefix}{layer}.{key}.weight"
        f = self._files[name]
        if f not in self._open:
            self._open[f] = safe_open(f, framework="pt")
        return self._open[f].get_tensor(name).float()


@torch.no_grad()
def layer_similarity(ckpt, device="cpu", gram_dir=None):
    """All-pairs weight similarity (Eqs. 1-3). Returns (S, S_proj, S_scale).

    The centered Grams G = W~ W~^T (d x d) of W_o and W_down are kept in RAM,
    or in a memory-mapped file under `gram_dir` when it is given.
    """
    L = ckpt.num_layers
    norms = np.zeros((L, len(SCALE_KEYS)))
    grams = None
    for l in range(L):
        for a, key in enumerate(SCALE_KEYS):
            W = ckpt.weight(l, key)
            # float64 accumulation: CPU float32 reductions drift by ~0.5% on 50M-entry matrices
            norms[l, a] = torch.linalg.vector_norm(W, dtype=torch.float64).item()
            if key not in PROJ_KEYS:
                continue
            W = W.to(device)
            W = W - W.mean(dim=0, keepdim=True, dtype=torch.float64).float()   # W~ = H_d W
            G = (W @ W.T).cpu().numpy().ravel()          # Eq. (1)
            if grams is None:
                shape = (len(PROJ_KEYS), L, G.size)
                grams = (np.lib.format.open_memmap(os.path.join(gram_dir, "grams.npy"),
                                                   mode="w+", dtype=np.float32, shape=shape)
                         if gram_dir else np.empty(shape, dtype=np.float32))
            grams[PROJ_KEYS.index(key), l] = G
        print(f"[WRP] read block {l + 1}/{L}", end="\r", flush=True)
    print()

    # Eq. (2): linear CKA between Grams, <G_i, G_j>_F accumulated in float64
    S_proj = np.zeros((L, L))
    for a in range(len(PROJ_KEYS)):
        M = np.zeros((L, L))
        for c in range(0, grams.shape[2], _CHUNK):
            X = grams[a, :, c:c + _CHUNK].astype(np.float64)
            M += X @ X.T
        n = np.sqrt(np.diag(M))
        S_proj += M / (np.outer(n, n) + EPS)
    S_proj /= len(PROJ_KEYS)
    del grams

    # Eq. (3): cosine between mean-centered projection-norm profiles
    F = norms - norms.mean(axis=0, keepdims=True)
    F /= np.linalg.norm(F, axis=1, keepdims=True) + EPS
    S_scale = F @ F.T

    S = 0.5 * (S_proj + S_scale)
    np.fill_diagonal(S, 1.0)
    return S, S_proj, S_scale


def _affinity(S):
    A = (np.asarray(S, dtype=np.float64) + 1.0) / 2.0
    np.fill_diagonal(A, 1.0)
    return A


def _eigengaps(S):
    """(d_2, d_3) of the normalized Laplacian of A = (S + 1) / 2 (Eq. 4)."""
    A = np.clip(_affinity(S), 1e-6, 1.0)
    dinv = 1.0 / np.sqrt(A.sum(axis=1))
    lam = np.sort(np.linalg.eigvalsh(np.eye(len(A)) - A * dinv[:, None] * dinv[None, :]))
    return lam[2] - lam[1], lam[3] - lam[2]


def _depth_null(S):
    """S0[i, j] = mean similarity at depth distance |i - j|, unit diagonal."""
    L = len(S)
    profile = np.array([np.diagonal(S, k).mean() for k in range(L)])
    S0 = profile[np.abs(np.subtract.outer(np.arange(L), np.arange(L)))]
    np.fill_diagonal(S0, 1.0)
    return S0


def choose_num_clusters(S):
    """Eq. (5): K = 2 if the coarse split holds most of the excess eigengap, else 4."""
    d2, d3 = _eigengaps(S)
    n2, n3 = _eigengaps(_depth_null(S))
    e2, e3 = max(d2 - n2, 0.0), max(d3 - n3, 0.0)
    rho = 1.0 if e2 + e3 <= 0.0 else e2 / (e2 + e3)
    return (2 if rho >= 0.5 else 4), float(rho)


def spectral_clusters(S, K, seed=0):
    """K clusters (lists of block indices), ordered by their shallowest block."""
    A = np.clip(_affinity(S), 0.0, 1.0)
    labels = SpectralClustering(n_clusters=K, affinity="precomputed", random_state=seed,
                                assign_labels="kmeans").fit_predict(A)
    order = list(dict.fromkeys(int(c) for c in labels))   # first appearance by depth
    return [[l for l in range(len(S)) if labels[l] == c] for c in order]


def allocate(S, clusters, num_prune, protected):
    """LoRP's two-stage redundancy allocation. Returns the sorted removal set."""
    def redundancy(l, C):            # r(l; C): mean similarity to the rest of its cluster
        others = [m for m in C if m != l]
        return float(np.mean(S[l, others])) if others else -np.inf

    def residual(R):                 # r_bar(R): mean pairwise similarity of what remains
        if len(R) < 2:
            return -np.inf
        return float(S[np.ix_(R, R)][np.triu_indices(len(R), 1)].mean())

    ranked = [sorted((l for l in C if l not in protected), key=lambda l: -redundancy(l, C))
              for C in clusters]
    nxt = [0] * len(clusters)
    removed = []

    def take(k):
        removed.append(ranked[k][nxt[k]])
        nxt[k] += 1

    # Stage 1: the most redundant eligible block of each cluster, in cluster order
    for k in range(len(clusters)):
        if len(removed) < num_prune and nxt[k] < len(ranked[k]):
            take(k)
    # Stage 2: from the cluster with the largest residual redundancy (ties -> lower index)
    while len(removed) < num_prune:
        open_k = [k for k in range(len(clusters)) if nxt[k] < len(ranked[k])]
        if not open_k:
            raise ValueError(f"only {len(removed)} eligible blocks, asked for {num_prune}")
        k = max(open_k, key=lambda k: (residual([m for m in clusters[k] if m not in removed]), -k))
        take(k)
    return sorted(removed)


def select_blocks(model, num_prune, num_clusters=None, seed=0, cache_dir=None,
                  device="cpu", low_mem=False):
    """Choose `num_prune` blocks to remove from `model` (HF id or local directory).

    Returns a dict with `removed` (sorted block indices), `K`, `rho`, `clusters`
    and the similarity matrix `S`.
    """
    ckpt = Checkpoint(model, cache_dir=cache_dir)
    L = ckpt.num_layers
    if low_mem:
        with tempfile.TemporaryDirectory(prefix="wrp_grams_") as tmp:
            S, _, _ = layer_similarity(ckpt, device=device, gram_dir=tmp)
    else:
        S, _, _ = layer_similarity(ckpt, device=device)

    K, rho = choose_num_clusters(S)
    if num_clusters:
        K = int(num_clusters)
    clusters = spectral_clusters(S, K, seed=seed)
    removed = allocate(S, clusters, num_prune, protected={0, L - 1})
    print(f"[WRP] L={L}  rho={rho:.3f}  K={K}  removed={removed}")
    return {"removed": removed, "K": K, "rho": rho, "clusters": clusters,
            "num_layers": L, "S": S}
