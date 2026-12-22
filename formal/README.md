# Precision GPA Consensus, Theory Diagnostics, & Lean 4 Proofs

This directory contains a standalone, zero-dependency **Lean 4** (`leanprover/lean4:v4.29.0`) formalization of three structural theorems accompanying *Plato's Key: The Shared Geometry of Language Models* (`arXiv:2612.33762`), paired with numerical diagnostics in [`src/platos_key/theory.py`](../src/platos_key/theory.py) and precision-weighted consensus / multi-donor pooling in [`src/platos_key/shared_space.py`](../src/platos_key/shared_space.py).

---

## Quickstart Guide

### 1. Run the Theory & Diagnostic Walkthrough (No Cached Models Needed)

Run `platos_key.theory` directly to execute a self-contained 1-second verification of Procrustes RMS-vs-trace shrinkage, 4-view heterogeneous-noise `GPAHub(weighting="precision")` vs. `"uniform"`, and post-RoPE KV intertwiner collapse across the panel's rotary bases (`10^4`, `5e5`, `10^6`):

```bash
python -m platos_key.theory
```

If you have extracted activations (`$PLATOS_KEY_CACHE_DIR`), pass `--cache-dir` to print live pairwise `s_rms` / `s_trace` / `alpha` / `rho` decompositions and all 12 models' estimated leave-one-out (`LOO`) noise variances and optimal consensus weights:

```bash
python -m platos_key.theory --cache-dir "$PLATOS_KEY_CACHE_DIR" --results-dir results --rank 256
```

### 2. Evaluate the 12-Model Precision-Weighted GPA Shared Space

`evaluate.py` forwards extra flags to `scripts/shared_space.py`. Passing `--weighting precision` fits the Gauss–Markov inverse-variance consensus hub and writes results side-by-side into `<results-dir>/gpa_hub_precision/` (leaving `<results-dir>/gpa_hub/` untouched for direct comparison):

```bash
python evaluate.py --experiment shared-space --cache-dir "$PLATOS_KEY_CACHE_DIR" --results-dir out --weighting precision
```

Inspect `<results-dir>/gpa_hub_precision/hub_fit_summary.json` to compare per-model `view_variances`, `consensus_weights`, and `var_explained` across ranks (`256, 512, 1024, 1536`).

### 3. Fit Precision GPA & Pool Multiple Donors in Python (e.g., for Dark-Memory Recovery)

```python
from platos_key.shared_space import GPAHub
from platos_key.theory import procrustes_shrinkage_report, rope_kv_intertwiner_min_defect

# 1. Fit an inverse-variance precision-weighted shared GPA hub across M >= 3 models
#    Each entry maps model_name -> (fact_row_ids, hidden_states_tensor);
#    weighting="uniform" remains the default for exact backwards compatibility.
hub = GPAHub(rank=256, weighting="precision").fit({
    "qwen2.5-14b": (train_rows, Z_train_qwen),
    "gemma2-27b":  (train_rows, Z_train_gemma),
    "llama3.1-8b": (train_rows, Z_train_llama8),
    "llama3.2-3b": (train_rows, Z_train_llama3),
})

print("Estimated LOO view noise variances:", hub.view_variances)
print("Optimal Gauss-Markov weights:", hub.consensus_weights)

# 2. Single-donor -> recipient composed Plato's Key map through the precision hub
map_qwen_to_llama3 = hub.make_pair_map("qwen2.5-14b", "llama3.2-3b")
z_hat_single = map_qwen_to_llama3.transform(Z_test_qwen)

# 3. Multi-donor pooling into recipient space (automatically weights active donors by 1 / sigma_m^2
#    and energy-matches in the recipient frame — ideal for zero-shot dark-memory recovery)
z_hat_pooled = hub.pool_donors(
    donor_states={
        "qwen2.5-14b": Z_test_qwen,
        "gemma2-27b":  Z_test_gemma,
        "llama3.1-8b": Z_test_llama8,
    },
    recipient="llama3.2-3b",
)

# 4. Inspect RMS-vs-MSE shrinkage and RoPE KV vs. residual-stream intertwiner defect
print(procrustes_shrinkage_report(Z_train_qwen, Z_train_llama3))
print(rope_kv_intertwiner_min_defect(theta_a=10_000.0, theta_b=1_000_000.0))
```

---

## Building & Verifying the Lean 4 Proofs

Requires [Elan / Lean 4](https://lean-lang.org/lean4/doc/setup.html). No external Lean packages (no Mathlib download) are required:

```bash
cd formal
lake build
```

All theorems in [`PlatosKeyFormal.lean`](PlatosKeyFormal.lean) compile in ~1 second with **zero `sorry`s** and **zero custom axioms** (`#print axioms` verifies standard Lean core `[propext, Classical.choice, Quot.sound]` only).

## Summary of Formalized Theorems (`PlatosKeyFormal.lean`)

1. **Why Eq. (1) RMS Scaling (`s_rms`) Outperforms Least-Squares Scaling (`s_trace`) & Unrescaled Regressions (Table 4)**
   - `platos_key_rms_norm_exact_vs_ls_shrinkage`: Proves that while classical trace Procrustes scale $s_{\text{trace}} = \langle X R, Y\rangle_F / \|X\|_F^2$ minimizes Euclidean MSE, imperfect cross-model alignment ($\rho < 1$) strictly shrinks transferred activation norm ($\|s_{\text{trace}} X R\|_F^2 = \rho^2 \|Y\|_F^2 < \|Y\|_F^2$), whereas Eq. (1) scale $s_{\text{rms}} = \|Y\|_F / \|X\|_F$ preserves exact recipient energy.
   - `ls_shrinkage_inverts_argmax_and_starves_softmax` & `rms_scale_strictly_improves_target_logit_and_softmax`: Proves that under recipient RMSNorm + linear readout, correlation shrinkage ($\rho^2 < 1$) strictly attenuates target logit margins and Softmax probabilities (and inverts greedy `argmax` whenever $\rho < m_{\text{comp}} / m_{\text{target}}$).

2. **Multi-Model `GPAHub` Leave-One-Out Variance Inversion, Gauss–Markov Consensus Optimality, & Dark-Memory Recovery (Sections 4.2 & 4.3)**
   - `leave_one_out_variance_inversion_exact`: Proves that for any $M \ge 3$ independent views with noise variances $(\sigma_1^2, \dots, \sigma_M^2)$, the closed-form leave-one-out linear estimator in `shared_space.py:estimate_loo_view_variances` recovers $\sigma_m^2$ identically for every model.
   - `gauss_markov_precision_consensus_global_optimum`: Proves the exact consensus-variance decomposition $\sum_m w_m^2 \sigma_m^2 = P_{\text{tot}}^{-1} + \sum_m \sigma_m^2 (w_m - w_m^*)^2$, showing that multi-model consensus strictly beats *every* individual donor model ($P_{\text{tot}}^{-1} < \sigma_m^2$ for all $m$ when $M \ge 2$) and that `GPAHub(weighting="precision")` strictly reduces variance below uniform $1/M$ averaging whenever view noise variances differ.
   - `multi_donor_consensus_recovers_dark_memory`: Proves zero-shot dark-memory threshold recovery (`dark_memories.py`) via multi-donor hub pooling (`GPAHub.pool_donors`) without modifying recipient weights.

3. **Why Residual-Stream Alignment (`site="resid"`) Succeeds Where Direct Post-RoPE KV-Cache Translation Fails**
   - `schur_post_rope_kv_intertwiner_trivial`: Proves via Schur's Lemma on 2D rotary planes that whenever two models have distinct rotary cosines $\cos(p\omega_A) \neq \cos(p\omega_B)$ at any position $p$ (e.g., rotary bases $\theta \in \{10^4, 5\times 10^5, 10^6\}$ across the 12-model panel), the **only** position-independent linear post-RoPE KV translator $T$ satisfying $T R_A(p) = R_B(p) T$ is $T = 0$.
   - `residual_stream_platos_key_position_invariant`: Proves that pre-attention residual-stream hidden states (`site="resid"`, Eq. 1) carry no rotary position entanglement and preserve scaled centered inner products identically across sequence positions.
