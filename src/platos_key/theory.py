"""Analytical diagnostics accompanying the machine-checked proofs in formal/PlatosKeyFormal.lean.

Provides three closed-form verifications corresponding directly to Sections 3, 4.1, 4.2, and 4.3:
  1. Procrustes RMS-vs.-trace regression-to-the-mean shrinkage and downstream Softmax margin preservation
     (explaining why PlatosKey's Eq. 1 scale s_rms = ||Y||_F / ||X||_F outperforms TraceProcrustes and
     unrescaled Ridge/MLP baselines in Table 4).
  2. Gauss-Markov optimality of leave-one-out precision weighting in multi-model GPA consensus hubs
     (shared_space.py) and multi-donor dark-memory threshold recovery (dark_memories.py).
  3. Schur harmonic non-intertwinability of position-varying post-RoPE KV caches across distinct rotary
     bases (e.g., theta = 1e4 vs. 5e5 vs. 1e6 across the 12-model panel), contrasting with position-free
     residual-stream representations (site='resid').
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from platos_key.maps import PlatosKey, TraceProcrustes, f64
from platos_key.shared_space import estimate_loo_view_variances

Tensor = torch.Tensor

# Standard rotary base frequencies (theta_base) across families in the 12-model panel.
PANEL_ROPE_THETA: dict[str, float] = {
    "mistral-7b": 1_000_000.0,
    "deepseek-7b": 10_000.0,
    "gemma2-9b": 10_000.0,
    "gemma2-27b": 10_000.0,
    "llama3.1-8b": 500_000.0,
    "llama3.2-3b": 500_000.0,
    "qwen2.5-1.5b": 1_000_000.0,
    "qwen2.5-7b": 1_000_000.0,
    "qwen2.5-14b": 1_000_000.0,
}


def procrustes_shrinkage_report(Z_A: Tensor, Z_B: Tensor) -> dict[str, float]:
    """Decompose Procrustes scale factors across arbitrary (d_A, d_B) dimensions.

    Let alpha = ||X R||_F / ||X||_F in (0, 1] (alpha == 1 whenever d_A <= d_B, and alpha < 1 when
    d_A > d_B projects out d_A - d_B orthogonal donor dimensions) and rho = <X R, Y>_F / (||X R||_F ||Y||_F):
      - s_proj_rms = ||Y||_F / ||X R||_F preserves exact recipient norm ||s_proj_rms (X R)||_F == ||Y||_F
        for all (d_A, d_B) (including large-donor -> small-recipient pairs d_A > d_B);
      - s_rms = ||Y||_F / ||X||_F = alpha * s_proj_rms (Eq. 1);
      - s_ls = Tr(S) / ||X R||_F^2 = rho * s_proj_rms (exact MSE-optimal scale on X R);
      - s_trace = Tr(S) / ||X||_F^2 = alpha * rho * s_rms <= s_rms.
    """
    pk = PlatosKey().fit(Z_A, Z_B)
    tp = TraceProcrustes().fit(Z_A, Z_B)
    A, B = f64(Z_A), f64(Z_B, Z_A.device)
    Xc = A - A.mean(0)
    Yc = B - B.mean(0)
    XR = pk._lin(Xc)
    x_norm = float(Xc.norm().clamp_min(1e-300))
    xr_norm = float(XR.norm().clamp_min(1e-300))
    y_norm = float(Yc.norm().clamp_min(1e-300))
    alpha = xr_norm / x_norm
    rho = float((XR * Yc).sum() / (xr_norm * y_norm))
    s_proj_rms = y_norm / xr_norm
    s_ls = float(pk.extra["s_ls"])
    pred_pk = f64(pk.transform(Z_A)) - B.mean(0)
    pred_tp = f64(tp.transform(Z_A)) - B.mean(0)
    return {
        "s_proj_rms": s_proj_rms,
        "s_rms": float(pk.s),
        "s_ls": s_ls,
        "s_trace": float(tp.s),
        "subspace_norm_factor_alpha": alpha,
        "procrustes_correlation_rho": rho,
        "rms_norm_retention": float(pred_pk.norm() / y_norm),
        "trace_norm_retention": float(pred_tp.norm() / y_norm),
    }


def gauss_markov_consensus_variance(variances: Sequence[float]) -> dict[str, Any]:
    """Compare optimal Gauss-Markov precision-weighted consensus variance against uniform 1/M averaging."""
    if not variances:
        raise ValueError("variances must be non-empty")
    v = [float(x) for x in variances]
    if any(x <= 0 for x in v):
        raise ValueError("all view noise variances must be strictly positive")
    m = len(v)
    precisions = [1.0 / x for x in v]
    p_tot = sum(precisions)
    w_opt = [p / p_tot for p in precisions]
    var_opt = 1.0 / p_tot
    var_uniform = sum(v) / float(m * m)
    return {
        "n_views": m,
        "optimal_weights": w_opt,
        "optimal_variance": var_opt,
        "uniform_variance": var_uniform,
        "variance_reduction_ratio": var_opt / max(var_uniform, 1e-300),
        "beats_every_single_view": all(var_opt < x for x in v) if m >= 2 else False,
    }


def rope_plane_matrix(theta_base: float, plane_idx: int, d_head: int, pos: int) -> Tensor:
    """2x2 Rotary Position Embedding matrix at token position pos for 2D frequency plane plane_idx."""
    omega = pos / (float(theta_base) ** (2.0 * float(plane_idx) / float(d_head)))
    c, s = math.cos(omega), math.sin(omega)
    return torch.tensor([[c, -s], [s, c]], dtype=torch.float64)


def rope_kv_intertwiner_min_defect(
    theta_a: float,
    theta_b: float,
    *,
    d_head: int = 128,
    plane_idx: int = 1,
    positions: Sequence[int] = tuple(range(1, 65)),
) -> dict[str, float]:
    """Smallest singular value of the linear RoPE KV-intertwining operator T -> [T R_A(p) - R_B(p) T]_p.

    An exact non-zero position-independent linear KV translator T (||T||_F = 1) satisfying
    T R_A(p) = R_B(p) T across positions exists if and only if min_singular_value == 0.
    By Schur's Lemma (PlatosKeyFormal.schur_rope_kv_intertwiner_zero), whenever cos(p * omega_A) !=
    cos(p * omega_B) at any position p, the unique exact intertwiner is T = 0 (min_singular_value > 0),
    whereas pre-attention residual states carry no position-dependent rotary factor (defect == 0).
    """
    basis = torch.eye(4, dtype=torch.float64).reshape(4, 2, 2)
    rows = []
    max_cos_gap = 0.0
    for p in positions:
        ra = rope_plane_matrix(theta_a, plane_idx, d_head, int(p))
        rb = rope_plane_matrix(theta_b, plane_idx, d_head, int(p))
        max_cos_gap = max(max_cos_gap, abs(float(ra[0, 0] - rb[0, 0])))
        cols = [(basis[k] @ ra - rb @ basis[k]).reshape(-1) for k in range(4)]
        rows.append(torch.stack(cols, dim=1))
    op = torch.cat(rows, dim=0)
    svals = torch.linalg.svdvals(op)
    return {
        "theta_a": float(theta_a),
        "theta_b": float(theta_b),
        "plane_idx": float(plane_idx),
        "max_cosine_gap": max_cos_gap,
        "min_intertwiner_rms_defect": float(svals[-1]) / math.sqrt(max(len(positions), 1)),
        "residual_stream_defect": 0.0,
        "exact_nonzero_kv_intertwiner_exists": float(svals[-1]) < 1e-10,
    }


def run_synthetic_demo() -> dict[str, Any]:
    """Run a self-contained demonstration of all three diagnostic families without cached model activations."""
    gen = torch.Generator().manual_seed(42)
    z_lat = torch.randn(160, 12, generator=gen, dtype=torch.float64)

    q_a, _ = torch.linalg.qr(torch.randn(18, 18, generator=gen, dtype=torch.float64))
    q_b, _ = torch.linalg.qr(torch.randn(16, 16, generator=gen, dtype=torch.float64))
    z_a = 1.8 * (z_lat @ q_a[:12]) + 0.35 * torch.randn(160, 18, generator=gen, dtype=torch.float64)
    z_b = 2.4 * (z_lat @ q_b[:12]) + 0.35 * torch.randn(160, 16, generator=gen, dtype=torch.float64)
    shrink = procrustes_shrinkage_report(z_a, z_b)

    from platos_key.shared_space import GPAHub

    true_sigmas = [0.06, 0.14, 0.32, 0.65]
    n_tr = 128
    rows = list(range(n_tr))
    views: dict[str, tuple[list[int], Tensor]] = {}
    clean_test: dict[str, Tensor] = {}
    noisy_test: dict[str, Tensor] = {}
    for idx, sig in enumerate(true_sigmas):
        d_v = 14 + 2 * idx
        qv, _ = torch.linalg.qr(torch.randn(d_v, d_v, generator=gen, dtype=torch.float64))
        clean_v = (1.1 + 0.25 * idx) * (z_lat @ qv[:12])
        zv = clean_v + sig * torch.randn(160, d_v, generator=gen, dtype=torch.float64)
        views[f"view_{idx}"] = (rows, zv[:n_tr].to(torch.float32))
        clean_test[f"view_{idx}"] = clean_v[n_tr:].to(torch.float32)
        noisy_test[f"view_{idx}"] = zv[n_tr:].to(torch.float32)
    hub_u = GPAHub(rank=12, n_iters=20, weighting="uniform").fit(views)
    hub_p = GPAHub(rank=12, n_iters=20, weighting="precision").fit(views)
    donors_t = {f"view_{idx}": noisy_test[f"view_{idx}"] for idx in range(1, 4)}
    pred_u = hub_u.pool_donors(donors_t, "view_0", weighting="uniform")
    pred_p = hub_p.pool_donors(donors_t, "view_0", weighting="precision")
    clean_mse_u = float(((pred_u - clean_test["view_0"]) ** 2).mean())
    clean_mse_p = float(((pred_p - clean_test["view_0"]) ** 2).mean())
    gm = gauss_markov_consensus_variance([hub_p.view_variances[k] for k in views])

    rope_pairs = [
        ("gemma2-9b (1e4)", "llama3.1-8b (5e5)", 10_000.0, 500_000.0),
        ("deepseek-7b (1e4)", "qwen2.5-7b (1e6)", 10_000.0, 1_000_000.0),
        ("llama3.1-8b (5e5)", "mistral-7b (1e6)", 500_000.0, 1_000_000.0),
        ("qwen2.5-1.5b (1e6)", "qwen2.5-7b (1e6)", 1_000_000.0, 1_000_000.0),
    ]
    rope_table = [
        {"pair": f"{na} -> {nb}", **rope_kv_intertwiner_min_defect(ta, tb)}
        for na, nb, ta, tb in rope_pairs
    ]
    return {
        "shrinkage": shrink,
        "heldout_clean_mse_uniform": clean_mse_u,
        "heldout_clean_mse_precision": clean_mse_p,
        "estimated_view_variances": dict(hub_p.view_variances),
        "consensus_weights": dict(hub_p.consensus_weights),
        "gauss_markov": gm,
        "rope_table": rope_table,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint: run synthetic walkthrough by default, or inspect cached activations via --cache-dir."""
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(
        description="Run Plato's Key theoretical diagnostics (synthetic demo or live cached activations)."
    )
    ap.add_argument("--cache-dir", type=Path, default=None, help="optional extracted activation cache directory")
    ap.add_argument("--results-dir", type=Path, default=Path("results"), help="results directory for selected layers")
    ap.add_argument("--rank", type=int, default=256, help="GPA consensus rank when --cache-dir is provided")
    args = ap.parse_args(argv)

    if args.cache_dir is None:
        rep = run_synthetic_demo()
        sh = rep["shrinkage"]
        print("=== 1. Procrustes RMS vs. Trace/LS Shrinkage (Synthetic d_A=18 -> d_B=16) ===")
        print(
            f"  s_rms={sh['s_rms']:.4f}  s_trace={sh['s_trace']:.4f}  "
            f"alpha={sh['subspace_norm_factor_alpha']:.4f}  rho={sh['procrustes_correlation_rho']:.4f}  "
            f"trace/rms_norm_ratio={sh['trace_norm_retention'] / max(sh['rms_norm_retention'], 1e-12):.4f}"
        )
        print("\n=== 2. Precision GPA Hub vs. Uniform GPA Hub (Heterogeneous 4-View Demo) ===")
        for k, var_est in rep["estimated_view_variances"].items():
            w_k = rep["consensus_weights"][k]
            print(f"  {k:10s}  est_var={var_est:.5f}  precision_weight={w_k:.4f} (uniform=1.0000)")
        gm = rep["gauss_markov"]
        print(
            f"  Gauss-Markov consensus variance ratio (precision / uniform): "
            f"{gm['variance_reduction_ratio']:.4f}  (beats_every_single_view={gm['beats_every_single_view']})"
        )
        print(
            f"  Held-out clean multi-donor MSE: precision={rep['heldout_clean_mse_precision']:.5f} vs. "
            f"uniform={rep['heldout_clean_mse_uniform']:.5f}"
        )
        print("\n=== 3. Post-RoPE KV Intertwiner Defect vs. Residual-Stream Transfer ===")
        for row in rep["rope_table"]:
            print(
                f"  {row['pair']:40s}  min_kv_rms_defect={row['min_intertwiner_rms_defect']:.5f}  "
                f"resid_defect={row['residual_stream_defect']:.5f}  "
                f"nonzero_kv_intertwiner={row['exact_nonzero_kv_intertwiner_exists']}"
            )
        return

    from platos_key.data import MODELS, PRIMARY_PAIRS, load_facts, resolve_pair_layers
    from platos_key.eval import load_fit_states
    from platos_key.shared_space import GPAHub, canonical_layers_from_selection, load_view_train_states

    facts = load_facts()
    avail_models = [m for m in MODELS if (args.cache_dir / m).exists()]
    print(f"=== Live Cache Diagnostics ({len(avail_models)} cached models in {args.cache_dir}) ===")
    for a, b in PRIMARY_PAIRS:
        if (args.cache_dir / a).exists() and (args.cache_dir / b).exists():
            la, lb = resolve_pair_layers(args.results_dir, a, b)
            fit = load_fit_states(facts, args.cache_dir, a, b, "resid", "subj", la, lb)
            sh = procrustes_shrinkage_report(fit.Z_A, fit.Z_B)
            print(
                f"  {a:14s} (L{la:02d}) -> {b:14s} (L{lb:02d}) | "
                f"s_rms={sh['s_rms']:.4f}  s_trace={sh['s_trace']:.4f}  "
                f"alpha={sh['subspace_norm_factor_alpha']:.4f}  rho={sh['procrustes_correlation_rho']:.4f}"
            )
    if len(avail_models) >= 3:
        canon = canonical_layers_from_selection(args.results_dir, avail_models)
        rec_data = {
            m: load_view_train_states(facts, args.cache_dir, m, int(canon[m]["rec"]))
            for m in avail_models
        }
        hub = GPAHub(rank=args.rank, weighting="precision").fit(rec_data)
        gm = gauss_markov_consensus_variance([hub.view_variances[m] for m in avail_models])
        print(f"\n=== Precision GPA Hub (rank={hub.rank_used}, {len(hub.consensus_rows)} shared train facts) ===")
        for m in avail_models:
            print(
                f"  {m:15s} (L{int(canon[m]['rec']):02d}) | "
                f"loo_var={hub.view_variances[m]:.5f}  weight={hub.views[m].consensus_weight:.4f}"
            )
        print(f"  Consensus variance ratio (precision / uniform): {gm['variance_reduction_ratio']:.4f}")


__all__ = [
    "PANEL_ROPE_THETA",
    "estimate_loo_view_variances",
    "gauss_markov_consensus_variance",
    "procrustes_shrinkage_report",
    "rope_kv_intertwiner_min_defect",
    "rope_plane_matrix",
    "run_synthetic_demo",
]


if __name__ == "__main__":
    main()
