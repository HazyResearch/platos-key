"""Generalized Procrustes Analysis (GPA) shared space and multi-hop composition (Section 4.2, Fig. 2, Table 5)."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from platos_key.chaining import ComposedMap, LRUMapCache, _fit_on_subset, centered_cosine_summary
from platos_key.data import (
    MODEL_NAMES,
    MODELS,
    Fact,
    dedupe,
    entity_key,
    load_json,
    published_pair_layers,
    render,
    require_disjoint,
)
from platos_key.extract import ActivationStore, both_recall_rows, split_rows
from platos_key.layers import mapped_key_retrieval
from platos_key.maps import LinearMap, PlatosKey, drop_outlier_rows, f64, orthogonal_procrustes, pca_basis

Tensor = torch.Tensor

# Native-recall descending order (for strong-first vs weak-first multi-hop bridge ordering).
MODEL_STRENGTH_ORDER: tuple[str, ...] = (
    "gemma2-27b",
    "llama3.1-8b",
    "gemma2-9b",
    "qwen2.5-14b",
    "mistral-7b",
    "llama3.2-3b",
    "deepseek-7b",
    "qwen2.5-7b",
    "falcon3-7b",
    "granite3.1-2b",
    "glm4-9b",
    "qwen2.5-1.5b",
)


def canonical_layers_from_selection(
    results_dir: str | Path,
    models: Sequence[str] = MODEL_NAMES,
    *,
    site: str = "resid",
    position: str = "subj",
) -> dict[str, dict[str, int]]:
    """Derive one fixed median layer per model from saved selections or published transfer_12x12.csv."""
    sel_dir = Path(results_dir) / "selection"
    rec_lists: dict[str, list[int]] = {m: [] for m in models}
    don_lists: dict[str, list[int]] = {m: [] for m in models}
    mset = set(models)
    if sel_dir.exists():
        for p in sorted(sel_dir.glob(f"*__{site}_{position}.json")):
            parts = p.name.split("__")
            if len(parts) < 3:
                continue
            a, b = parts[0], parts[1]
            if a not in mset or b not in mset:
                continue
            sel = load_json(p)
            if "causal_dev" not in sel:
                continue
            la, lb = [int(x) for x in sel["causal_dev"]["layers"]]
            don_lists[a].append(la)
            rec_lists[b].append(lb)

    if not any(rec_lists.values()):
        for (a, b), (la, lb) in published_pair_layers(Path(results_dir)).items():
            if a in mset and b in mset:
                don_lists[a].append(la)
                rec_lists[b].append(lb)

    out: dict[str, dict[str, int]] = {}
    for m in models:
        rl = sorted(rec_lists[m])
        dl = sorted(don_lists[m])
        fallback = max(1, (MODELS[m].n_layers // 3) if m in MODELS else 1)
        rec_l = int(statistics.median_low(rl)) if rl else fallback
        don_l = int(statistics.median_low(dl)) if dl else rec_l
        out[m] = {"rec": rec_l, "don": don_l}
    return out


class _HubPairMap(LinearMap):
    """Concrete LinearMap representing a composed A -> Hub -> B map."""

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "_HubPairMap":
        raise RuntimeError("_HubPairMap is constructed from a fitted GPAHub")


@dataclass
class _ViewState:
    name: str
    rows: list[int]
    row_to_pos: dict[int, int]
    mu: Tensor
    P: Tensor
    U_norm: Tensor
    rms_proj: float
    var_explained: float
    R: Optional[Tensor] = None
    scale: float = 1.0
    offset: Optional[Tensor] = None
    loo_mse: float = 0.0
    est_noise_var: float = 0.0
    consensus_weight: float = 1.0


def estimate_loo_view_variances(
    loo_mses: Sequence[float],
    *,
    variance_floor: float = 1e-4,
) -> tuple[list[float], list[float]]:
    """Invert leave-one-out view MSEs into unbiased per-view noise variances and Gauss-Markov weights.

    For M >= 3 views X_v = Z + eps_v with independent zero-mean noise of per-coordinate variance sigma_v^2,
    the expected squared residual against the uniform leave-one-out mean Y_{-v} = (1 / (M - 1)) sum_{k != v} X_k is:
        d_v = sigma_v^2 + (1 / (M - 1)^2) sum_{k != v} sigma_k^2.
    Inverting this linear system in closed form recovers:
        sigma_v^2 = ((M - 1)^2 / (M (M - 2))) * (d_v - (1 / (M (M - 1))) sum_{k=1}^M d_k).
    Clamping at variance_floor yields normalized Gauss-Markov precision weights w_v proportional to 1 / sigma_v^2
    with mean weight 1.0 across views. For M <= 2, views receive equal unit weights.
    """
    m = len(loo_mses)
    if m == 0:
        return [], []
    floor = max(float(variance_floor), 1e-12)
    if m <= 2:
        variances = [max(0.5 * float(d), floor) for d in loo_mses]
        return variances, [1.0] * m
    d_vals = [float(d) for d in loo_mses]
    baseline = sum(d_vals) / float(m * (m - 1))
    prefactor = float((m - 1) ** 2) / float(m * (m - 2))
    variances = [max(prefactor * (d - baseline), floor) for d in d_vals]
    inv_vars = [1.0 / v for v in variances]
    mean_inv = sum(inv_vars) / float(m)
    weights = [iv / max(mean_inv, 1e-30) for iv in inv_vars]
    return variances, weights


class GPAHub:
    """Missing-data Generalized Procrustes Analysis (GPA) aligning M models into one shared r-dim hub.

    Each view v gets an exact semi-orthogonal map Q_v = P_v @ R_v (Q_v^T Q_v = I_r) into a single
    consensus space Z_bar. Transfer A -> B composes through the hub as Q_A @ Q_B^T = P_A (R_A R_B^T) P_B^T
    with projected RMS scale matching s_B / s_A (reducing identically to PCAProcrustes when M = 2).

    When weighting="precision" (and M >= 3), consensus updates weight each view by its Gauss-Markov
    inverse noise variance estimated in closed form from leave-one-out residuals against the other views.
    """

    def __init__(
        self,
        rank: int = 1536,
        *,
        n_iters: int = 25,
        tol: float = 1e-7,
        weighting: str = "uniform",
        variance_floor: float = 1e-4,
    ) -> None:
        if weighting not in ("uniform", "precision"):
            raise ValueError(f"GPAHub weighting must be 'uniform' or 'precision', got {weighting!r}")
        self.rank = int(rank)
        self.n_iters = int(n_iters)
        self.tol = float(tol)
        self.weighting = str(weighting)
        self.variance_floor = float(variance_floor)
        self.rank_used: int = 0
        self.views: dict[str, _ViewState] = {}
        self.consensus_rows: list[int] = []
        self.consensus_row_to_idx: dict[int, int] = {}
        self.consensus: Optional[Tensor] = None
        self.history: list[dict[str, float]] = []

    @property
    def view_variances(self) -> dict[str, float]:
        """Estimated per-view leave-one-out noise variances in the shared GPA space."""
        return {name: float(v.est_noise_var) for name, v in self.views.items()}

    @property
    def consensus_weights(self) -> dict[str, float]:
        """Per-view consensus weights (mean 1.0 across views; inverse-variance when weighting='precision')."""
        return {name: float(v.consensus_weight) for name, v in self.views.items()}

    def fit(
        self,
        view_data: dict[str, tuple[list[int], Tensor]],
        *,
        min_models_per_fact: int = 2,
        device: torch.device | str = "cpu",
    ) -> "GPAHub":
        """Fit shared consensus and per-view orthogonal rotations in float64."""
        if len(view_data) < 2:
            raise ValueError("GPAHub requires at least 2 views")

        r = min(
            self.rank,
            *(int(Z.shape[1]) for _, Z in view_data.values()),
            *(max(1, int(Z.shape[0]) - 1) for _, Z in view_data.values()),
        )
        self.rank_used = int(r)
        dev = torch.device(device)

        views: dict[str, _ViewState] = {}
        row_counts: dict[int, int] = {}
        for name, (rows, Z_raw) in sorted(view_data.items()):
            Z = f64(Z_raw, dev)
            mu = Z.mean(0)
            Xc = Z - mu
            P, _ = pca_basis(Xc, r)
            U = Xc @ P
            rms = math.sqrt(float((U * U).sum()) / max(int(U.shape[0]), 1))
            rms = max(rms, 1e-12)
            U_norm = (U / rms).cpu()
            var_exp = float((U * U).sum() / (Xc * Xc).sum().clamp_min(1e-300))
            views[name] = _ViewState(
                name=name,
                rows=list(rows),
                row_to_pos={int(fid): i for i, fid in enumerate(rows)},
                mu=mu.cpu(),
                P=P.cpu(),
                U_norm=U_norm,
                rms_proj=rms,
                var_explained=var_exp,
            )
            for fid in rows:
                row_counts[int(fid)] = row_counts.get(int(fid), 0) + 1

        pool_rows = sorted(fid for fid, cnt in row_counts.items() if cnt >= min_models_per_fact)
        if len(pool_rows) < 2:
            raise ValueError(f"GPAHub: fewer than 2 shared training facts across views ({len(pool_rows)})")
        pool_idx = {fid: i for i, fid in enumerate(pool_rows)}
        N = len(pool_rows)

        v_local_idx: dict[str, Tensor] = {}
        v_pool_idx: dict[str, Tensor] = {}
        for name, vs in views.items():
            loc, pl = [], []
            for fid in vs.rows:
                pi = pool_idx.get(fid)
                if pi is not None:
                    loc.append(vs.row_to_pos[fid])
                    pl.append(pi)
            if len(loc) < 2:
                raise ValueError(f"GPAHub: view {name!r} has only {len(loc)} shared rows in consensus pool")
            v_local_idx[name] = torch.as_tensor(loc, dtype=torch.long)
            v_pool_idx[name] = torch.as_tensor(pl, dtype=torch.long)

        anchor = max(sorted(views), key=lambda n: (int(v_pool_idx[n].numel()), n))
        Z_bar = torch.zeros((N, r), dtype=torch.float64, device=dev)
        counts = torch.zeros((N, 1), dtype=torch.float64, device=dev)

        vs_a = views[anchor]
        vs_a.R = torch.eye(r, dtype=torch.float64)
        vs_a.scale = 1.0
        vs_a.offset = torch.zeros(r, dtype=torch.float64)
        Ua = vs_a.U_norm[v_local_idx[anchor]].to(dev)
        pa = v_pool_idx[anchor].to(dev)
        Z_bar[pa] += Ua
        counts[pa] += 1.0

        anchor_map = {int(fid): i for i, fid in enumerate(vs_a.rows)}
        for name, vs in views.items():
            if name == anchor:
                continue
            ov_v, ov_a = [], []
            for fid in vs.rows:
                if fid in anchor_map:
                    ov_v.append(vs.row_to_pos[fid])
                    ov_a.append(anchor_map[fid])
            if len(ov_v) >= 2:
                Xv = vs.U_norm[torch.as_tensor(ov_v, dtype=torch.long)].to(dev)
                Ya = vs_a.U_norm[torch.as_tensor(ov_a, dtype=torch.long)].to(dev)
                mx, my = Xv.mean(0), Ya.mean(0)
                Xc, Yc = Xv - mx, Ya - my
                R, _ = orthogonal_procrustes(Xc, Yc)
                c = float(Yc.norm() / Xc.norm().clamp_min(1e-12))
                t = my - c * (mx @ R)
                vs.R, vs.scale, vs.offset = R.cpu(), c, t.cpu()
            else:
                vs.R = torch.eye(r, dtype=torch.float64)
                vs.scale = 1.0
                vs.offset = torch.zeros(r, dtype=torch.float64)
            Uv = vs.scale * (vs.U_norm[v_local_idx[name]].to(dev) @ vs.R.to(dev)) + vs.offset.to(dev)
            pv = v_pool_idx[name].to(dev)
            Z_bar[pv] += Uv
            counts[pv] += 1.0
        Z_bar = Z_bar / counts.clamp_min(1.0)
        # Re-normalize consensus to zero mean and unit RMS so scale never drifts across iterations.
        Z_bar = Z_bar - Z_bar.mean(0)
        Z_bar = Z_bar / max(math.sqrt(float((Z_bar * Z_bar).sum()) / N), 1e-12)

        history: list[dict[str, float]] = []
        view_names = list(views.keys())
        for it in range(1, self.n_iters + 1):
            aligned_by_view: dict[str, Tensor] = {}
            unweighted_sum = torch.zeros((N, r), dtype=torch.float64, device=dev)
            unweighted_cnt = torch.zeros((N, 1), dtype=torch.float64, device=dev)
            sq_err = 0.0
            n_obs = 0
            for name in view_names:
                vs = views[name]
                loc = v_local_idx[name]
                pl = v_pool_idx[name].to(dev)
                Xv = vs.U_norm[loc].to(dev)
                Yv = Z_bar[pl]
                mx, my = Xv.mean(0), Yv.mean(0)
                Xc, Yc = Xv - mx, Yv - my
                R, _ = orthogonal_procrustes(Xc, Yc)
                c = float(Yc.norm() / Xc.norm().clamp_min(1e-12))
                t = my - c * (mx @ R)
                vs.R, vs.scale, vs.offset = R.cpu(), c, t.cpu()
                aligned = c * (Xv @ R) + t
                aligned_by_view[name] = aligned
                sq_err += float(((aligned - Yv) ** 2).sum())
                n_obs += int(Xv.shape[0])
                unweighted_sum[pl] += aligned
                unweighted_cnt[pl] += 1.0

            loo_mses: list[float] = []
            for name in view_names:
                vs = views[name]
                pl = v_pool_idx[name].to(dev)
                aligned = aligned_by_view[name]
                other_cnt = unweighted_cnt[pl] - 1.0
                valid = other_cnt.squeeze(1) > 0.5
                if bool(valid.any()):
                    y_loo = (unweighted_sum[pl][valid] - aligned[valid]) / other_cnt[valid]
                    d_v = float(((aligned[valid] - y_loo) ** 2).mean())
                else:
                    d_v = float(((aligned - Z_bar[pl]) ** 2).mean())
                vs.loo_mse = d_v
                loo_mses.append(d_v)

            est_vars, prec_weights = estimate_loo_view_variances(
                loo_mses, variance_floor=self.variance_floor
            )
            for name, ev, pw in zip(view_names, est_vars, prec_weights):
                views[name].est_noise_var = ev
                views[name].consensus_weight = pw if self.weighting == "precision" else 1.0

            if self.weighting == "precision" and len(view_names) >= 3:
                Z_new = torch.zeros((N, r), dtype=torch.float64, device=dev)
                counts_new = torch.zeros((N, 1), dtype=torch.float64, device=dev)
                for name in view_names:
                    w_v = float(views[name].consensus_weight)
                    pl = v_pool_idx[name].to(dev)
                    Z_new[pl] += w_v * aligned_by_view[name]
                    counts_new[pl] += w_v
                Z_new = Z_new / counts_new.clamp_min(1e-12)
            else:
                Z_new = unweighted_sum / unweighted_cnt.clamp_min(1.0)

            Z_new = Z_new - Z_new.mean(0)
            Z_new = Z_new / max(math.sqrt(float((Z_new * Z_new).sum()) / N), 1e-12)
            rel_delta = float((Z_new - Z_bar).norm() / Z_bar.norm().clamp_min(1e-12))
            Z_bar = Z_new
            history.append({"iter": float(it), "mse_per_row": sq_err / max(n_obs, 1), "rel_delta": rel_delta})
            if rel_delta < self.tol:
                break

        final_aligned: dict[str, Tensor] = {}
        final_sum = torch.zeros((N, r), dtype=torch.float64, device=dev)
        final_cnt = torch.zeros((N, 1), dtype=torch.float64, device=dev)
        for name, vs in views.items():
            loc = v_local_idx[name]
            pl = v_pool_idx[name].to(dev)
            Xv = vs.U_norm[loc].to(dev)
            Yv = Z_bar[pl]
            mx, my = Xv.mean(0), Yv.mean(0)
            Xc, Yc = Xv - mx, Yv - my
            R, _ = orthogonal_procrustes(Xc, Yc)
            c = float(Yc.norm() / Xc.norm().clamp_min(1e-12))
            t = my - c * (mx @ R)
            vs.R, vs.scale, vs.offset = R.cpu(), c, t.cpu()
            al = c * (Xv @ R) + t
            final_aligned[name] = al
            final_sum[pl] += al
            final_cnt[pl] += 1.0

        final_loo: list[float] = []
        for name in view_names:
            pl = v_pool_idx[name].to(dev)
            al = final_aligned[name]
            other_cnt = final_cnt[pl] - 1.0
            valid = other_cnt.squeeze(1) > 0.5
            if bool(valid.any()):
                y_loo = (final_sum[pl][valid] - al[valid]) / other_cnt[valid]
                d_v = float(((al[valid] - y_loo) ** 2).mean())
            else:
                d_v = float(((al - Z_bar[pl]) ** 2).mean())
            views[name].loo_mse = d_v
            final_loo.append(d_v)
        est_vars, prec_weights = estimate_loo_view_variances(final_loo, variance_floor=self.variance_floor)
        for name, ev, pw in zip(view_names, est_vars, prec_weights):
            views[name].est_noise_var = ev
            views[name].consensus_weight = pw if self.weighting == "precision" else 1.0

        self.views = views
        self.consensus_rows = pool_rows
        self.consensus_row_to_idx = pool_idx
        self.consensus = Z_bar.cpu()
        self.history = history
        return self

    def encode_to_hub(self, src_view: str | _ViewState, Z_src: Tensor) -> Tensor:
        """Map raw hidden states from src_view into the shared r-dim consensus hub in float64."""
        va = self.views[src_view] if isinstance(src_view, str) else src_view
        assert va.R is not None and va.offset is not None
        X = f64(Z_src)
        dev = X.device
        factor = float(va.scale / max(va.rms_proj, 1e-12))
        return factor * (((X - va.mu.to(dev)) @ va.P.to(dev)) @ va.R.to(dev)) + va.offset.to(dev)

    def decode_from_hub(self, dst_view: str | _ViewState, H_hub: Tensor) -> Tensor:
        """Decode r-dim consensus hub states back into dst_view's native hidden space in float32."""
        vb = self.views[dst_view] if isinstance(dst_view, str) else dst_view
        assert vb.R is not None and vb.offset is not None
        H = f64(H_hub)
        dev = H.device
        inv_factor = float(vb.rms_proj / max(vb.scale, 1e-12))
        out = vb.mu.to(dev) + inv_factor * (((H - vb.offset.to(dev)) @ vb.R.to(dev).T) @ vb.P.to(dev).T)
        return out.float()

    def pool_donors(
        self,
        donor_states: dict[str, Tensor],
        dst_view: str | _ViewState,
        *,
        weighting: Optional[str] = None,
    ) -> Tensor:
        """Pool multiple donor hidden states in the consensus hub and decode into dst_view.

        With a single donor {A: Z_A}, matches make_pair_map(A, dst_view).transform(Z_A) to machine precision.
        With multiple donors and weighting='precision', weights each donor by its Gauss-Markov precision
        1 / sigma_a^2 estimated from leave-one-out hub residuals.
        """
        if not donor_states:
            raise ValueError("pool_donors requires at least one donor tensor")
        mode = self.weighting if weighting is None else str(weighting)
        if mode not in ("uniform", "precision"):
            raise ValueError(f"pool_donors weighting must be 'uniform' or 'precision', got {mode!r}")
        first = next(iter(donor_states.values()))
        dev = first.device
        n_rows = int(first.shape[0]) if first.dim() == 2 else 1
        H_sum: Optional[Tensor] = None
        w_tot = 0.0
        for name, Z_d in donor_states.items():
            if (int(Z_d.shape[0]) if Z_d.dim() == 2 else 1) != n_rows:
                raise ValueError("pool_donors: all donor tensors must have identical row counts")
            va = self.views[name]
            if mode == "precision":
                w = 1.0 / max(float(va.est_noise_var), self.variance_floor, 1e-12)
            else:
                w = 1.0
            H_d = self.encode_to_hub(va, Z_d.to(dev))
            H_sum = (w * H_d) if H_sum is None else (H_sum + w * H_d)
            w_tot += w
        assert H_sum is not None
        out = self.decode_from_hub(dst_view, H_sum / max(w_tot, 1e-30))
        return out.to(first.device)

    def make_pair_map(
        self,
        src_view: str | _ViewState,
        dst_view: str | _ViewState,
        *,
        tag: str,
    ) -> LinearMap:
        """Construct the composed hub map A -> Hub -> B as a standard LinearMap."""
        va = self.views[src_view] if isinstance(src_view, str) else src_view
        vb = self.views[dst_view] if isinstance(dst_view, str) else dst_view
        assert va.R is not None and vb.R is not None and va.offset is not None and vb.offset is not None
        # phi_A(z) = (c_A / rms_A) (z - mu_A) P_A R_A + t_A
        # phi_B^{-1}(h) = mu_B + (rms_B / c_B) (h - t_B) R_B^T P_B^T
        eff_scale = float((va.scale / max(va.rms_proj, 1e-12)) * (vb.rms_proj / max(vb.scale, 1e-12)))
        shift_B = (vb.rms_proj / max(vb.scale, 1e-12)) * ((va.offset - vb.offset) @ vb.R.T @ vb.P.T)
        m = _HubPairMap()
        m.name = tag
        m.mu_A = va.mu
        m.mu_B = vb.mu + shift_B
        m.P_A = va.P
        m.P_B = vb.P
        m.R_core = va.R @ vb.R.T
        m.s = eff_scale
        m.extra = {
            "rank_used": self.rank_used,
            "src_view": va.name,
            "dst_view": vb.name,
            "src_var_explained": va.var_explained,
            "dst_var_explained": vb.var_explained,
        }
        return m


def load_view_train_states(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    model_name: str,
    layer: int,
    *,
    site: str = "resid",
    position: str = "subj",
    outliers: str = "drop",
) -> tuple[list[int], Tensor]:
    """Load deduplicated, outlier-filtered training activations for one (model, layer)."""
    store = ActivationStore(cache_dir, model_name)
    nat = store.native()["correct"].bool()
    train_ok = [r for r in split_rows(cache_dir, "train") if bool(nat[r])]
    raw_rows = dedupe(facts, train_ok, position)
    Z = store.load(site, position, layer, raw_rows)
    if outliers == "drop" and len(raw_rows) >= 5:
        keep_idx, _ = drop_outlier_rows(Z, name=f"{model_name}@L{layer}")
        raw_rows = [raw_rows[i] for i in keep_idx]
        Z = Z[torch.as_tensor(keep_idx, dtype=torch.long)]
    return raw_rows, Z


def split_train_k_way_by_subject(
    facts: Sequence[Fact],
    train_rows: Sequence[int],
    k: int,
    seed: int = 0,
) -> list[list[int]]:
    """Partition train_rows into k strictly subject-disjoint buckets (0 shared facts or subjects)."""
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    subjects = sorted({entity_key(facts[i].subject) for i in train_rows})
    rng = random.Random(f"multihop_disjoint_k{k}:{seed}")
    rng.shuffle(subjects)
    subj_buckets = [set(subjects[j::k]) for j in range(k)]
    buckets = [[i for i in train_rows if entity_key(facts[i].subject) in sb] for sb in subj_buckets]
    require_disjoint(**{f"stage_{j}": b for j, b in enumerate(buckets)})
    return buckets


def build_multihop_trajectories(models: Sequence[str] = MODEL_NAMES) -> list[dict[str, Any]]:
    """Build 12 cross-family (A, C) trajectories (1 per donor & 1 per recipient) with strong-first and weak-first bridges."""
    ordered = [m for m in MODEL_STRENGTH_ORDER if m in models] + [m for m in models if m not in MODEL_STRENGTH_ORDER]
    n = len(ordered)
    if n < 3:
        raise ValueError("multihop requires at least 3 models")

    remaining_donors = list(ordered)
    pairs: list[tuple[str, str]] = []
    for rec in ordered:
        fam_rec = MODELS[rec].family if rec in MODELS else rec
        cand = next((d for d in remaining_donors if d != rec and (MODELS[d].family if d in MODELS else d) != fam_rec), None)
        if cand is None:
            cand = next(d for d in remaining_donors if d != rec)
        remaining_donors.remove(cand)
        pairs.append((cand, rec))

    trajs: list[dict[str, Any]] = []
    for A, C in pairs:
        strong_bridges = [m for m in ordered if m not in (A, C)]
        weak_bridges = list(reversed(strong_bridges))
        trajs.append({
            "donor": A,
            "recipient": C,
            "strong_first_bridges": strong_bridges,
            "weak_first_bridges": weak_bridges,
        })
    return trajs


def fit_multihop_maps(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    A: str,
    C: str,
    bridges: Sequence[str],
    canon_rec_layers: dict[str, int],
    *,
    site: str = "resid",
    position: str = "subj",
    outliers: str = "drop",
    seed: int = 0,
    device: torch.device | str = "cpu",
    prefix: str = "strong",
    include_disjoint_ks: Sequence[int] = (),
    map_cache: Optional[LRUMapCache] = None,
) -> tuple[dict[str, LinearMap | ComposedMap], dict[str, Any]]:
    """Fit direct (k=1) and composed k-hop (k=2..len(bridges)+1) maps for fixed (A, C) at canonical layers."""
    all_train = split_rows(cache_dir, "train")
    full_set = set(all_train)
    la, lc = int(canon_rec_layers[A]), int(canon_rec_layers[C])

    maps_out: dict[str, LinearMap | ComposedMap] = {}
    meta: dict[str, Any] = {"donor": A, "recipient": C, "bridges": list(bridges), "hops": {}}

    direct_ac, _ = _fit_on_subset(
        facts, cache_dir, A, C, full_set, site, position, la, lc,
        outliers=outliers, device=device, cache_key=("full", A, C, la, lc), map_cache=map_cache,
    )
    maps_out[f"{prefix}_hop1_direct"] = direct_ac

    prefix_stages: list[PlatosKey] = []
    prev = A
    for hop_k in range(2, len(bridges) + 2):
        nxt = bridges[hop_k - 2]
        l_prev, l_nxt = int(canon_rec_layers[prev]), int(canon_rec_layers[nxt])
        stage_in, _ = _fit_on_subset(
            facts, cache_dir, prev, nxt, full_set, site, position, l_prev, l_nxt,
            outliers=outliers, device=device, cache_key=("full", prev, nxt, l_prev, l_nxt), map_cache=map_cache,
        )
        prefix_stages.append(stage_in)
        stage_close, _ = _fit_on_subset(
            facts, cache_dir, nxt, C, full_set, site, position, l_nxt, lc,
            outliers=outliers, device=device, cache_key=("full", nxt, C, l_nxt, lc), map_cache=map_cache,
        )
        tag = f"{prefix}_hop{hop_k}"
        maps_out[tag] = ComposedMap([*prefix_stages, stage_close], custom_tag=tag)
        meta["hops"][tag] = [A, *bridges[: hop_k - 1], C]
        prev = nxt

    for dk in include_disjoint_ks:
        if dk < 2 or dk > len(bridges) + 1:
            continue
        nodes = [A, *bridges[: dk - 1], C]
        buckets = split_train_k_way_by_subject(facts, all_train, dk, seed=seed)
        stages = []
        stage_counts = []
        for j in range(dk):
            u, v = nodes[j], nodes[j + 1]
            lu, lv = int(canon_rec_layers[u]), int(canon_rec_layers[v])
            st_map, kept = _fit_on_subset(
                facts, cache_dir, u, v, set(buckets[j]), site, position, lu, lv,
                outliers=outliers, device=device,
            )
            stages.append(st_map)
            stage_counts.append(len(kept))
        tag = f"disjoint_hop{dk}"
        maps_out[tag] = ComposedMap(stages, custom_tag=tag)
        meta["hops"][tag] = {"path": nodes, "stage_fit_counts": stage_counts, "shared_subjects": 0}

    test_dedup = dedupe(facts, both_recall_rows(cache_dir, [A, C], "test"), position)
    geom: dict[str, Any] = {}
    if test_dedup:
        test_gal_ids = dedupe(facts, split_rows(cache_dir, "test"), position)
        gal_key = (lambda fid: render(facts[fid]).prefix) if position == "subj" else (lambda fid: fid)
        row_of = {gal_key(fid): i for i, fid in enumerate(test_gal_ids)}
        true_idx = torch.as_tensor([row_of[gal_key(fid)] for fid in test_dedup], dtype=torch.long, device=device)
        ZA = ActivationStore(cache_dir, A).load(site, position, la, test_dedup).to(device)
        galC = ActivationStore(cache_dir, C).load(site, position, lc, test_gal_ids).to(device)
        assert direct_ac.mu_B is not None
        p_direct = direct_ac.transform(ZA)
        for tag, mp in maps_out.items():
            pred = mp.transform(ZA)
            geom[tag] = {
                "cos_vs_direct": centered_cosine_summary(pred, p_direct, direct_ac.mu_B)["mean"],
                "retrieval_top1": mapped_key_retrieval(pred, galC, true_idx, direct_ac.mu_B)["top1"],
            }
    meta["geometry"] = geom
    return maps_out, meta
