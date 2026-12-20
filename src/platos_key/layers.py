"""Attention-knockout windows, validation layer selection, and similarity baselines (Section 4.1, Appendix A)."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import logging
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from platos_key.data import (
    DEFAULT_KEY_BANDS,
    RECIPIENT_LAYER_WINDOWS,
    Fact,
    dedupe,
    load_json,
    render,
    require_disjoint,
    sample_rows,
    subject_representatives,
)
from platos_key.extract import (
    ActivationStore,
    AttentionKnockout,
    EncodedPrompt,
    answer_ids_in_context,
    assert_finite,
    both_recall_rows,
    encode_prompt,
    forward,
    length_sorted_batches,
    make_batch,
    num_layers,
    pad_id,
    split_leading_space,
    split_rows,
)
from platos_key.maps import PlatosKey, drop_outlier_rows, svd_checked

log = logging.getLogger("platos_key")
Tensor = torch.Tensor


def _informative_offsets(content_seqs: Sequence[Sequence[int]], groups: Sequence[str], min_share: float = 0.5) -> list[int]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    mode: dict[tuple[str, int], tuple[int, float]] = {}
    for g, rows in by.items():
        depth = max(len(content_seqs[i]) for i in rows)
        for p in range(depth):
            toks = [content_seqs[i][p] for i in rows if len(content_seqs[i]) > p]
            t, c = Counter(toks).most_common(1)[0]
            mode[(g, p)] = (t, c / len(toks))
    out: list[int] = []
    for seq, g in zip(content_seqs, groups):
        j = 0
        while j < len(seq) - 1 and seq[j] == mode[(g, j)][0] and mode[(g, j)][1] >= min_share:
            j += 1
        out.append(j)
    return out


def answer_probe_prompts(
    tok: Any,
    encs: Sequence[EncodedPrompt],
    answers: Sequence[str],
    groups: Optional[Sequence[str]] = None,
) -> tuple[list[EncodedPrompt], Tensor]:
    leads, contents = [], []
    for e, a in zip(encs, answers):
        lead, content = split_leading_space(tok, answer_ids_in_context(tok, e.prompt.text, a))
        if not content:
            raise ValueError(f"answer {a!r} produced no content tokens")
        leads.append(list(lead))
        contents.append(list(content))
    offs = _informative_offsets(contents, groups) if groups is not None else [0] * len(encs)
    out, tgt = [], []
    for e, lead, content, j in zip(encs, leads, contents, offs):
        ids = list(e.input_ids) + lead + content[:j]
        out.append(
            dataclasses.replace(
                e,
                input_ids=ids,
                last_idx=len(ids) - 1,
                query_start=e.last_idx if e.query_start < 0 else e.query_start,
            )
        )
        tgt.append(int(content[j]))
    return out, torch.as_tensor(tgt, dtype=torch.long)


def default_knockout_window(n_layers: int) -> int:
    w = 9 if n_layers >= 28 else max(1, round(9 * n_layers / 28))
    return w if w % 2 == 1 else w - 1


def _layer_window(center: int, width: int, n_layers: int) -> list[int]:
    h = width // 2
    return list(range(max(1, center - h), min(n_layers, center + h) + 1))


def _last_to_span(offsets: Tensor, encs: Sequence[EncodedPrompt], idx: Sequence[int], span: str, T: int) -> Tensor:
    blocked = torch.zeros(len(idx), T, T, dtype=torch.bool)
    for j, i in enumerate(idx):
        off = int(offsets[j])
        qs = encs[i].prediction_positions()
        keys = None if span == "last" else encs[i].span(span)
        for q in qs:
            for p in ([q] if keys is None else keys):
                blocked[j, off + q, off + p] = True
    return blocked


@torch.no_grad()
def circuit_report(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    rows: Sequence[int],
    *,
    batch_size: int = 64,
    device: torch.device | str = "cuda",
    window: Optional[int] = None,
) -> dict[str, Any]:
    """Measure last-to-subject attention knockout impact across all layers."""
    L = num_layers(model)
    w = default_knockout_window(L) if window is None else window
    rels = [facts[r].relation for r in rows]
    base_encs = [encode_prompt(tok, render(facts[r])) for r in rows]
    encs, targets = answer_probe_prompts(tok, base_encs, [facts[r].object for r in rows], groups=rels)
    centers = list(range(1, L + 1))
    n = len(encs)
    base_lp = torch.full((n,), float("nan"), dtype=torch.float64)
    dlogprob = torch.full((L, n), float("nan"), dtype=torch.float64)
    pad = pad_id(tok)

    def prefill_lp(batch, tgt: Tensor, hooks: Sequence[Any]) -> Tensor:
        with contextlib.ExitStack() as stack:
            for h in hooks:
                stack.enter_context(h)
            out = forward(
                model,
                dict(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    position_ids=batch.position_ids,
                    use_cache=False,
                ),
                1,
            )
        logits = out.logits[:, -1].float()
        assert_finite(logits, "knockout prefill logits")
        return torch.log_softmax(logits, dim=-1).gather(1, tgt.to(logits.device)[:, None])[:, 0].double().cpu()

    for idx in length_sorted_batches([e.length for e in encs], batch_size):
        batch = make_batch([encs[i].input_ids for i in idx], pad, device)
        sel = torch.as_tensor(idx, dtype=torch.long)
        tgt = targets[sel]
        b = prefill_lp(batch, tgt, [])
        base_lp[sel] = b
        blocked = _last_to_span(batch.offsets.cpu(), encs, idx, "subj_all", batch.seq_len).to(device)
        for ci, c in enumerate(centers):
            ko = AttentionKnockout(model, _layer_window(c, w, L), blocked, batch.seq_len)
            dlogprob[ci, sel] = prefill_lp(batch, tgt, [ko]) - b

    return {
        "n": n,
        "L": L,
        "window": w,
        "attention_knockout": {
            "window": w,
            "centers": centers,
            "subj_all": {"dlogprob": {"global": dlogprob.nanmean(dim=-1).tolist()}},
        },
    }


def extraction_window(report: dict[str, Any], frac: float = 0.5) -> Optional[dict[str, Any]]:
    ko = report["attention_knockout"]
    cs = [int(c) for c in ko["centers"]]
    d = [float(x) for x in ko["subj_all"]["dlogprob"]["global"]]
    if not d:
        return None
    i = min(range(len(d)), key=lambda j: d[j])
    peak = d[i]
    if not peak < 0:
        return None
    lo = hi = i
    while lo > 0 and d[lo - 1] <= frac * peak:
        lo -= 1
    while hi < len(d) - 1 and d[hi + 1] <= frac * peak:
        hi += 1
    return {"lo": cs[lo], "peak": cs[i], "hi": cs[hi], "peak_dlogprob": peak, "frac": frac}


def patch_bands(report: dict[str, Any], frac: float = 0.5) -> Optional[dict[str, Any]]:
    w = extraction_window(report, frac)
    if w is None:
        return None
    L = int(report["L"])
    return {"subj": [1, max(1, w["lo"] - 1)], "last": [min(w["lo"], L - 1), L - 1], "window": w, "L": L}


def resolve_key_band(model_name: str, cache_dir: Path, results_dir: Optional[Path] = None, frac: float = 0.5) -> list[int]:
    """Return candidate key layers [lo..hi] from circuit report, default table, or cached layers."""
    store = ActivationStore(cache_dir, model_name)
    L = int(store.meta()["n_layers"])
    cached = [l for l in store.layers("resid") if 1 <= l < L]
    if results_dir is not None:
        circ = results_dir / "circuit" / f"{model_name}.json"
        if circ.exists():
            bands = patch_bands(load_json(circ), frac)
            if bands is not None:
                lo, hi = bands["subj"]
                in_band = [l for l in cached if lo <= l <= hi]
                if in_band:
                    return in_band
    if model_name in DEFAULT_KEY_BANDS:
        lo, hi = DEFAULT_KEY_BANDS[model_name]
        in_band = [l for l in cached if lo <= l <= hi]
        if in_band:
            return in_band
    return cached


def recipient_search_layers(
    model_name: str,
    cache_dir: Path,
    results_dir: Optional[Path] = None,
    *,
    use_layer_window: bool = True,
) -> list[int]:
    """Return candidate recipient key layers, optionally restricted to the early-to-middle search window."""
    band = resolve_key_band(model_name, cache_dir, results_dir)
    if use_layer_window and model_name in RECIPIENT_LAYER_WINDOWS:
        lo, hi = RECIPIENT_LAYER_WINDOWS[model_name]
        narrow = [l for l in band if lo <= l <= hi]
        if narrow:
            return narrow
    return band


@torch.no_grad()
def mapped_key_retrieval(pred: Tensor, gallery: Tensor, true_index: Tensor, center: Tensor, chunk: int = 1024) -> dict[str, Any]:
    """Centered cosine retrieval@1 of mapped validation keys against the recipient gallery."""
    dev = pred.device
    p = pred.to(dev).double() - center.double().to(dev)
    g = gallery.double().to(dev) - center.double().to(dev)
    t = true_index.to(dev).long()
    N, nq = g.shape[0], p.shape[0]
    g_uni, g_inv = torch.unique(g, dim=0, return_inverse=True)
    p = torch.nn.functional.normalize(p, dim=1)
    g_uni = torch.nn.functional.normalize(g_uni, dim=1)
    ranks = torch.empty(nq, dtype=torch.long, device=dev)
    for s in range(0, nq, chunk):
        sims = (p[s : s + chunk] @ g_uni.T)[:, g_inv]
        own = sims.gather(1, t[s : s + chunk, None])
        ranks[s : s + chunk] = (sims >= own).sum(1) - 1
    return {"N": N, "n_queries": nq, "top1": float((ranks < 1).double().mean()) if nq else float("nan")}


def select_layers_causal_dev(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: str | Path,
    A: str,
    B: str,
    LA: Sequence[int],
    LB: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    outliers: str = "drop",
    n_dev: int = 300,
    batch_size: int = 64,
    search_max_new_tokens: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    """Select optimal (l_A, l_B) on validation prompts, fitting each cell's Procrustes map once."""
    from platos_key.eval import Condition, build_contexts, evaluate_conditions

    cache_dir = Path(cache_dir)
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    fit_raw = dedupe(facts, both_recall_rows(cache_dir, [A, B], "train"), position)
    dev_dedup = dedupe(facts, both_recall_rows(cache_dir, [A, B], "dev"), position)
    dev_eval_rows = sample_rows(both_recall_rows(cache_dir, [A, B], "dev"), n_dev, seed, "devsel")
    require_disjoint(fit=fit_raw, dev=dev_dedup)
    require_disjoint(fit=fit_raw, dev_eval=dev_eval_rows)

    rec_ok = sb.native()["correct"]
    ctx = build_contexts(facts, dev_eval_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "dev"), seed)
    if not ctx.rows:
        raise ValueError(f"{A}->{B}: no eligible validation contexts")

    fitA = {la: sa.load(site, position, la, fit_raw).to(device) for la in LA}
    fitB = {lb: sb.load(site, position, lb, fit_raw).to(device) for lb in LB}
    devA_ret = {la: sa.load(site, position, la, dev_dedup).to(device) for la in LA}
    devA_swap = {la: sa.load(site, position, la, ctx.rows).to(device) for la in LA}

    dev_split_all = dedupe(facts, split_rows(cache_dir, "dev"), position)
    gal_key = (lambda fid: render(facts[fid]).prefix) if position == "subj" else (lambda fid: fid)
    row_of = {gal_key(fid): i for i, fid in enumerate(dev_split_all)}
    gal_true = torch.as_tensor([row_of[gal_key(fid)] for fid in dev_dedup], dtype=torch.long, device=device)
    galB = {lb: sb.load(site, position, lb, dev_split_all).to(device) for lb in LB}

    candidates: list[dict[str, Any]] = []
    for la, lb in itertools.product(LA, LB):
        XA, XB = fitA[la], fitB[lb]
        n_dropped = 0
        if outliers == "drop":
            keep, rep = drop_outlier_rows(XA, XB, name=f"{A}->{B} L{la}->L{lb}")
            n_dropped = int(rep["n_dropped"])
            if n_dropped:
                idx = torch.as_tensor(keep, dtype=torch.long, device=XA.device)
                XA, XB = XA[idx], XB[idx]
        pk = PlatosKey().fit(XA, XB)
        assert pk.mu_B is not None
        ret = mapped_key_retrieval(pk.transform(devA_ret[la]), galB[lb], gal_true, pk.mu_B)
        res = evaluate_conditions(
            model,
            tok,
            facts,
            ctx,
            [Condition("map:rotation", "map", pk)],
            donor_states=devA_swap[la],
            donor_rows=ctx.rows,
            own_states=devA_swap[la][:, :0],
            site=site,
            layer=lb,
            batch_size=batch_size,
            max_new_tokens=search_max_new_tokens,
            device=device,
            position=position,
            keep_rows=False,
        )
        acc = float(res["conditions"]["map:rotation"]["correct"]["acc"])
        candidates.append(
            {
                "layers": [int(la), int(lb)],
                "dev_patch_acc": acc,
                "n_dev": int(res["n_rows"]),
                "offline_dev_top1": float(ret["top1"]),
                "s": float(pk.s),
                "n_dropped": n_dropped,
            }
        )

    ranked = sorted(candidates, key=lambda c: (-c["offline_dev_top1"], c["layers"]))
    for rank, cell in enumerate(ranked):
        cell["offline_rank"] = rank
    best = min(
        ranked,
        key=lambda c: (-c["dev_patch_acc"], -(c["offline_dev_top1"] if math.isfinite(c["offline_dev_top1"]) else -1.0), c["offline_rank"]),
    )
    return {
        "donor": A,
        "recipient": B,
        "site": site,
        "position": position,
        "layers_A": [int(l) for l in LA],
        "layers_B": [int(l) for l in LB],
        "search_max_new_tokens": search_max_new_tokens,
        "causal_dev": {
            "criterion": "dev patch accuracy (ties -> dev retrieval@1 -> offline rank)",
            "layers": best["layers"],
            "dev_rows": len(ctx.rows),
            "candidates": ranked,
        },
    }


def _preprocess_cosine(Z: Tensor) -> Tensor:
    X = Z.to(torch.float32)
    X = X - X.mean(0)
    return torch.nn.functional.normalize(X, dim=1)


def knn_indices(Z: Tensor, k: int, *, tie_seed: int = 0) -> Tensor:
    """Indices [n, k] of each row's k nearest neighbors under centered cosine similarity."""
    X = _preprocess_cosine(Z)
    n = X.shape[0]
    if k > n - 1:
        raise ValueError(f"k={k} exceeds n - 1 = {n - 1}")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(tie_seed)).to(X.device)
    G = X[order]
    pos_in_g = torch.empty(n, dtype=torch.long, device=X.device)
    pos_in_g[order] = torch.arange(n, device=X.device)
    sims = X @ G.T
    sims[torch.arange(n, device=X.device), pos_in_g] = float("-inf")
    return order[sims.topk(k, dim=1).indices]


def mutual_knn(Z_A: Tensor, Z_B: Tensor, k: int = 10, *, seed: int = 0) -> float:
    """Centered cosine mutual k-nearest-neighbor overlap in [0, 1]."""
    sa = random.Random(f"mknn_a:{seed}").getrandbits(63)
    sb = random.Random(f"mknn_b:{seed}").getrandbits(63)
    ia = knn_indices(Z_A, k, tie_seed=sa).cpu()
    ib = knn_indices(Z_B, k, tie_seed=sb).cpu().sort(dim=1).values
    pos = torch.searchsorted(ib, ia.contiguous()).clamp(max=k - 1)
    overlap = (ib.gather(1, pos) == ia).sum(dim=1).float() / float(k)
    return float(overlap.mean())


def linear_cka(Z_A: Tensor, Z_B: Tensor) -> float:
    """Centered linear CKA in [0, 1] computed in float64."""
    X = Z_A.double() - Z_A.double().mean(0)
    Y = Z_B.double() - Z_B.double().mean(0)
    num = float((X.T @ Y).pow(2).sum())
    den = float((X.T @ X).norm() * (Y.T @ Y).norm())
    return num / den if den > 0 else float("nan")


def _hsic_unbiased_from_gram(Kt: Tensor, Lt: Tensor, rK: Tensor, rL: Tensor, sK: float, sL: float) -> float:
    """Song et al. (2012) / Kornblith et al. (2019) Eq. 4 unbiased HSIC from zero-diagonal Gram matrices."""
    n = int(Kt.shape[0])
    if n < 4:
        return float("nan")
    t1 = float((Kt * Lt).sum())
    t2 = (sK * sL) / float((n - 1) * (n - 2))
    t3 = 2.0 * float((rK * rL).sum()) / float(n - 2)
    return (t1 + t2 - t3) / float(n * (n - 3))


def linear_cka_debiased(Z_A: Tensor, Z_B: Tensor) -> float:
    """Debiased linear CKA using unbiased HSIC (Song et al., 2012; Kornblith et al., 2019; Murphy et al., 2024)."""
    X = Z_A.double() - Z_A.double().mean(0)
    Y = Z_B.double() - Z_B.double().mean(0)
    Kt = X @ X.T
    Lt = Y @ Y.T
    Kt.fill_diagonal_(0.0)
    Lt.fill_diagonal_(0.0)
    rK, rL = Kt.sum(dim=1), Lt.sum(dim=1)
    sK, sL = float(rK.sum()), float(rL.sum())
    num = _hsic_unbiased_from_gram(Kt, Lt, rK, rL, sK, sL)
    uK = _hsic_unbiased_from_gram(Kt, Kt, rK, rK, sK, sK)
    uL = _hsic_unbiased_from_gram(Lt, Lt, rL, rL, sL, sL)
    if uK <= 0.0 or uL <= 0.0:
        return float("nan")
    return num / math.sqrt(uK * uL)


def groger_null_calibrate_scalar(
    sobs: float,
    null_scores: Tensor,
    *,
    alpha: float = 0.05,
    smax: Optional[float] = 1.0,
) -> tuple[float, float, float]:
    """Exact Gröger et al. (ICML 2026) permutation null-calibration (Algorithm 1/2 scalar formula).

    Returns (calibrated_score, add_one_p_value, tau_alpha) matching mlbio-epfl/Aristotelian calibration.py.
    """
    null_f64 = null_scores.detach().double().reshape(-1)
    K = int(null_f64.numel())
    if K < 1:
        raise ValueError("null_scores must contain at least 1 permutation")
    obs_t = null_f64.new_tensor([float(sobs)])
    combined_sorted, _ = torch.sort(torch.cat([obs_t, null_f64], dim=0))
    idx = max(0, min(int(math.ceil((1.0 - alpha) * (K + 1))) - 1, K))
    tau = float(combined_sorted[idx])
    p_val = float((1.0 + (null_f64 >= float(sobs)).double().sum()) / float(K + 1))
    if smax is None:
        scal = max(0.0, float(sobs) - tau)
    else:
        denom = max(1e-12, float(smax) - tau)
        scal = max(0.0, min(1.0, (float(sobs) - tau) / denom))
    return scal, p_val, tau


def _groger_calibrate_grid(
    S_obs: Tensor,
    S_null: Tensor,
    *,
    alpha: float = 0.05,
    smax: float = 1.0,
) -> dict[str, Any]:
    """Vectorized Gröger et al. (ICML 2026) Algorithm 1 (per-cell) + Algorithm 2 (agg='max') on [K, LA, LB]."""
    K = int(S_null.shape[0])
    obs64 = S_obs.double()
    null64 = S_null.double()
    combined_sorted, _ = torch.sort(torch.cat([obs64.unsqueeze(0), null64], dim=0), dim=0)
    idx = max(0, min(int(math.ceil((1.0 - alpha) * (K + 1))) - 1, K))
    tau_cell = combined_sorted[idx]
    p_cell = (1.0 + (null64 >= obs64.unsqueeze(0)).double().sum(dim=0)) / float(K + 1)
    denom = (float(smax) - tau_cell).clamp_min(1e-12)
    S_cal = ((obs64 - tau_cell) / denom).clamp(min=0.0, max=1.0)

    T_obs = float(obs64.max())
    null_T = null64.amax(dim=(1, 2))
    T_cal, p_agg, tau_agg = groger_null_calibrate_scalar(T_obs, null_T, alpha=alpha, smax=smax)
    return {
        "S_cal": S_cal,
        "tau_cell": tau_cell,
        "p_cell": p_cell,
        "T_obs": T_obs,
        "T_cal": T_cal,
        "p_agg": p_agg,
        "tau_agg": tau_agg,
    }


def procrustes_shape_distance(Z_A: Tensor, Z_B: Tensor) -> float:
    """Zero-padded normalized orthogonal Procrustes shape distance (Williams et al., 2021) in [0, sqrt(2)]."""
    X = Z_A.double() - Z_A.double().mean(0)
    Y = Z_B.double() - Z_B.double().mean(0)
    nx, ny = float(X.norm()), float(Y.norm())
    if nx == 0.0 or ny == 0.0:
        return float("nan")
    X, Y = X / nx, Y / ny
    # Exact nuclear norm ||X^T Y||_* equals trace of optimal zero-padded orthogonal alignment.
    nuc = float(torch.linalg.svdvals(X.T @ Y).sum())
    return math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, nuc)))


def compute_geometry_grid(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    k: int = 10,
    seed: int = 0,
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Compute centered validation-subject mKNN and linear CKA across all non-embedding layer pairs."""
    cache_dir = Path(cache_dir)
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    LA = [l for l in sa.layers(site) if l >= 1]
    LB = [l for l in sb.layers(site) if l >= 1]
    dev_subjs = subject_representatives(facts, split_rows(cache_dir, "dev"))
    k_eff = min(k, max(1, len(dev_subjs) - 1))

    ZA = {l: sa.load(site, position, l, dev_subjs).to(device or "cpu") for l in LA}
    ZB = {l: sb.load(site, position, l, dev_subjs).to(device or "cpu") for l in LB}
    KA = {l: knn_indices(ZA[l], k_eff, tie_seed=random.Random(f"tieA:{seed}:{l}").getrandbits(63)).cpu() for l in LA}
    KB = {l: knn_indices(ZB[l], k_eff, tie_seed=random.Random(f"tieB:{seed}:{l}").getrandbits(63)).cpu().sort(dim=1).values for l in LB}

    mknn_mat: list[list[float]] = []
    cka_mat: list[list[float]] = []
    for la in LA:
        row_m: list[float] = []
        row_c: list[float] = []
        ia = KA[la].contiguous()
        for lb in LB:
            ib = KB[lb]
            pos = torch.searchsorted(ib, ia).clamp(max=k_eff - 1)
            row_m.append(float((ib.gather(1, pos) == ia).sum(dim=1).float().mean() / float(k_eff)))
            row_c.append(linear_cka(ZA[la], ZB[lb]))
        mknn_mat.append(row_m)
        cka_mat.append(row_c)

    return {
        "model_A": A,
        "model_B": B,
        "site": site,
        "position": position,
        "layers_A": LA,
        "layers_B": LB,
        "k": k_eff,
        "N_dev": len(dev_subjs),
        "dev_selection": {
            "criterion": f"raw global mutual-kNN (k={k_eff}) on dev",
            "N_dev": len(dev_subjs),
            "S_dev": mknn_mat,
        },
        "cka_dev": cka_mat,
    }


def find_mknn_peak_layers(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    results_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    k: int = 10,
    seed: int = 0,
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Locate the candidate layer pair maximizing validation-subject mKNN for (A -> B)."""
    cache_dir, results_dir = Path(cache_dir), Path(results_dir)
    LA = resolve_key_band(A, cache_dir, results_dir)
    LB = resolve_key_band(B, cache_dir, results_dir)

    # Always evaluate mKNN across the full pre-readout key bands (1..band_hi), independent of
    # narrowed recipient windows used during validation search.
    sel_p = results_dir / "selection" / f"{A}__{B}__{site}_{position}.json"
    swap_layers: Optional[list[int]] = None
    off_lookup: dict[tuple[int, int], float] = {}
    if sel_p.exists():
        sel = load_json(sel_p)
        if "causal_dev" in sel:
            swap_layers = [int(x) for x in sel["causal_dev"]["layers"]]
            for c in sel["causal_dev"].get("candidates", []):
                off_lookup[(int(c["layers"][0]), int(c["layers"][1]))] = float(c.get("offline_dev_top1", -1.0))

    g_direct = results_dir / "geometry" / f"{A}__{B}__{site}_{position}.json"
    g_flipped = results_dir / "geometry" / f"{B}__{A}__{site}_{position}.json"
    if g_direct.exists():
        geom, flip = load_json(g_direct), False
    elif g_flipped.exists():
        geom, flip = load_json(g_flipped), True
    else:
        geom, flip = compute_geometry_grid(facts, cache_dir, A, B, site=site, position=position, k=k, seed=seed, device=device), False

    axes_a = [int(v) for v in geom["layers_A"] if int(v) >= 1]
    axes_b = [int(v) for v in geom["layers_B"] if int(v) >= 1]
    scores = geom["dev_selection"]["S_dev"]
    idx_a = {l: i for i, l in enumerate(axes_a)}
    idx_b = {l: j for j, l in enumerate(axes_b)}

    cell_iter = [(la, lb, off_lookup.get((la, lb), -1.0)) for la in LA for lb in LB]
    best: Optional[tuple[tuple[float, float, int, int], list[int], float]] = None
    for la, lb, off_top1 in cell_iter:
        r_idx = idx_a[lb] if flip else idx_a[la]
        c_idx = idx_b[la] if flip else idx_b[lb]
        sc = float(scores[r_idx][c_idx])
        key = (sc, off_top1, -la, -lb)
        if best is None or key > best[0]:
            best = (key, [la, lb], sc)
    assert best is not None
    return {
        "donor": A,
        "recipient": B,
        "mknn_peak_layers": best[1],
        "mknn_peak_score": best[2],
        "swap_layers": swap_layers,
        "N_dev_subjects": int(geom["dev_selection"]["N_dev"]),
        "k": int(geom.get("k", k)),
    }


def _load_swap_tiebreak(results_dir: Path, A: str, B: str, site: str, position: str) -> tuple[Optional[list[int]], dict[tuple[int, int], float]]:
    sel_p = results_dir / "selection" / f"{A}__{B}__{site}_{position}.json"
    swap_layers: Optional[list[int]] = None
    off_lookup: dict[tuple[int, int], float] = {}
    if sel_p.exists():
        sel = load_json(sel_p)
        if "causal_dev" in sel:
            swap_layers = [int(x) for x in sel["causal_dev"]["layers"]]
            for c in sel["causal_dev"].get("candidates", []):
                off_lookup[(int(c["layers"][0]), int(c["layers"][1]))] = float(c.get("offline_dev_top1", -1.0))
    return swap_layers, off_lookup


def find_cka_peak_layers(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    results_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Locate the candidate layer pair maximizing centered linear CKA on dev subjects across pre-extraction key bands."""
    cache_dir, results_dir = Path(cache_dir), Path(results_dir)
    LA = resolve_key_band(A, cache_dir, results_dir)
    LB = resolve_key_band(B, cache_dir, results_dir)
    swap_layers, off_lookup = _load_swap_tiebreak(results_dir, A, B, site, position)

    dev_subjs = subject_representatives(facts, split_rows(cache_dir, "dev"))
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    dev = device or "cpu"
    XA = {}
    NA = {}
    for la in LA:
        X = sa.load(site, position, la, dev_subjs).to(dev).double()
        X = X - X.mean(0)
        XA[la] = X
        NA[la] = float((X.T @ X).norm())
    YB = {}
    NB = {}
    for lb in LB:
        Y = sb.load(site, position, lb, dev_subjs).to(dev).double()
        Y = Y - Y.mean(0)
        YB[lb] = Y
        NB[lb] = float((Y.T @ Y).norm())

    best: Optional[tuple[tuple[float, float, int, int], list[int], float]] = None
    for la in LA:
        for lb in LB:
            den = NA[la] * NB[lb]
            sc = float((XA[la].T @ YB[lb]).pow(2).sum()) / den if den > 0 else -1.0
            key = (sc, off_lookup.get((la, lb), -1.0), -la, -lb)
            if best is None or key > best[0]:
                best = (key, [int(la), int(lb)], sc)
    assert best is not None
    return {
        "donor": A,
        "recipient": B,
        "cka_peak_layers": best[1],
        "cka_peak_score": best[2],
        "swap_layers": swap_layers,
        "N_dev_subjects": len(dev_subjs),
    }


def find_procrustes_dist_peak_layers(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    results_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Locate the candidate layer pair minimizing Williams et al. (2021) Procrustes shape distance on dev subjects."""
    cache_dir, results_dir = Path(cache_dir), Path(results_dir)
    LA = resolve_key_band(A, cache_dir, results_dir)
    LB = resolve_key_band(B, cache_dir, results_dir)
    swap_layers, off_lookup = _load_swap_tiebreak(results_dir, A, B, site, position)

    dev_subjs = subject_representatives(facts, split_rows(cache_dir, "dev"))
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    dev = device or "cpu"

    # Thin SVD X = U diag(S) V^T per layer once -> exact singular values of X^T Y equal svdvals((S_X U_X^T)(U_Y S_Y)).
    FA: dict[int, Tensor] = {}
    for la in LA:
        X = sa.load(site, position, la, dev_subjs).to(dev).double()
        X = X - X.mean(0)
        X = X / X.norm().clamp_min(1e-300)
        U, S, _ = svd_checked(X)
        FA[la] = S[:, None] * U.T
    FB: dict[int, Tensor] = {}
    for lb in LB:
        Y = sb.load(site, position, lb, dev_subjs).to(dev).double()
        Y = Y - Y.mean(0)
        Y = Y / Y.norm().clamp_min(1e-300)
        U, S, _ = svd_checked(Y)
        FB[lb] = U * S[None, :]

    best: Optional[tuple[tuple[float, float, int, int], list[int], float, float]] = None
    for la in LA:
        for lb in LB:
            nuc = float(torch.linalg.svdvals(FA[la] @ FB[lb]).sum())
            dist = math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, nuc)))
            key = (-dist, off_lookup.get((la, lb), -1.0), -la, -lb)
            if best is None or key > best[0]:
                best = (key, [int(la), int(lb)], dist, nuc)
    assert best is not None
    return {
        "donor": A,
        "recipient": B,
        "procrustes_peak_layers": best[1],
        "procrustes_min_distance": best[2],
        "procrustes_nuclear_sim": best[3],
        "swap_layers": swap_layers,
        "N_dev_subjects": len(dev_subjs),
    }


def fixed_relative_depth_layers(
    A: str,
    B: str,
    cache_dir: str | Path,
    *,
    frac: float = 0.30,
) -> list[int]:
    """Zero-search heuristic selecting round(frac * n_layers) for both donor and recipient."""
    la_tot = int(ActivationStore(cache_dir, A).meta()["n_layers"])
    lb_tot = int(ActivationStore(cache_dir, B).meta()["n_layers"])
    la = max(1, min(la_tot - 1, int(round(frac * la_tot))))
    lb = max(1, min(lb_tot - 1, int(round(frac * lb_tot))))
    return [la, lb]


@torch.no_grad()
def find_cka_debiased_peak_layers(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    results_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Locate the layer pair maximizing debiased linear CKA (Song et al. 2012 / Murphy et al. 2024) on dev subjects."""
    cache_dir, results_dir = Path(cache_dir), Path(results_dir)
    LA = resolve_key_band(A, cache_dir, results_dir)
    LB = resolve_key_band(B, cache_dir, results_dir)
    swap_layers, off_lookup = _load_swap_tiebreak(results_dir, A, B, site, position)

    dev_subjs = subject_representatives(facts, split_rows(cache_dir, "dev"))
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    dev = device or "cpu"

    KA: dict[int, tuple[Tensor, Tensor, float, float]] = {}
    for la in LA:
        X = sa.load(site, position, la, dev_subjs).to(dev).double()
        X = X - X.mean(0)
        Kt = X @ X.T
        Kt.fill_diagonal_(0.0)
        rK = Kt.sum(dim=1)
        sK = float(rK.sum())
        uK = _hsic_unbiased_from_gram(Kt, Kt, rK, rK, sK, sK)
        KA[la] = (Kt, rK, sK, uK)

    KB: dict[int, tuple[Tensor, Tensor, float, float]] = {}
    for lb in LB:
        Y = sb.load(site, position, lb, dev_subjs).to(dev).double()
        Y = Y - Y.mean(0)
        Lt = Y @ Y.T
        Lt.fill_diagonal_(0.0)
        rL = Lt.sum(dim=1)
        sL = float(rL.sum())
        uL = _hsic_unbiased_from_gram(Lt, Lt, rL, rL, sL, sL)
        KB[lb] = (Lt, rL, sL, uL)

    best: Optional[tuple[tuple[float, float, int, int], list[int], float]] = None
    for la in LA:
        Kt, rK, sK, uK = KA[la]
        for lb in LB:
            Lt, rL, sL, uL = KB[lb]
            if uK > 0.0 and uL > 0.0:
                sc = _hsic_unbiased_from_gram(Kt, Lt, rK, rL, sK, sL) / math.sqrt(uK * uL)
            else:
                sc = -1.0
            key = (sc, off_lookup.get((la, lb), -1.0), -la, -lb)
            if best is None or key > best[0]:
                best = (key, [int(la), int(lb)], sc)
    assert best is not None
    return {
        "donor": A,
        "recipient": B,
        "cka_debiased_peak_layers": best[1],
        "cka_debiased_peak_score": best[2],
        "swap_layers": swap_layers,
        "N_dev_subjects": len(dev_subjs),
    }


@torch.no_grad()
def find_cka_nullcal_peak_layers(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    results_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    n_perm: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Locate the layer pair maximizing Gröger et al. (ICML 2026) null-calibrated linear CKA (Alg. 1 + Alg. 2)."""
    cache_dir, results_dir = Path(cache_dir), Path(results_dir)
    LA = resolve_key_band(A, cache_dir, results_dir)
    LB = resolve_key_band(B, cache_dir, results_dir)
    swap_layers, off_lookup = _load_swap_tiebreak(results_dir, A, B, site, position)

    dev_subjs = subject_representatives(facts, split_rows(cache_dir, "dev"))
    n = len(dev_subjs)
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    dev = torch.device(device or "cpu")

    GA_list: list[Tensor] = []
    for la in LA:
        X = sa.load(site, position, la, dev_subjs).to(dev).double()
        X = X - X.mean(0)
        G = X @ X.T
        norm = float(G.norm())
        GA_list.append(G / norm if norm > 0.0 else torch.zeros_like(G))
    GB_list: list[Tensor] = []
    for lb in LB:
        Y = sb.load(site, position, lb, dev_subjs).to(dev).double()
        Y = Y - Y.mean(0)
        G = Y @ Y.T
        norm = float(G.norm())
        GB_list.append(G / norm if norm > 0.0 else torch.zeros_like(G))

    MA = torch.stack(GA_list, dim=0).reshape(len(LA), n * n)
    GB = torch.stack(GB_list, dim=0)
    S_obs = MA @ GB.reshape(len(LB), n * n).T

    perm_seed = random.Random(f"groger_cka:{A}:{B}:{seed}").getrandbits(63)
    gen = torch.Generator(device="cpu").manual_seed(perm_seed)
    S_null = torch.empty((int(n_perm), len(LA), len(LB)), dtype=torch.float64, device=dev)
    for k_idx in range(int(n_perm)):
        pi = torch.randperm(n, generator=gen).to(dev)
        GB_pi = GB.index_select(1, pi).index_select(2, pi)
        S_null[k_idx] = MA @ GB_pi.reshape(len(LB), n * n).T

    cal = _groger_calibrate_grid(S_obs, S_null, alpha=alpha, smax=1.0)
    S_cal = cal["S_cal"].cpu()
    tau_cell = cal["tau_cell"].cpu()
    p_cell = cal["p_cell"].cpu()
    S_obs_cpu = S_obs.cpu()
    S_unclamped = (S_obs_cpu - tau_cell) / (1.0 - tau_cell).clamp_min(1e-12)

    best: Optional[tuple[tuple[float, float, float, int, int], int, int]] = None
    for i, la in enumerate(LA):
        for j, lb in enumerate(LB):
            key = (float(S_cal[i, j]), float(S_unclamped[i, j]), off_lookup.get((la, lb), -1.0), -la, -lb)
            if best is None or key > best[0]:
                best = (key, i, j)
    assert best is not None
    bi, bj = best[1], best[2]
    return {
        "donor": A,
        "recipient": B,
        "cka_nullcal_peak_layers": [int(LA[bi]), int(LB[bj])],
        "cka_nullcal_peak_score": float(S_cal[bi, bj]),
        "cka_nullcal_obs_at_peak": float(S_obs_cpu[bi, bj]),
        "cka_nullcal_tau_at_peak": float(tau_cell[bi, bj]),
        "cka_nullcal_p_at_peak": float(p_cell[bi, bj]),
        "agg_T_obs": cal["T_obs"],
        "agg_T_cal": cal["T_cal"],
        "agg_p_value": cal["p_agg"],
        "agg_tau": cal["tau_agg"],
        "n_perm": int(n_perm),
        "alpha": float(alpha),
        "swap_layers": swap_layers,
        "N_dev_subjects": n,
    }


@torch.no_grad()
def find_mknn_nullcal_peak_layers(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    results_dir: str | Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    k: int = 10,
    n_perm: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
    device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Locate the layer pair maximizing Gröger et al. (ICML 2026) null-calibrated mKNN (Alg. 1 + Alg. 2)."""
    cache_dir, results_dir = Path(cache_dir), Path(results_dir)
    LA = resolve_key_band(A, cache_dir, results_dir)
    LB = resolve_key_band(B, cache_dir, results_dir)
    swap_layers, off_lookup = _load_swap_tiebreak(results_dir, A, B, site, position)

    dev_subjs = subject_representatives(facts, split_rows(cache_dir, "dev"))
    n = len(dev_subjs)
    k_eff = min(int(k), max(1, n - 1))
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    dev = torch.device(device or "cpu")

    # Binary kNN indicator matrices [LA, n, n] and [LB, n, n] in float32 (exact integers up to 2^24).
    row_idx = torch.arange(n, device=dev).unsqueeze(1).expand(n, k_eff)
    AA_list: list[Tensor] = []
    for la in LA:
        Z = sa.load(site, position, la, dev_subjs).to(dev)
        nbrs = knn_indices(Z, k_eff, tie_seed=random.Random(f"tieA:{seed}:{la}").getrandbits(63))
        M = torch.zeros((n, n), dtype=torch.float32, device=dev)
        M[row_idx, nbrs] = 1.0
        AA_list.append(M)
    BB_list: list[Tensor] = []
    for lb in LB:
        Z = sb.load(site, position, lb, dev_subjs).to(dev)
        nbrs = knn_indices(Z, k_eff, tie_seed=random.Random(f"tieB:{seed}:{lb}").getrandbits(63))
        M = torch.zeros((n, n), dtype=torch.float32, device=dev)
        M[row_idx, nbrs] = 1.0
        BB_list.append(M)

    scale = 1.0 / float(n * k_eff)
    MA = torch.stack(AA_list, dim=0).reshape(len(LA), n * n)
    BB = torch.stack(BB_list, dim=0)
    S_obs = (MA @ BB.reshape(len(LB), n * n).T).double() * scale

    perm_seed = random.Random(f"groger_mknn:{A}:{B}:{seed}").getrandbits(63)
    gen = torch.Generator(device="cpu").manual_seed(perm_seed)
    S_null = torch.empty((int(n_perm), len(LA), len(LB)), dtype=torch.float64, device=dev)
    for k_idx in range(int(n_perm)):
        pi = torch.randperm(n, generator=gen).to(dev)
        BB_pi = BB.index_select(1, pi).index_select(2, pi)
        S_null[k_idx] = (MA @ BB_pi.reshape(len(LB), n * n).T).double() * scale

    cal = _groger_calibrate_grid(S_obs, S_null, alpha=alpha, smax=1.0)
    S_cal = cal["S_cal"].cpu()
    tau_cell = cal["tau_cell"].cpu()
    p_cell = cal["p_cell"].cpu()
    S_obs_cpu = S_obs.cpu()
    S_unclamped = (S_obs_cpu - tau_cell) / (1.0 - tau_cell).clamp_min(1e-12)

    best: Optional[tuple[tuple[float, float, float, int, int], int, int]] = None
    for i, la in enumerate(LA):
        for j, lb in enumerate(LB):
            key = (float(S_cal[i, j]), float(S_unclamped[i, j]), off_lookup.get((la, lb), -1.0), -la, -lb)
            if best is None or key > best[0]:
                best = (key, i, j)
    assert best is not None
    bi, bj = best[1], best[2]
    return {
        "donor": A,
        "recipient": B,
        "mknn_nullcal_peak_layers": [int(LA[bi]), int(LB[bj])],
        "mknn_nullcal_peak_score": float(S_cal[bi, bj]),
        "mknn_nullcal_obs_at_peak": float(S_obs_cpu[bi, bj]),
        "mknn_nullcal_tau_at_peak": float(tau_cell[bi, bj]),
        "mknn_nullcal_p_at_peak": float(p_cell[bi, bj]),
        "agg_T_obs": cal["T_obs"],
        "agg_T_cal": cal["T_cal"],
        "agg_p_value": cal["p_agg"],
        "agg_tau": cal["tau_agg"],
        "k": k_eff,
        "n_perm": int(n_perm),
        "alpha": float(alpha),
        "swap_layers": swap_layers,
        "N_dev_subjects": n,
    }
