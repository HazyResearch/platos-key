"""Three-model map composition and entity-disjoint chaining (Section 4.2, Table 5)."""

from __future__ import annotations

from collections import OrderedDict
import math
import random
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from platos_key.data import Fact, dedupe, entity_key, require_disjoint, sample_rows
from platos_key.eval import (
    NO_PATCH,
    SELF_PATCH,
    EvalContexts,
    accuracy_summary,
    build_contexts,
    build_transfer_conditions,
    evaluate_conditions,
    filter_outliers_rows,
    load_fit_states,
    paired_sign_flip_test,
    paired_tests,
    self_patch_states,
)
from platos_key.extract import ActivationStore, both_recall_rows, load_pair, num_layers, split_rows
from platos_key.maps import BaseMap, LinearMap, PlatosKey, f64

Tensor = torch.Tensor


class ComposedMap(BaseMap):
    """Composition T_k o ... o T_1 of fitted maps applied without running intermediate models."""

    name = "chain"

    def __init__(self, maps: Sequence[BaseMap], custom_tag: Optional[str] = None):
        flat: list[BaseMap] = []
        for m in maps:
            flat.extend(m.maps if isinstance(m, ComposedMap) else [m])
        self.maps = flat
        self._custom_tag = custom_tag

    @property
    def tag(self) -> str:
        return self._custom_tag if self._custom_tag is not None else " -> ".join(m.tag for m in self.maps)

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None) -> "ComposedMap":
        raise RuntimeError("ComposedMap is formed from fitted stage maps")

    def _transform(self, Z_A: Tensor) -> Tensor:
        X = f64(Z_A)
        for m in self.maps:
            X = m._apply(X) if isinstance(m, LinearMap) else f64(m.transform(X.float()))
        return X.float()

    def affine(self) -> tuple[Tensor, Tensor]:
        if not all(isinstance(m, LinearMap) for m in self.maps):
            raise TypeError("affine form requires linear stage maps")
        W, b = self.maps[0].affine()  # type: ignore[union-attr]
        for m in self.maps[1:]:
            W2, b2 = m.affine()  # type: ignore[union-attr]
            W, b = W @ W2, b @ W2 + b2
        return W, b

    @property
    def s(self) -> float:
        return math.prod(getattr(m, "s", float("nan")) for m in self.maps)

    def info(self) -> dict[str, Any]:
        return {"name": self.tag, "s": self.s, "stages": [m.info() for m in self.maps]}


def split_train_halves_by_subject(
    facts: Sequence[Fact],
    train_rows: Sequence[int],
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Deterministically split train_rows into two strictly subject-disjoint halves (0 shared facts or subjects)."""
    subjects = sorted({entity_key(facts[i].subject) for i in train_rows})
    rng = random.Random(f"disjoint_chain_halves:{seed}")
    rng.shuffle(subjects)
    mid = len(subjects) // 2
    s0, s1 = set(subjects[:mid]), set(subjects[mid:])
    h0 = [i for i in train_rows if entity_key(facts[i].subject) in s0]
    h1 = [i for i in train_rows if entity_key(facts[i].subject) in s1]
    require_disjoint(half0=h0, half1=h1)
    return h0, h1


def centered_cosine_summary(pred_a: Tensor, pred_b: Tensor, mu_ref: Tensor) -> dict[str, float]:
    """Centered cosine similarity statistics between two [n, d] predicted activation tensors."""
    a = f64(pred_a) - f64(mu_ref, pred_a.device)
    b = f64(pred_b, pred_a.device) - f64(mu_ref, pred_a.device)
    cos = ((a * b).sum(dim=1) / (a.norm(dim=1).clamp_min(1e-300) * b.norm(dim=1).clamp_min(1e-300))).cpu()
    return {
        "n": int(cos.numel()),
        "mean": float(cos.mean()),
        "median": float(cos.median()),
        "q25": float(torch.quantile(cos, 0.25)),
        "q75": float(torch.quantile(cos, 0.75)),
        "min": float(cos.min()),
        "max": float(cos.max()),
    }


def _move_linear_map_cpu(m: PlatosKey) -> PlatosKey:
    """Move fitted LinearMap tensors to CPU so map_cache never accumulates GPU VRAM across pairs."""
    if m.mu_A is not None:
        m.mu_A = m.mu_A.detach().cpu()
    if m.mu_B is not None:
        m.mu_B = m.mu_B.detach().cpu()
    if m.P_A is not None:
        m.P_A = m.P_A.detach().cpu()
    if m.P_B is not None:
        m.P_B = m.P_B.detach().cpu()
    if m.R_core is not None:
        m.R_core = m.R_core.detach().cpu()
    return m


class LRUMapCache(OrderedDict):
    """Bounded LRU cache for CPU-stored PlatosKey maps (prevents unbounded RAM growth over 1,320 triples)."""

    def __init__(self, max_entries: int = 48) -> None:
        super().__init__()
        self.max_entries = max(1, int(max_entries))

    def get_hit(self, key: tuple[Any, ...]) -> Optional[tuple[PlatosKey, list[int]]]:
        val = super().get(key)
        if val is not None:
            self.move_to_end(key)
        return val

    def put(self, key: tuple[Any, ...], val: tuple[PlatosKey, list[int]]) -> None:
        self[key] = val
        self.move_to_end(key)
        while len(self) > self.max_entries:
            self.popitem(last=False)


def _fit_on_subset(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    X: str,
    Y: str,
    allowed: set[int],
    site: str,
    position: str,
    lx: int,
    ly: int,
    *,
    outliers: str,
    device: torch.device | str,
    cache_key: Optional[tuple[Any, ...]] = None,
    map_cache: Optional[dict[tuple[Any, ...], tuple[PlatosKey, list[int]]]] = None,
) -> tuple[PlatosKey, list[int]]:
    if map_cache is not None and cache_key is not None and cache_key in map_cache:
        if isinstance(map_cache, LRUMapCache):
            hit = map_cache.get_hit(cache_key)
            assert hit is not None
            return hit
        return map_cache[cache_key]
    pool = [r for r in both_recall_rows(cache_dir, [X, Y], "train") if r in allowed]
    raw = dedupe(facts, pool, position)
    kept, _ = filter_outliers_rows(cache_dir, X, Y, raw, site, position, lx, ly, outliers=outliers, device=device)
    ZX, ZY = load_pair(cache_dir, X, Y, kept, site, position, lx, ly, device)
    fitted = PlatosKey().fit(ZX, ZY)
    if map_cache is not None and cache_key is not None:
        fitted = _move_linear_map_cpu(fitted)
        if isinstance(map_cache, LRUMapCache):
            map_cache.put(cache_key, (fitted, kept))
        else:
            map_cache[cache_key] = (fitted, kept)
    return fitted, kept


def run_disjoint_chain(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: str | Path,
    A: str,
    B: str,
    C: str,
    layers: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    controls_mode: str = "full",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
) -> dict[str, Any]:
    """Evaluate strictly disjoint-split GPU chaining A -> B -> C alongside full-train and direct references."""
    la, lb, lc = int(layers[0]), int(layers[1]), int(layers[2])
    if position == "subj" and lc >= num_layers(model):
        raise ValueError(f"recipient layer {lc} >= n_layers={num_layers(model)}")

    all_train = split_rows(cache_dir, "train")
    h0_list, h1_list = split_train_halves_by_subject(facts, all_train, seed=seed)
    h0_set, h1_set, full_set = set(h0_list), set(h1_list), set(all_train)

    ab_h0, ab_h0_rows = _fit_on_subset(facts, cache_dir, A, B, h0_set, site, position, la, lb, outliers=outliers, device=device)
    bc_h1, bc_h1_rows = _fit_on_subset(facts, cache_dir, B, C, h1_set, site, position, lb, lc, outliers=outliers, device=device)
    ab_h1, ab_h1_rows = _fit_on_subset(facts, cache_dir, A, B, h1_set, site, position, la, lb, outliers=outliers, device=device)
    bc_h0, bc_h0_rows = _fit_on_subset(facts, cache_dir, B, C, h0_set, site, position, lb, lc, outliers=outliers, device=device)

    for r_ab, r_bc in ((ab_h0_rows, bc_h1_rows), (ab_h1_rows, bc_h0_rows)):
        require_disjoint(ab=r_ab, bc=r_bc)
        if {entity_key(facts[i].subject) for i in r_ab} & {entity_key(facts[i].subject) for i in r_bc}:
            raise RuntimeError("disjoint chain halves share a subject entity")

    ab_full, ab_full_rows = _fit_on_subset(facts, cache_dir, A, B, full_set, site, position, la, lb, outliers=outliers, device=device)
    bc_full, bc_full_rows = _fit_on_subset(facts, cache_dir, B, C, full_set, site, position, lb, lc, outliers=outliers, device=device)
    ac_h0, ac_h0_rows = _fit_on_subset(facts, cache_dir, A, C, h0_set, site, position, la, lc, outliers=outliers, device=device)
    ac_full, ac_full_rows = _fit_on_subset(facts, cache_dir, A, C, full_set, site, position, la, lc, outliers=outliers, device=device)
    fit_ac = load_fit_states(facts, cache_dir, A, C, site, position, la, lc, outliers=outliers, device=device)

    chain_h0_h1 = ComposedMap([ab_h0, bc_h1], custom_tag="disjoint_chain_h0_h1")
    chain_h1_h0 = ComposedMap([ab_h1, bc_h0], custom_tag="disjoint_chain_h1_h0")
    chain_full = ComposedMap([ab_full, bc_full], custom_tag="full_chain")

    test_rows = sample_rows(both_recall_rows(cache_dir, [A, B, C], "test"), limit_rows, seed, "eval")
    rec_ok = ActivationStore(cache_dir, C).native()["correct"]
    ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "test"), seed)
    if not ctx.rows:
        raise ValueError(f"{A}->{B}->{C}: no eligible test rows")
    require_disjoint(ab_h0=ab_h0_rows, bc_h1=bc_h1_rows, eval=ctx.rows)
    require_disjoint(ab_h1=ab_h1_rows, bc_h0=bc_h0_rows, eval=ctx.rows)
    require_disjoint(ac_full=ac_full_rows, eval=ctx.rows)

    own, id_check = self_patch_states(
        model,
        tok,
        facts,
        ctx.rows,
        site,
        lc,
        position=position,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    donor_states = ActivationStore(cache_dir, A).load(site, position, la, ctx.rows).to(device)
    with torch.no_grad():
        assert ac_full.mu_B is not None
        pred_01 = chain_h0_h1.transform(donor_states)
        pred_10 = chain_h1_h0.transform(donor_states)
        pred_fc = chain_full.transform(donor_states)
        pred_df = ac_full.transform(donor_states)
        cos_diag = {
            "disjoint_h0_h1_vs_direct_full": centered_cosine_summary(pred_01, pred_df, ac_full.mu_B),
            "disjoint_h1_h0_vs_direct_full": centered_cosine_summary(pred_10, pred_df, ac_full.mu_B),
            "disjoint_h0_h1_vs_full_chain": centered_cosine_summary(pred_01, pred_fc, ac_full.mu_B),
            "full_chain_vs_direct_full": centered_cosine_summary(pred_fc, pred_df, ac_full.mu_B),
        }

    conds = build_transfer_conditions(
        chain_h0_h1,
        fit_ac,
        facts,
        ctx,
        lambda ids: ActivationStore(cache_dir, C).load(site, position, lc, ids),
        extra_maps={
            "disjoint_chain_h1_h0": chain_h1_h0,
            "full_chain": chain_full,
            "direct_half_h0": ac_h0,
            "direct_full": ac_full,
        },
        controls_mode=controls_mode,
        seed=seed,
    )
    res = evaluate_conditions(
        model,
        tok,
        facts,
        ctx,
        conds,
        donor_states=donor_states,
        donor_rows=ctx.rows,
        own_states=own,
        site=site,
        layer=lc,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        position=position,
    )
    per_row = res.pop("per_row")
    paired_tests(facts, ctx.rows, per_row, res["conditions"], "map:disjoint_chain_h0_h1")
    clusters = [entity_key(facts[r].subject) for r in ctx.rows]
    extra_tests = {
        "disjoint_h0_h1_vs_direct_full": paired_sign_flip_test(
            per_row["map:disjoint_chain_h0_h1"]["correct"], per_row["map:direct_full"]["correct"], clusters
        ),
        "disjoint_h0_h1_vs_direct_half_h0": paired_sign_flip_test(
            per_row["map:disjoint_chain_h0_h1"]["correct"], per_row["map:direct_half_h0"]["correct"], clusters
        ),
        "disjoint_h1_h0_vs_direct_full": paired_sign_flip_test(
            per_row["map:disjoint_chain_h1_h0"]["correct"], per_row["map:direct_full"]["correct"], clusters
        ),
    }

    return {
        "chain": [A, B, C],
        "donor": A,
        "intermediate": B,
        "recipient": C,
        "layers": [la, lb, lc],
        "site": site,
        "position": position,
        "identity_check": id_check,
        "split_counts": {
            "train_half_0": len(h0_list),
            "train_half_1": len(h1_list),
            "ab_h0_fit": len(ab_h0_rows),
            "bc_h1_fit": len(bc_h1_rows),
            "ab_h1_fit": len(ab_h1_rows),
            "bc_h0_fit": len(bc_h0_rows),
            "ab_full_fit": len(ab_full_rows),
            "bc_full_fit": len(bc_full_rows),
            "ac_h0_fit": len(ac_h0_rows),
            "ac_full_fit": len(ac_full_rows),
            "shared_facts": 0,
            "shared_subjects": 0,
        },
        "vector_cosine": cos_diag,
        "extra_paired_tests": extra_tests,
        **res,
    }


def run_full_chain(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: str | Path,
    A: str,
    B: str,
    C: str,
    layers: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    controls_mode: str = "none",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
    verified_layers: Optional[set[int]] = None,
    map_cache: Optional[dict[tuple[Any, ...], tuple[PlatosKey, list[int]]]] = None,
    gen_cache: Optional[dict[tuple[Any, ...], dict[int, tuple[str, bool]]]] = None,
) -> dict[str, Any]:
    """Fast GPU composition evaluation (full_chain vs. direct_full) suitable for scaling to all 1,320 triples."""
    la, lb, lc = int(layers[0]), int(layers[1]), int(layers[2])
    if position == "subj" and lc >= num_layers(model):
        raise ValueError(f"recipient layer {lc} >= n_layers={num_layers(model)}")

    full_set = set(split_rows(cache_dir, "train"))
    ab_full, ab_rows = _fit_on_subset(
        facts, cache_dir, A, B, full_set, site, position, la, lb,
        outliers=outliers, device=device, cache_key=("full", A, B, la, lb), map_cache=map_cache,
    )
    bc_full, bc_rows = _fit_on_subset(
        facts, cache_dir, B, C, full_set, site, position, lb, lc,
        outliers=outliers, device=device, cache_key=("full", B, C, lb, lc), map_cache=map_cache,
    )
    ac_full, ac_rows = _fit_on_subset(
        facts, cache_dir, A, C, full_set, site, position, la, lc,
        outliers=outliers, device=device, cache_key=("full", A, C, la, lc), map_cache=map_cache,
    )
    chain_full = ComposedMap([ab_full, bc_full], custom_tag="full_chain")

    test_rows = sample_rows(both_recall_rows(cache_dir, [A, B, C], "test"), limit_rows, seed, "eval")
    rec_ok = ActivationStore(cache_dir, C).native()["correct"]
    ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "test"), seed)
    if not ctx.rows:
        raise ValueError(f"{A}->{B}->{C}: no eligible test rows")
    require_disjoint(ab=ab_rows, eval=ctx.rows)
    require_disjoint(bc=bc_rows, eval=ctx.rows)
    require_disjoint(ac=ac_rows, eval=ctx.rows)

    if verified_layers is not None and lc in verified_layers:
        own = ActivationStore(cache_dir, C).load(site, position, lc, ctx.rows)
        id_check: dict[str, Any] = {"layer": lc, "passed": True, "reused_layer_verification": True}
    else:
        own, id_check = self_patch_states(
            model,
            tok,
            facts,
            ctx.rows,
            site,
            lc,
            position=position,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        if verified_layers is not None:
            verified_layers.add(lc)

    donor_states = ActivationStore(cache_dir, A).load(site, position, la, ctx.rows).to(device)
    with torch.no_grad():
        assert ac_full.mu_B is not None
        pred_fc = chain_full.transform(donor_states)
        pred_df = ac_full.transform(donor_states)
        cos_diag = {"full_chain_vs_direct_full": centered_cosine_summary(pred_fc, pred_df, ac_full.mu_B)}

    fit_ac = (
        load_fit_states(facts, cache_dir, A, C, site, position, la, lc, outliers=outliers, device=device)
        if controls_mode == "full"
        else None
    )
    conds = build_transfer_conditions(
        chain_full,
        fit_ac,
        facts,
        ctx,
        lambda ids: ActivationStore(cache_dir, C).load(site, position, lc, ids),
        extra_maps={"direct_full": ac_full},
        controls_mode=controls_mode,
        seed=seed,
    )
    if gen_cache is None:
        res = evaluate_conditions(
            model,
            tok,
            facts,
            ctx,
            conds,
            donor_states=donor_states,
            donor_rows=ctx.rows,
            own_states=own,
            site=site,
            layer=lc,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            position=position,
        )
    else:
        cache_keys = {
            NO_PATCH: ("no_patch", C, seed, max_new_tokens),
            SELF_PATCH: ("self_patch", C, site, position, lc, seed, max_new_tokens),
            "map:direct_full": ("direct_full", A, C, site, position, la, lc, outliers, seed, max_new_tokens),
        }
        uncached_conds = [c for c in conds if c.name not in cache_keys]
        res = evaluate_conditions(
            model,
            tok,
            facts,
            ctx,
            uncached_conds,
            donor_states=donor_states,
            donor_rows=ctx.rows,
            own_states=own,
            site=site,
            layer=lc,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            position=position,
        )
        per_row_map = res["per_row"]
        cond_map = res["conditions"]
        for c in conds:
            if c.name not in cache_keys:
                continue
            bucket = gen_cache.setdefault(cache_keys[c.name], {})
            miss_idx = [i for i, r in enumerate(ctx.rows) if r not in bucket]
            if miss_idx:
                idx_t = torch.as_tensor(miss_idx, dtype=torch.long)
                sub_ctx = EvalContexts(
                    kind=ctx.kind,
                    rows=[ctx.rows[i] for i in miss_idx],
                    encs=[ctx.encs[i] for i in miss_idx],
                    partners=[ctx.partners[i] for i in miss_idx],
                    dropped=[],
                )
                sub_res = evaluate_conditions(
                    model,
                    tok,
                    facts,
                    sub_ctx,
                    [c],
                    donor_states=donor_states[idx_t.to(donor_states.device)],
                    donor_rows=sub_ctx.rows,
                    own_states=own[idx_t.to(own.device)],
                    site=site,
                    layer=lc,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                    device=device,
                    position=position,
                )
                sub_pr = sub_res["per_row"][c.name]
                for r_id, g_txt, c_ok in zip(sub_ctx.rows, sub_pr["gen"], sub_pr["correct"]):
                    bucket[r_id] = (g_txt, bool(c_ok))
            gens = [bucket[r][0] for r in ctx.rows]
            corrs = [bucket[r][1] for r in ctx.rows]
            cond_map[c.name] = {
                "kind": c.kind,
                "correct": accuracy_summary(corrs),
                "n_valid": len(ctx.rows),
                "info": c.map.info() if c.map is not None else {},
            }
            per_row_map[c.name] = {"gen": gens, "correct": corrs, "valid": [True] * len(ctx.rows)}
        res["conditions"] = {c.name: cond_map[c.name] for c in conds}
        res["per_row"] = {c.name: per_row_map[c.name] for c in conds}
    per_row = res.pop("per_row")
    paired_tests(facts, ctx.rows, per_row, res["conditions"], "map:full_chain")
    clusters = [entity_key(facts[r].subject) for r in ctx.rows]
    extra_tests = {
        "full_chain_vs_direct_full": paired_sign_flip_test(
            per_row["map:full_chain"]["correct"], per_row["map:direct_full"]["correct"], clusters
        ),
    }

    return {
        "eval_mode": "full_only",
        "chain": [A, B, C],
        "donor": A,
        "intermediate": B,
        "recipient": C,
        "layers": [la, lb, lc],
        "site": site,
        "position": position,
        "identity_check": id_check,
        "split_counts": {
            "ab_full_fit": len(ab_rows),
            "bc_full_fit": len(bc_rows),
            "ac_full_fit": len(ac_rows),
        },
        "vector_cosine": cos_diag,
        "extra_paired_tests": extra_tests,
        **res,
    }
