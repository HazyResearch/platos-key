"""Section 4.1: Layer-selection baselines across all 132 pairs (Table 3).

Compares non-causal layer selectors against validation-selected layers on identical test rows:
  - fixed_depth_30 : constant 30% relative depth
  - cka            : centered linear CKA peak
  - cka_debiased   : unbiased HSIC linear CKA peak
  - cka_nullcal    : permutation null-calibrated linear CKA peak
  - mknn           : mutual k-nearest-neighbor peak
  - mknn_nullcal   : permutation null-calibrated mKNN peak
  - procrustes_dist: normalized Procrustes shape distance minimum
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.data import (
    ALL_12X12_PAIRS,
    MODELS,
    PRIMARY_PAIRS,
    Fact,
    dump_json,
    effective_batch_size,
    load_facts,
    require_disjoint,
    sample_rows,
)
from platos_key.eval import (
    NO_PATCH,
    SELF_PATCH,
    EvalContexts,
    accuracy_summary,
    build_contexts,
    build_transfer_conditions,
    evaluate_conditions,
    load_fit_states,
    paired_tests,
    self_patch_states,
)
from platos_key.extract import ActivationStore, both_recall_rows, num_layers, pick_device, split_rows
from platos_key.layers import (
    find_cka_debiased_peak_layers,
    find_cka_nullcal_peak_layers,
    find_cka_peak_layers,
    find_mknn_nullcal_peak_layers,
    find_mknn_peak_layers,
    find_procrustes_dist_peak_layers,
    fixed_relative_depth_layers,
)
from platos_key.maps import PlatosKey

log = logging.getLogger("platos_key")

ALL_LAYER_METHODS = (
    "fixed_depth_30",
    "cka",
    "cka_debiased",
    "cka_nullcal",
    "mknn",
    "mknn_nullcal",
    "procrustes_dist",
)


def layer_baseline_out_path(results_dir: Path, method: str, A: str, B: str) -> Path:
    return results_dir / "layer_baselines" / method / f"{A}__{B}.json"


def select_baseline_layers(
    method: str,
    facts: Sequence[Fact],
    cache_dir: Path,
    results_dir: Path,
    A: str,
    B: str,
    *,
    site: str = "resid",
    position: str = "subj",
    device: torch.device | str = "cpu",
    fixed_frac: float = 0.30,
    n_perm: int = 200,
    alpha: float = 0.05,
    k: int = 10,
    seed: int = 0,
) -> tuple[list[int], dict[str, Any]]:
    if method == "cka":
        info = find_cka_peak_layers(facts, cache_dir, results_dir, A, B, site=site, position=position, device=device)
        return info["cka_peak_layers"], info
    if method == "cka_debiased":
        info = find_cka_debiased_peak_layers(facts, cache_dir, results_dir, A, B, site=site, position=position, device=device)
        return info["cka_debiased_peak_layers"], info
    if method == "cka_nullcal":
        info = find_cka_nullcal_peak_layers(
            facts, cache_dir, results_dir, A, B, site=site, position=position,
            n_perm=n_perm, alpha=alpha, seed=seed, device=device,
        )
        return info["cka_nullcal_peak_layers"], info
    if method == "mknn":
        info = find_mknn_peak_layers(
            facts, cache_dir, results_dir, A, B, site=site, position=position, k=k, seed=seed, device=device,
        )
        return info["mknn_peak_layers"], info
    if method == "mknn_nullcal":
        info = find_mknn_nullcal_peak_layers(
            facts, cache_dir, results_dir, A, B, site=site, position=position,
            k=k, n_perm=n_perm, alpha=alpha, seed=seed, device=device,
        )
        return info["mknn_nullcal_peak_layers"], info
    if method == "procrustes_dist":
        info = find_procrustes_dist_peak_layers(facts, cache_dir, results_dir, A, B, site=site, position=position, device=device)
        return info["procrustes_peak_layers"], info
    if method == "fixed_depth_30":
        layers = fixed_relative_depth_layers(A, B, cache_dir, frac=fixed_frac)
        return layers, {"donor": A, "recipient": B, "frac": fixed_frac, "layers": layers}
    raise ValueError(f"unknown layer baseline method {method!r}")


def run_layer_baseline_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    results_dir: Path,
    method: str,
    A: str,
    B: str,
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
    gen_cache: Optional[dict[tuple[Any, ...], dict[int, tuple[str, bool]]]] = None,
    n_perm: int = 200,
    alpha: float = 0.05,
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate donor swap and self-swap on held-out test rows at baseline-selected layers."""
    layers, sel_info = select_baseline_layers(
        method, facts, cache_dir, results_dir, A, B,
        site=site, position=position, device=device, n_perm=n_perm, alpha=alpha, k=k, seed=seed,
    )
    la, lb = int(layers[0]), int(layers[1])
    if position == "subj" and lb >= num_layers(model):
        raise ValueError(f"recipient layer {lb} >= n_layers={num_layers(model)}")

    fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    main_map = PlatosKey().fit(fit.Z_A, fit.Z_B)

    test_rows = sample_rows(both_recall_rows(cache_dir, [A, B], "test"), limit_rows, seed, "eval")
    rec_ok = ActivationStore(cache_dir, B).native()["correct"]
    ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "test"), seed)
    if not ctx.rows:
        raise ValueError(f"{A}->{B}: no eligible test rows")
    require_disjoint(fit=fit.rows, dev=fit.dev_rows, eval=ctx.rows)

    if verified_layers is not None and lb in verified_layers:
        own = ActivationStore(cache_dir, B).load(site, position, lb, ctx.rows)
        id_check: dict[str, Any] = {"layer": lb, "passed": True, "reused_layer_verification": True}
    else:
        own, id_check = self_patch_states(
            model, tok, facts, ctx.rows, site, lb,
            position=position, batch_size=batch_size, max_new_tokens=max_new_tokens,
            device=device, allow_low_control_changed=True,
        )
        if verified_layers is not None:
            verified_layers.add(lb)

    donor_states = ActivationStore(cache_dir, A).load(site, position, la, ctx.rows).to(device)
    conds = build_transfer_conditions(
        main_map,
        fit if controls_mode == "full" else None,
        facts,
        ctx,
        lambda ids: ActivationStore(cache_dir, B).load(site, position, lb, ids),
        controls_mode=controls_mode,
        seed=seed,
    )

    if gen_cache is None:
        ev = evaluate_conditions(
            model, tok, facts, ctx, conds,
            donor_states=donor_states, donor_rows=ctx.rows, own_states=own,
            site=site, layer=lb, batch_size=batch_size,
            max_new_tokens=max_new_tokens, device=device, position=position,
        )
    else:
        cache_keys = {
            NO_PATCH: ("no_patch", B, seed, max_new_tokens),
            SELF_PATCH: ("self_patch", B, site, position, lb, seed, max_new_tokens),
        }
        ev = evaluate_conditions(
            model, tok, facts, ctx, [c for c in conds if c.name not in cache_keys],
            donor_states=donor_states, donor_rows=ctx.rows, own_states=own,
            site=site, layer=lb, batch_size=batch_size,
            max_new_tokens=max_new_tokens, device=device, position=position,
        )
        per_row_map, cond_map = ev["per_row"], ev["conditions"]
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
                sub_ev = evaluate_conditions(
                    model, tok, facts, sub_ctx, [c],
                    donor_states=donor_states[idx_t.to(donor_states.device)],
                    donor_rows=sub_ctx.rows,
                    own_states=own[idx_t.to(own.device)],
                    site=site, layer=lb, batch_size=batch_size,
                    max_new_tokens=max_new_tokens, device=device, position=position,
                )
                sub_pr = sub_ev["per_row"][c.name]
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
        ev["conditions"] = {c.name: cond_map[c.name] for c in conds}
        ev["per_row"] = {c.name: per_row_map[c.name] for c in conds}

    per_row = ev.pop("per_row")
    paired_tests(facts, ctx.rows, per_row, ev["conditions"], "map:rotation")
    donor_acc = float(ev["conditions"]["map:rotation"]["correct"]["acc"])
    self_acc = float(ev["conditions"]["self_patch"]["correct"]["acc"])
    return {
        "method": method,
        "donor": A,
        "recipient": B,
        "layers": [la, lb],
        "site": site,
        "position": position,
        "controls_mode": controls_mode,
        "n_fit": len(fit.rows),
        "n_dev": len(fit.dev_rows),
        "identity_check": id_check,
        "selection_info": sel_info,
        "donor_over_self_ratio": donor_acc / self_acc if self_acc > 0 else float("nan"),
        **ev,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=128)
    ap.add_argument("--methods", nargs="+", default=list(ALL_LAYER_METHODS), choices=ALL_LAYER_METHODS)
    ap.add_argument("--pairs", default="all132", choices=("primary", "all132"))
    ap.add_argument("--n-perm", type=int, default=200, help="permutations for null-calibrated selectors")
    ap.add_argument("--alpha", type=float, default=0.05, help="significance level for null-calibrated selectors")
    ap.add_argument("--k", type=int, default=10, help="neighbor count for mKNN selectors")
    ap.add_argument("--controls", default="none", choices=("full", "none"))
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    pairs = list(ALL_12X12_PAIRS if args.pairs == "all132" else PRIMARY_PAIRS)
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)

    if args.dry_run:
        for method in args.methods:
            n_run = sum(
                not (layer_baseline_out_path(results_dir, method, a, b).exists() and not args.force)
                for b in rec_order for a in by_rec[b]
            )
            n_tot = sum(len(by_rec[b]) for b in rec_order)
            print(f"  [layer:{method:16s}] shard={args.shard_id}/{args.num_shards}: run={n_run}, skip={n_tot - n_run}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        if not any(args.force or not layer_baseline_out_path(results_dir, m, A, B).exists() for m in args.methods for A in by_rec[B]):
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            bs = effective_batch_size(B, args.batch_size)
            verified_layers: set[int] = set()
            gen_cache: dict[tuple[Any, ...], dict[int, tuple[str, bool]]] = {}
            for method in args.methods:
                for A in by_rec[B]:
                    out_p = layer_baseline_out_path(results_dir, method, A, B)
                    if out_p.exists() and not args.force:
                        continue
                    out = run_layer_baseline_pair(
                        model, tok, facts,
                        cache_dir=cache_dir, results_dir=results_dir, method=method, A=A, B=B,
                        device=device, controls_mode=args.controls, seed=args.seed,
                        batch_size=bs, max_new_tokens=args.max_new_tokens, outliers=args.outliers,
                        limit_rows=args.limit_rows, verified_layers=verified_layers, gen_cache=gen_cache,
                        n_perm=args.n_perm, alpha=args.alpha, k=args.k,
                    )
                    dump_json(out, out_p)
                    log.info(
                        "wrote %s (%s L%s: donor=%.3f self=%.3f)",
                        out_p, method, out["layers"],
                        out["conditions"]["map:rotation"]["correct"]["acc"],
                        out["conditions"]["self_patch"]["correct"]["acc"],
                    )


if __name__ == "__main__":
    main()
