"""Section 4.2: Shared Generalized Procrustes Analysis (GPA) space across all 12 models (Fig. 2, Table 5)."""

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
    build_contexts,
    build_transfer_conditions,
    evaluate_conditions,
    load_fit_states,
    self_patch_states,
)
from platos_key.extract import ActivationStore, both_recall_rows, pick_device, split_rows
from platos_key.maps import PlatosKey
from platos_key.shared_space import GPAHub, canonical_layers_from_selection, load_view_train_states

log = logging.getLogger("platos_key")


def gpa_out_path(results_dir: Path, A: str, B: str, weighting: str = "uniform") -> Path:
    subdir = "gpa_hub" if weighting == "uniform" else f"gpa_hub_{weighting}"
    return results_dir / subdir / f"{A}__{B}.json"


def fit_all_gpa_hubs(
    facts: Sequence[Fact],
    cache_dir: Path,
    models: Sequence[str],
    canon_layers: dict[str, dict[str, int]],
    ranks: Sequence[int],
    *,
    site: str = "resid",
    position: str = "subj",
    outliers: str = "drop",
    device: torch.device | str = "cpu",
    n_iters: int = 25,
    weighting: str = "uniform",
) -> dict[str, Any]:
    """Fit shared GPA consensus spaces at all requested ranks using each model's fixed median layer."""
    rec_data = {
        m: load_view_train_states(facts, cache_dir, m, int(canon_layers[m]["rec"]), site=site, position=position, outliers=outliers)
        for m in models
    }
    hubs: dict[int, GPAHub] = {}
    for r in ranks:
        hub = GPAHub(rank=int(r), n_iters=n_iters, weighting=weighting).fit(rec_data, device=device)
        hubs[int(r)] = hub
        log.info(
            "GPA shared space r=%d (used=%d): %d pool rows, %d iters, final_mse=%.5f",
            r, hub.rank_used, len(hub.consensus_rows), len(hub.history),
            hub.history[-1]["mse_per_row"] if hub.history else float("nan"),
        )
    return {"rec_data": rec_data, "hubs": hubs, "top_rank": max(int(r) for r in ranks)}


def run_gpa_recipient(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    B: str,
    donors: Sequence[str],
    canon_layers: dict[str, dict[str, int]],
    hub_bundle: dict[str, Any],
    ranks: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate shared GPA space vs. direct fixed-layer transfer for all donors into loaded recipient B."""
    lb = int(canon_layers[B]["rec"])
    hubs: dict[int, GPAHub] = hub_bundle["hubs"]
    top_r = int(hub_bundle["top_rank"])

    rec_ok = ActivationStore(cache_dir, B).native()["correct"]
    test_all = split_rows(cache_dir, "test")
    results: dict[str, dict[str, Any]] = {}

    for A in donors:
        la = int(canon_layers[A]["rec"])
        test_rows = sample_rows(both_recall_rows(cache_dir, [A, B], "test"), limit_rows, seed, "eval")
        ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, test_all, seed)
        if not ctx.rows:
            raise ValueError(f"{A}->{B}: no eligible test rows")

        fit_can = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
        require_disjoint(fit=fit_can.rows, eval=ctx.rows)
        direct_can = PlatosKey().fit(fit_can.Z_A, fit_can.Z_B)
        direct_can.name = "direct_canonical"

        own, id_check = self_patch_states(
            model, tok, facts, ctx.rows, site, lb,
            position=position, batch_size=batch_size, max_new_tokens=max_new_tokens,
            device=device, allow_low_control_changed=(len(ctx.rows) < 20),
        )
        donor_rec = ActivationStore(cache_dir, A).load(site, position, la, ctx.rows).to(device)
        extra_maps = {f"gpa_sym_{r}": hubs[int(r)].make_pair_map(A, B, tag=f"gpa_sym_{r}") for r in ranks}
        conds = build_transfer_conditions(
            direct_can, None, facts, ctx, extra_maps=extra_maps, controls_mode="none", seed=seed
        )
        ev = evaluate_conditions(
            model, tok, facts, ctx, conds,
            donor_states=donor_rec, donor_rows=ctx.rows, own_states=own,
            site=site, layer=lb, position=position,
            batch_size=batch_size, max_new_tokens=max_new_tokens, device=device,
        )
        ev.pop("per_row", None)
        results[A] = {
            "donor": A,
            "recipient": B,
            "canonical_layers": {"donor": la, "recipient": lb},
            "ranks": [int(r) for r in ranks],
            "top_rank": top_r,
            "site": site,
            "position": position,
            "n_fit_direct_canonical": len(fit_can.rows),
            "identity_check": id_check,
            **ev,
        }
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=128)
    ap.add_argument("--pairs", default="all132", choices=("all132", "primary"))
    ap.add_argument("--ranks", default="256,512,1024,1536", help="comma-separated GPA ranks")
    ap.add_argument("--n-iters", type=int, default=25)
    ap.add_argument(
        "--weighting",
        default="uniform",
        choices=("uniform", "precision"),
        help="GPA consensus weighting: uniform (default) or Gauss-Markov LOO precision",
    )
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    ranks = tuple(int(x.strip()) for x in args.ranks.split(",") if x.strip())
    pairs = list(ALL_12X12_PAIRS if args.pairs == "all132" else PRIMARY_PAIRS)
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)
    all_models = sorted({m for p in pairs for m in p})

    if args.dry_run:
        for b in rec_order:
            for a in by_rec[b]:
                done = gpa_out_path(results_dir, a, b, args.weighting).exists() and not args.force
                print(f"  [shared_space:{args.weighting}] {a:15s} -> {b:15s}  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    canon_layers = canonical_layers_from_selection(results_dir, all_models)
    hub_bundle = fit_all_gpa_hubs(
        facts, cache_dir, all_models, canon_layers, ranks,
        outliers=args.outliers, device=device, n_iters=args.n_iters, weighting=args.weighting,
    )
    hub_subdir = "gpa_hub" if args.weighting == "uniform" else f"gpa_hub_{args.weighting}"
    if args.shard_id == 0:
        dump_json(
            {
                "models": all_models,
                "canonical_layers": canon_layers,
                "ranks": list(ranks),
                "weighting": args.weighting,
                "hubs": {
                    str(r): {
                        "rank_used": hub_bundle["hubs"][r].rank_used,
                        "n_consensus_rows": len(hub_bundle["hubs"][r].consensus_rows),
                        "history": hub_bundle["hubs"][r].history,
                        "var_explained": {m: v.var_explained for m, v in hub_bundle["hubs"][r].views.items()},
                        "view_variances": dict(hub_bundle["hubs"][r].view_variances),
                        "consensus_weights": {m: v.consensus_weight for m, v in hub_bundle["hubs"][r].views.items()},
                    }
                    for r in ranks
                },
            },
            results_dir / hub_subdir / "hub_fit_summary.json",
        )

    top_r = int(hub_bundle["top_rank"])
    for B in rec_order:
        pending = [A for A in by_rec[B] if args.force or not gpa_out_path(results_dir, A, B, args.weighting).exists()]
        if not pending:
            log.info("recipient %s: all %d GPA pairs complete", B, len(by_rec[B]))
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            outs = run_gpa_recipient(
                model, tok, facts,
                cache_dir=cache_dir, B=B, donors=pending,
                canon_layers=canon_layers, hub_bundle=hub_bundle, ranks=ranks,
                device=device, seed=args.seed, batch_size=effective_batch_size(B, args.batch_size),
                max_new_tokens=args.max_new_tokens, outliers=args.outliers, limit_rows=args.limit_rows,
            )
            for A, doc in outs.items():
                out_p = gpa_out_path(results_dir, A, B, args.weighting)
                dump_json(doc, out_p)
                c = doc["conditions"]
                log.info(
                    "wrote %s (direct=%.3f gpa_%d=%.3f self=%.3f)",
                    out_p,
                    c["map:direct_canonical"]["correct"]["acc"],
                    top_r,
                    c[f"map:gpa_sym_{top_r}"]["correct"]["acc"],
                    c["self_patch"]["correct"]["acc"],
                )


if __name__ == "__main__":
    main()
