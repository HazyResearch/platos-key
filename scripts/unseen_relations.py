"""Section 4.1: 4-fold held-out relation cross-validation across all 132 pairs (Table 3)."""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.data import (
    ALL_12X12_PAIRS,
    MODELS,
    PRIMARY_PAIRS,
    RELATION_FOLDS_4,
    STITCHING_PAIRS,
    Fact,
    assert_relation_and_subject_disjoint,
    dedupe,
    dump_json,
    effective_batch_size,
    load_facts,
    relation_fold_split,
    relation_rows,
    require_disjoint,
    resolve_pair_layers,
    sample_rows,
)
from platos_key.eval import (
    EvalContexts,
    FitStates,
    accuracy_summary,
    build_contexts,
    build_transfer_conditions,
    evaluate_conditions,
    filter_outliers_rows,
    load_fit_states,
    paired_tests,
    self_patch_states,
)
from platos_key.extract import ActivationStore, both_recall_rows, load_pair, num_layers, pick_device, split_rows
from platos_key.maps import PlatosKey

log = logging.getLogger("platos_key")


def unseen_out_path(results_dir: Path, A: str, B: str) -> Path:
    return results_dir / "unseen_relations" / f"{A}__{B}.json"


def run_unseen_relations_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    A: str,
    B: str,
    layers: Sequence[int],
    device: torch.device | str,
    folds: Sequence[Sequence[str]] = RELATION_FOLDS_4,
    site: str = "resid",
    position: str = "subj",
    controls_mode: str = "full",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
) -> dict[str, Any]:
    """Run 4-fold relation-disjoint cross-validation for one directed pair (A -> B)."""
    la, lb = int(layers[0]), int(layers[1])
    if position == "subj" and lb >= num_layers(model):
        raise ValueError(f"recipient layer {lb} >= n_layers={num_layers(model)}")

    full_fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    all_rel_map = PlatosKey().fit(full_fit.Z_A, full_fit.Z_B)

    train_both = both_recall_rows(cache_dir, [A, B], "train")
    test_rows = sample_rows(both_recall_rows(cache_dir, [A, B], "test"), limit_rows, seed, "eval")
    rec_ok = ActivationStore(cache_dir, B).native()["correct"]
    full_ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "test"), seed)
    if not full_ctx.rows:
        raise ValueError(f"{A}->{B}: no eligible test rows")
    require_disjoint(fit=full_fit.rows, eval=full_ctx.rows)

    own_all, id_check = self_patch_states(
        model, tok, facts, full_ctx.rows, site, lb,
        position=position, batch_size=batch_size, max_new_tokens=max_new_tokens, device=device,
    )
    donor_all = ActivationStore(cache_dir, A).load(site, position, la, full_ctx.rows).to(device)
    pos_in_full = {r: idx for idx, r in enumerate(full_ctx.rows)}

    fold_reports: list[dict[str, Any]] = []
    pooled_rows: list[int] = []
    pooled_per_row: dict[str, dict[str, list]] = {}
    per_rel: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))

    for fold_idx, held_out in enumerate(folds):
        fold_train_pool, fold_test_rows = relation_fold_split(facts, train_both, full_ctx.rows, held_out)
        if not fold_test_rows:
            continue
        fit_raw = dedupe(facts, fold_train_pool, position)
        fit_rows, orep = filter_outliers_rows(cache_dir, A, B, fit_raw, site, position, la, lb, outliers=outliers, device=device)
        assert_relation_and_subject_disjoint(facts, fit_rows, fold_test_rows)

        ZA, ZB = load_pair(cache_dir, A, B, fit_rows, site, position, la, lb, device)
        rel_pos, rel_labels = relation_rows(facts, fit_rows, fold_train_pool, position)
        fold_fit = FitStates(
            rows=fit_rows,
            dev_rows=[],
            Z_A=ZA,
            Z_B=ZB,
            relations=[facts[i].relation for i in fit_rows],
            relation_states=(ZB[rel_pos], rel_labels),
            outlier_report=orep,
        )
        unseen_map = PlatosKey().fit(ZA, ZB)

        f_idx = [pos_in_full[r] for r in fold_test_rows]
        f_idx_t = torch.as_tensor(f_idx, dtype=torch.long)
        fold_ctx = EvalContexts(
            kind=full_ctx.kind,
            rows=fold_test_rows,
            encs=[full_ctx.encs[i] for i in f_idx],
            partners=[full_ctx.partners[i] for i in f_idx],
            dropped=[],
        )
        conds = build_transfer_conditions(
            unseen_map, fold_fit, facts, fold_ctx,
            lambda ids: ActivationStore(cache_dir, B).load(site, position, lb, ids),
            extra_maps={"all_relations_rotation": all_rel_map},
            controls_mode=controls_mode, seed=seed,
        )
        res = evaluate_conditions(
            model, tok, facts, fold_ctx, conds,
            donor_states=donor_all[f_idx_t.to(donor_all.device)],
            donor_rows=fold_ctx.rows,
            own_states=own_all[f_idx_t],
            site=site, layer=lb, batch_size=batch_size,
            max_new_tokens=max_new_tokens, device=device, position=position,
        )
        per_row = res.pop("per_row")
        paired_tests(facts, fold_ctx.rows, per_row, res["conditions"], "map:rotation")
        fold_reports.append(
            {"fold": fold_idx, "held_out_relations": list(held_out), "n_fit": len(fit_rows), "n_eval": len(fold_ctx.rows), "conditions": res["conditions"]}
        )
        pooled_rows.extend(fold_ctx.rows)
        for cname, pr in per_row.items():
            bucket = pooled_per_row.setdefault(cname, {"correct": [], "valid": [], "gen": []})
            bucket["correct"].extend(pr["correct"])
            bucket["valid"].extend(pr["valid"])
            bucket["gen"].extend(pr["gen"])
            if cname in ("map:rotation", "map:all_relations_rotation", "self_patch"):
                for r_id, c_val, v_val in zip(fold_ctx.rows, pr["correct"], pr["valid"]):
                    if v_val:
                        per_rel[facts[r_id].relation][cname].append(bool(c_val))

    if not pooled_rows:
        raise ValueError(f"{A}->{B}: no relation fold produced eligible test rows")
    pooled_conds = {
        cname: {
            "correct": accuracy_summary([c for c, v in zip(pr["correct"], pr["valid"]) if v]),
            "n_valid": int(sum(pr["valid"])),
            "n_total": len(pooled_rows),
        }
        for cname, pr in pooled_per_row.items()
    }
    paired_tests(facts, pooled_rows, pooled_per_row, pooled_conds, "map:rotation")

    per_rel_summary = {
        rel: {
            "n": len(d["map:rotation"]),
            "unseen_rotation": sum(d["map:rotation"]) / max(1, len(d["map:rotation"])),
            "all_relations_rotation": sum(d["map:all_relations_rotation"]) / max(1, len(d["map:all_relations_rotation"])),
            "self_patch": sum(d["self_patch"]) / max(1, len(d["self_patch"])),
        }
        for rel, d in sorted(per_rel.items())
    }
    return {
        "donor": A,
        "recipient": B,
        "layers": [la, lb],
        "n_rows": len(pooled_rows),
        "identity_check": id_check,
        "conditions": pooled_conds,
        "per_relation": per_rel_summary,
        "folds": fold_reports,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=64)
    ap.add_argument("--pairs", default="all132", choices=("all132", "primary", "default"))
    ap.add_argument("--controls", default="full", choices=("full", "none"))
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    pairs = list(ALL_12X12_PAIRS if args.pairs == "all132" else (PRIMARY_PAIRS if args.pairs == "primary" else STITCHING_PAIRS))
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)

    if args.dry_run:
        for b in rec_order:
            for a in by_rec[b]:
                done = unseen_out_path(results_dir, a, b).exists() and not args.force
                print(f"  {a:15s} -> {b:15s}  4 folds  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        pending = [A for A in by_rec[B] if args.force or not unseen_out_path(results_dir, A, B).exists()]
        if not pending:
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            bs = effective_batch_size(B, args.batch_size)
            for A in pending:
                layers = resolve_pair_layers(results_dir, A, B)
                out = run_unseen_relations_pair(
                    model, tok, facts,
                    cache_dir=cache_dir, A=A, B=B, layers=layers, device=device,
                    controls_mode=args.controls, seed=args.seed, batch_size=bs,
                    max_new_tokens=args.max_new_tokens, outliers=args.outliers, limit_rows=args.limit_rows,
                )
                out_p = unseen_out_path(results_dir, A, B)
                dump_json(out, out_p)
                c = out["conditions"]
                log.info(
                    "wrote %s (unseen=%.3f all_rel=%.3f self=%.3f)",
                    out_p,
                    c["map:rotation"]["correct"]["acc"],
                    c["map:all_relations_rotation"]["correct"]["acc"],
                    c["self_patch"]["correct"]["acc"],
                )


if __name__ == "__main__":
    main()
