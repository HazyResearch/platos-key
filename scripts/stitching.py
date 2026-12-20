"""Section 4.1: End-to-end KL stitching adapters vs. Plato's Key on 6 cross-family pairs (Table 4)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.data import (
    MODELS,
    PRIMARY_PAIRS,
    RELATION_FOLDS_4,
    STITCHING_PAIRS,
    Fact,
    assert_relation_and_subject_disjoint,
    dedupe,
    dump_json,
    effective_batch_size,
    entity_key,
    load_facts,
    relation_fold_split,
    require_disjoint,
    resolve_pair_layers,
    sample_rows,
    unseen_answer_mask,
)
from platos_key.eval import (
    accuracy_summary,
    build_contexts,
    build_transfer_conditions,
    evaluate_conditions,
    filter_outliers_rows,
    paired_sign_flip_test,
    paired_tests,
    self_patch_states,
)
from platos_key.extract import ActivationStore, both_recall_rows, load_pair, pick_device, split_rows
from platos_key.maps import PlatosKey
from platos_key.stitching import precompute_teacher_probs, tune_e2e_stitcher

log = logging.getLogger("platos_key")


def e2e_stitch_out_path(results_dir: Path, A: str, B: str) -> Path:
    return results_dir / "e2e_stitching" / f"{A}__{B}.json"


def _run_stitch_regime(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    A: str,
    B: str,
    la: int,
    lb: int,
    train_pool: Sequence[int],
    dev_pool: Sequence[int],
    test_pool: Sequence[int],
    train_partner_pool: Sequence[int],
    dev_partner_pool: Sequence[int],
    test_partner_pool: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    outliers: str = "drop",
    seed: int = 0,
    eval_batch_size: int = 128,
    train_batch_size: int = 32,
    epochs: int = 15,
    patience: int = 4,
    lrs: Sequence[float] = (3e-4, 1e-3),
    max_new_tokens: int = 24,
    limit_rows: Optional[int] = None,
    check_relation_disjoint: bool = False,
) -> dict[str, Any]:
    """Fit Plato's Key, E2E linear stitcher, and E2E residual MLP stitcher on one split regime."""
    sa, sb = ActivationStore(cache_dir, A), ActivationStore(cache_dir, B)
    rec_ok = sb.native()["correct"]

    fit_raw = dedupe(facts, train_pool, position)
    fit_rows, _ = filter_outliers_rows(cache_dir, A, B, fit_raw, site, position, la, lb, outliers=outliers, device=device)
    require_disjoint(fit=fit_rows, dev=dev_pool, test=test_pool)
    if check_relation_disjoint:
        assert_relation_and_subject_disjoint(facts, fit_rows, test_pool)
        assert_relation_and_subject_disjoint(facts, dev_pool, test_pool)
    ZA_fit, ZB_fit = load_pair(cache_dir, A, B, fit_rows, site, position, la, lb, device)
    pk = PlatosKey().fit(ZA_fit, ZB_fit)

    tr_ctx = build_contexts(facts, sample_rows(list(train_pool), limit_rows, seed, "e2e_tr"), tok, "counterfactual", rec_ok, train_partner_pool, seed)
    dv_ctx = build_contexts(facts, sample_rows(list(dev_pool), limit_rows, seed, "e2e_dv"), tok, "counterfactual", rec_ok, dev_partner_pool, seed)
    te_ctx = build_contexts(facts, sample_rows(list(test_pool), limit_rows, seed, "e2e_te"), tok, "counterfactual", rec_ok, test_partner_pool, seed)
    if not tr_ctx.rows or not dv_ctx.rows or not te_ctx.rows:
        raise ValueError(f"{A}->{B}: empty counterfactual split (tr={len(tr_ctx.rows)}, dv={len(dv_ctx.rows)}, te={len(te_ctx.rows)})")
    require_disjoint(train=tr_ctx.rows, dev=dv_ctx.rows, test=te_ctx.rows)

    tr_donor = sa.load(site, position, la, tr_ctx.rows).to(device)
    tr_own = sb.load(site, position, lb, tr_ctx.rows)
    dv_donor = sa.load(site, position, la, dv_ctx.rows).to(device)
    dv_own = sb.load(site, position, lb, dv_ctx.rows)

    tr_probe, _, tr_teacher = precompute_teacher_probs(
        model, tok, facts, tr_ctx, tr_own,
        site=site, layer=lb, position=position, batch_size=eval_batch_size, device=device,
    )
    dv_probe, _, dv_teacher = precompute_teacher_probs(
        model, tok, facts, dv_ctx, dv_own,
        site=site, layer=lb, position=position, batch_size=eval_batch_size, device=device,
    )

    fit_kw = dict(
        pk_init=pk,
        Z_A_train_fit=ZA_fit,
        Z_B_train_fit=ZB_fit,
        train_probe_encs=tr_probe,
        train_donor_states=tr_donor,
        train_teacher_probs=tr_teacher,
        dev_probe_encs=dv_probe,
        dev_donor_states=dv_donor,
        dev_teacher_probs=dv_teacher,
        site=site,
        layer=lb,
        position=position,
        device=device,
    )
    lin_map, lin_log = tune_e2e_stitcher(
        "linear", model, tok, lrs=lrs, epochs=epochs, batch_size=train_batch_size, patience=patience, seed=seed, **fit_kw
    )
    mlp_map, mlp_log = tune_e2e_stitcher(
        "mlp", model, tok, lrs=lrs, epochs=epochs, batch_size=train_batch_size, patience=patience, seed=seed, **fit_kw
    )
    del tr_teacher, dv_teacher, tr_donor, dv_donor

    own_te, id_check = self_patch_states(
        model, tok, facts, te_ctx.rows, site, lb,
        position=position, batch_size=eval_batch_size, max_new_tokens=max_new_tokens,
        device=device, allow_low_control_changed=(len(te_ctx.rows) < 20),
    )
    te_donor = sa.load(site, position, la, te_ctx.rows).to(device)
    conds = build_transfer_conditions(
        pk, None, facts, te_ctx,
        extra_maps={"e2e_linear_stitch": lin_map, "e2e_mlp_stitch": mlp_map},
        controls_mode="none", seed=seed,
    )
    ev = evaluate_conditions(
        model, tok, facts, te_ctx, conds,
        donor_states=te_donor, donor_rows=te_ctx.rows, own_states=own_te,
        site=site, layer=lb, position=position,
        batch_size=eval_batch_size, max_new_tokens=max_new_tokens, device=device,
    )
    per_row = ev.pop("per_row")
    paired_tests(facts, te_ctx.rows, per_row, ev["conditions"], "map:rotation")
    clusters = [entity_key(facts[r].subject) for r in te_ctx.rows]
    extra_tests = {
        "e2e_linear_vs_rotation": paired_sign_flip_test(per_row["map:e2e_linear_stitch"]["correct"], per_row["map:rotation"]["correct"], clusters),
        "e2e_mlp_vs_rotation": paired_sign_flip_test(per_row["map:e2e_mlp_stitch"]["correct"], per_row["map:rotation"]["correct"], clusters),
    }

    unseen_map = unseen_answer_mask(facts, train_pool, te_ctx.rows)
    by_answer_novelty = {
        cname: {
            "unseen_answer": accuracy_summary([c for r, c in zip(te_ctx.rows, pr["correct"]) if unseen_map[r]]),
            "seen_answer": accuracy_summary([c for r, c in zip(te_ctx.rows, pr["correct"]) if not unseen_map[r]]),
        }
        for cname, pr in per_row.items()
    }
    return {
        "n_fit": len(fit_rows),
        "n_train_prompts": len(tr_ctx.rows),
        "n_dev_prompts": len(dv_ctx.rows),
        "n_test_prompts": len(te_ctx.rows),
        "n_test_unseen_answers": sum(1 for r in te_ctx.rows if unseen_map[r]),
        "identity_check": id_check,
        "tuning": {"e2e_linear_stitch": lin_log, "e2e_mlp_stitch": mlp_log},
        "by_answer_novelty": by_answer_novelty,
        "extra_paired_tests": extra_tests,
        **ev,
    }


def run_e2e_stitching_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    A: str,
    B: str,
    layers: Sequence[int],
    device: torch.device | str,
    held_out_relations: Sequence[str] = RELATION_FOLDS_4[0],
    site: str = "resid",
    position: str = "subj",
    outliers: str = "drop",
    seed: int = 0,
    eval_batch_size: int = 128,
    train_batch_size: int = 32,
    epochs: int = 15,
    patience: int = 4,
    lrs: Sequence[float] = (3e-4, 1e-3),
    max_new_tokens: int = 24,
    limit_rows: Optional[int] = None,
) -> dict[str, Any]:
    """Run all-relations and held-out unseen-relations E2E stitching for (A -> B)."""
    la, lb = int(layers[0]), int(layers[1])
    tr_all, dv_all, te_all = split_rows(cache_dir, "train"), split_rows(cache_dir, "dev"), split_rows(cache_dir, "test")
    tr_both = both_recall_rows(cache_dir, [A, B], "train")
    dv_both = both_recall_rows(cache_dir, [A, B], "dev")
    te_both = both_recall_rows(cache_dir, [A, B], "test")

    shared = dict(
        cache_dir=cache_dir, A=A, B=B, la=la, lb=lb, device=device,
        site=site, position=position, outliers=outliers, seed=seed,
        eval_batch_size=eval_batch_size, train_batch_size=train_batch_size,
        epochs=epochs, patience=patience, lrs=lrs, max_new_tokens=max_new_tokens, limit_rows=limit_rows,
    )
    all_rel = _run_stitch_regime(
        model, tok, facts,
        train_pool=tr_both, dev_pool=dv_both, test_pool=te_both,
        train_partner_pool=tr_all, dev_partner_pool=dv_all, test_partner_pool=te_all,
        check_relation_disjoint=False, **shared,
    )

    held = set(held_out_relations)
    tr_seen, te_unseen = relation_fold_split(facts, tr_both, te_both, held_out_relations)
    unseen_rel = _run_stitch_regime(
        model, tok, facts,
        train_pool=tr_seen,
        dev_pool=[r for r in dv_both if facts[r].relation not in held],
        test_pool=te_unseen,
        train_partner_pool=[r for r in tr_all if facts[r].relation not in held],
        dev_partner_pool=[r for r in dv_all if facts[r].relation not in held],
        test_partner_pool=[r for r in te_all if facts[r].relation in held],
        check_relation_disjoint=True, **shared,
    )
    return {
        "donor": A,
        "recipient": B,
        "layers": [la, lb],
        "site": site,
        "position": position,
        "held_out_relations": list(held_out_relations),
        "all_relations": all_rel,
        "unseen_relations": unseen_rel,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=128)
    ap.add_argument("--pairs", default="default", choices=("default", "primary"), help="default: 6 cross-family pairs")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--train-batch-size", type=int, default=32)
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    pairs = list(PRIMARY_PAIRS if args.pairs == "primary" else STITCHING_PAIRS)
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)

    if args.dry_run:
        for b in rec_order:
            for a in by_rec[b]:
                done = e2e_stitch_out_path(results_dir, a, b).exists() and not args.force
                print(f"  [stitching] {a:15s} -> {b:15s}  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        pending = [A for A in by_rec[B] if args.force or not e2e_stitch_out_path(results_dir, A, B).exists()]
        if not pending:
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            eval_bs = effective_batch_size(B, args.batch_size)
            for A in pending:
                layers = resolve_pair_layers(results_dir, A, B)
                doc = run_e2e_stitching_pair(
                    model, tok, facts,
                    cache_dir=cache_dir, A=A, B=B, layers=layers, device=device,
                    outliers=args.outliers, seed=args.seed, eval_batch_size=eval_bs,
                    train_batch_size=args.train_batch_size, epochs=args.epochs, patience=args.patience,
                    max_new_tokens=args.max_new_tokens, limit_rows=args.limit_rows,
                )
                out_p = e2e_stitch_out_path(results_dir, A, B)
                dump_json(doc, out_p)
                ar = doc["all_relations"]["conditions"]
                log.info(
                    "wrote %s (rot=%.3f lin=%.3f mlp=%.3f self=%.3f)",
                    out_p,
                    ar["map:rotation"]["correct"]["acc"],
                    ar["map:e2e_linear_stitch"]["correct"]["acc"],
                    ar["map:e2e_mlp_stitch"]["correct"]["acc"],
                    ar["self_patch"]["correct"]["acc"],
                )


if __name__ == "__main__":
    main()
