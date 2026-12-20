"""Section 4.2: Multi-hop composition up to 11 hops on 12 paths vs. shared GPA space (Fig. 5b, Table 5)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, loaded_model, setup_run
from platos_key.chaining import LRUMapCache
from platos_key.data import (
    MODEL_NAMES,
    MODELS,
    Fact,
    dump_json,
    effective_batch_size,
    load_facts,
    sample_rows,
    shard_models_balanced,
)
from platos_key.eval import build_contexts, build_transfer_conditions, evaluate_conditions, self_patch_states
from platos_key.extract import ActivationStore, both_recall_rows, pick_device, split_rows
from platos_key.shared_space import (
    GPAHub,
    build_multihop_trajectories,
    canonical_layers_from_selection,
    fit_multihop_maps,
    load_view_train_states,
)

log = logging.getLogger("platos_key")


def multihop_out_path(results_dir: Path, A: str, C: str) -> Path:
    return results_dir / "multihop" / f"{A}__{C}.json"


def run_multihop_trajectory(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    traj: dict[str, Any],
    canon_rec_layers: dict[str, int],
    gpa_hub: Optional[GPAHub],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
    disjoint_ks: Sequence[int] = (2, 3, 4),
    map_cache: Optional[LRUMapCache] = None,
) -> dict[str, Any]:
    """Evaluate k = 1..11 multi-hop chains (both bridge orders), disjoint k = 2..4, and GPA space for (A -> C)."""
    A, C = traj["donor"], traj["recipient"]
    la, lc = int(canon_rec_layers[A]), int(canon_rec_layers[C])

    strong_maps, strong_meta = fit_multihop_maps(
        facts, cache_dir, A, C, traj["strong_first_bridges"], canon_rec_layers,
        site=site, position=position, outliers=outliers, seed=seed, device=device,
        prefix="strong", include_disjoint_ks=disjoint_ks, map_cache=map_cache,
    )
    weak_maps, weak_meta = fit_multihop_maps(
        facts, cache_dir, A, C, traj["weak_first_bridges"], canon_rec_layers,
        site=site, position=position, outliers=outliers, seed=seed, device=device,
        prefix="weak", include_disjoint_ks=(), map_cache=map_cache,
    )

    main_map = strong_maps.pop("strong_hop1_direct")
    main_map.name = "hop1_direct"
    weak_maps.pop("weak_hop1_direct", None)

    extra_maps: dict[str, Any] = {**strong_maps, **weak_maps}
    if gpa_hub is not None:
        tag = f"gpa_sym_{gpa_hub.rank_used}"
        extra_maps[tag] = gpa_hub.make_pair_map(A, C, tag=tag)

    rec_ok = ActivationStore(cache_dir, C).native()["correct"]
    test_rows = sample_rows(both_recall_rows(cache_dir, [A, C], "test"), limit_rows, seed, "eval")
    ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "test"), seed)
    if not ctx.rows:
        raise ValueError(f"{A}->{C}: no eligible test rows")

    own, id_check = self_patch_states(
        model, tok, facts, ctx.rows, site, lc,
        position=position, batch_size=batch_size, max_new_tokens=max_new_tokens,
        device=device, allow_low_control_changed=(len(ctx.rows) < 20),
    )
    donor_all = ActivationStore(cache_dir, A).load(site, position, la, ctx.rows).to(device)
    conds = build_transfer_conditions(main_map, None, facts, ctx, extra_maps=extra_maps, controls_mode="none", seed=seed)
    ev = evaluate_conditions(
        model, tok, facts, ctx, conds,
        donor_states=donor_all, donor_rows=ctx.rows, own_states=own,
        site=site, layer=lc, position=position,
        batch_size=batch_size, max_new_tokens=max_new_tokens, device=device,
    )
    ev.pop("per_row", None)
    return {
        "donor": A,
        "recipient": C,
        "canonical_layers": canon_rec_layers,
        "strong_first_bridges": traj["strong_first_bridges"],
        "weak_first_bridges": traj["weak_first_bridges"],
        "site": site,
        "position": position,
        "identity_check": id_check,
        "strong_meta": strong_meta,
        "weak_meta": weak_meta,
        **ev,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, default_batch_size=128)
    ap.add_argument("--hub-rank", type=int, default=1536)
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)
    trajs = build_multihop_trajectories(MODEL_NAMES)
    by_rec = {t["recipient"]: t for t in trajs}
    rec_order = shard_models_balanced(sorted(by_rec), args.shard_id, args.num_shards)

    if args.dry_run:
        for c in rec_order:
            t = by_rec[c]
            done = multihop_out_path(results_dir, t["donor"], c).exists() and not args.force
            print(f"  [multihop] {t['donor']:15s} -> ... (11 hops) -> {c:15s}  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    canon = canonical_layers_from_selection(results_dir, MODEL_NAMES)
    canon_rec = {m: int(v["rec"]) for m, v in canon.items()}

    rec_data = {m: load_view_train_states(facts, cache_dir, m, canon_rec[m], outliers=args.outliers) for m in MODEL_NAMES}
    gpa_hub = GPAHub(rank=args.hub_rank).fit(rec_data, device=device)
    map_cache = LRUMapCache(max_entries=48)

    for C in rec_order:
        t = by_rec[C]
        A = t["donor"]
        out_p = multihop_out_path(results_dir, A, C)
        if out_p.exists() and not args.force:
            log.info("skip existing %s", out_p)
            continue
        with loaded_model(MODELS[C], device, args.dtype) as (model, tok):
            doc = run_multihop_trajectory(
                model, tok, facts,
                cache_dir=cache_dir, traj=t, canon_rec_layers=canon_rec, gpa_hub=gpa_hub,
                device=device, seed=args.seed, batch_size=effective_batch_size(C, args.batch_size),
                max_new_tokens=args.max_new_tokens, outliers=args.outliers,
                limit_rows=args.limit_rows, map_cache=map_cache,
            )
            dump_json(doc, out_p)
            c = doc["conditions"]
            log.info(
                "wrote %s (hop1=%.3f h5=%.3f h11=%.3f gpa=%.3f)",
                out_p,
                c["map:hop1_direct"]["correct"]["acc"],
                c.get("map:strong_hop5", {}).get("correct", {}).get("acc", float("nan")),
                c.get("map:strong_hop11", {}).get("correct", {}).get("acc", float("nan")),
                c.get(f"map:gpa_sym_{gpa_hub.rank_used}", {}).get("correct", {}).get("acc", float("nan")),
            )


if __name__ == "__main__":
    main()
