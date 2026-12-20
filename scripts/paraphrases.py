"""Section 4.1: Held-out paraphrase templates (t1, t2) with fixed t0 Plato's Key map (Table 3).

Two stages:
  --stage extract : Cache test-split residual activations and greedy recall for templates t in {1, 2}.
  --stage eval    : Fit Plato's Key on canonical t0 training states only and evaluate across
                    standard (0, 0), donor_paraphrase, recipient_paraphrase, and cross_template regimes.
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from _common import add_common_args, group_pairs_by_recipient, loaded_model, setup_run
from platos_key.data import (
    ALL_12X12_PAIRS,
    MODELS,
    PRIMARY_PAIRS,
    RELATION_TEMPLATES,
    TEMPLATE_LEAD,
    Fact,
    answers_overlap,
    dump_json,
    effective_batch_size,
    facts_digest,
    grade,
    load_facts,
    load_json,
    published_pair_layers,
    render,
    require_disjoint,
    resolve_pair_layers,
    sample_rows,
    shard_models_balanced,
    unseen_answer_mask,
)
from platos_key.eval import (
    CONTROLS,
    NO_PATCH,
    RANDOM_ROTATION,
    RELATION_MEAN_STATE,
    SHUFFLED_MAIN,
    UNROTATED,
    WRONG_DONOR,
    Condition,
    EvalContexts,
    RandomRotationControl,
    ShuffledMap,
    UnrotatedControl,
    accuracy_summary,
    evaluate_conditions,
    identity_check,
    load_fit_states,
    main_map_norm,
    paired_tests,
    wrong_donor_indices,
)
from platos_key.extract import (
    ActivationStore,
    EncodedPrompt,
    TokenizerPrefixError,
    encode_prompt,
    num_layers,
    pick_device,
    run_greedy,
    split_rows,
)
from platos_key.maps import DTYPE, PlatosKey

log = logging.getLogger("platos_key")
Tensor = torch.Tensor

SELF_SAME_TEMPLATE = "self_same_template"
SELF_CROSS_TEMPLATE = "self_cross_template"

PARAPHRASE_TEMPLATES: tuple[int, ...] = (1, 2)
REGIME_TEMPLATE_PAIRS: dict[str, tuple[tuple[int, int], ...]] = {
    "standard": ((0, 0),),
    "donor_paraphrase": ((1, 0), (2, 0)),
    "recipient_paraphrase": ((0, 1), (0, 2)),
    "cross_template": ((1, 2), (2, 1)),
}
ALL_TEMPLATE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 2), (2, 1),
)


def paraphrase_out_path(results_dir: Path, A: str, B: str) -> Path:
    return results_dir / "paraphrase" / f"{A}__{B}.json"


def template_has_cue_before(relation: str, template_id: int) -> bool:
    """True if relation cue words appear before {subject} in template_id."""
    head, _ = RELATION_TEMPLATES[relation][template_id].split("{subject}")
    return head != TEMPLATE_LEAD


def is_flipped_cue_order(relation: str, t_a: int, t_b: int) -> bool:
    return template_has_cue_before(relation, t_a) != template_has_cue_before(relation, t_b)


class ParaphraseTestStore:
    """Read/write test-only paraphrase activations and recall masks for template t in {1, 2}."""

    def __init__(self, cache_dir: str | Path, model_name: str, template_id: int):
        if template_id not in (1, 2):
            raise ValueError(f"ParaphraseTestStore expects template_id in (1, 2), got {template_id}")
        self.root = Path(cache_dir) / "paraphrase_test"
        self.model = model_name
        self.template_id = int(template_id)
        self.dir = self.root / model_name / f"t{self.template_id}"
        self._native_cache: Optional[dict[str, Any]] = None
        self._row_to_pos: Optional[dict[int, int]] = None
        self._layer_cache: dict[int, Tensor] = {}

    def exists(self) -> bool:
        return (self.dir / "meta.json").exists() and (self.dir / "native.pt").exists()

    def meta(self) -> dict[str, Any]:
        return load_json(self.dir / "meta.json")

    def layer_path(self, layer: int) -> Path:
        return self.dir / f"resid_subj_L{int(layer):03d}.pt"

    def has_layers(self, layers: Sequence[int]) -> bool:
        return self.exists() and all(self.layer_path(l).exists() for l in layers)

    def native(self) -> dict[str, Any]:
        if self._native_cache is None:
            self._native_cache = torch.load(self.dir / "native.pt", map_location="cpu", weights_only=False)
            self._row_to_pos = {int(r): i for i, r in enumerate(self._native_cache["rows"])}
        return self._native_cache

    def _pos_map(self) -> dict[int, int]:
        self.native()
        assert self._row_to_pos is not None
        return self._row_to_pos

    def valid_rows(self) -> set[int]:
        nat = self.native()
        return {int(r) for r, v in zip(nat["rows"], nat["valid"].tolist()) if v}

    def recalled_rows(self) -> set[int]:
        nat = self.native()
        return {int(r) for r, v, c in zip(nat["rows"], nat["valid"].tolist(), nat["correct"].tolist()) if v and c}

    def load(self, layer: int, fact_ids: Sequence[int]) -> Tensor:
        lyr = int(layer)
        if lyr not in self._layer_cache:
            self._layer_cache[lyr] = torch.load(self.layer_path(lyr), map_location="cpu", weights_only=True)
        pmap = self._pos_map()
        pos = torch.as_tensor([pmap[int(r)] for r in fact_ids], dtype=torch.long)
        return self._layer_cache[lyr][pos].float()


class TemplateView:
    """Uniform read interface across canonical t=0 (ActivationStore) and test-only t in {1, 2}."""

    def __init__(self, cache_dir: str | Path, model_name: str, template_id: int, test_rows: Sequence[int]):
        self.cache_dir = Path(cache_dir)
        self.model = model_name
        self.template_id = int(template_id)
        self.test_rows = [int(r) for r in test_rows]
        if self.template_id == 0:
            self._store0: Optional[ActivationStore] = ActivationStore(cache_dir, model_name)
            self._storep: Optional[ParaphraseTestStore] = None
            nat = self._store0.native()["correct"].bool()
            self._valid = set(self.test_rows)
            self._recalled = {r for r in self.test_rows if bool(nat[r])}
        else:
            self._store0 = None
            self._storep = ParaphraseTestStore(cache_dir, model_name, self.template_id)
            self._valid = self._storep.valid_rows()
            self._recalled = self._storep.recalled_rows()

    def valid_rows(self) -> set[int]:
        return self._valid

    def recalled_rows(self) -> set[int]:
        return self._recalled

    def load(self, layer: int, fact_ids: Sequence[int]) -> Tensor:
        if self.template_id == 0:
            assert self._store0 is not None
            return self._store0.load("resid", "subj", int(layer), fact_ids)
        assert self._storep is not None
        return self._storep.load(int(layer), fact_ids)


def needed_layers_for_model(results_dir: Path, model_name: str, n_layers: int, *, all_layers: bool = False) -> list[int]:
    """Return all selected donor/recipient layers for model_name (or 0..L-1 fallback)."""
    if all_layers:
        return list(range(0, n_layers))
    sel_dir = results_dir / "selection"
    found: set[int] = set()
    if sel_dir.exists():
        for p in sel_dir.glob("*__resid_subj.json"):
            stem = p.stem.removesuffix("__resid_subj")
            if "__" not in stem:
                continue
            a, b = stem.split("__", 1)
            if a != model_name and b != model_name:
                continue
            lyrs = (load_json(p).get("causal_dev") or {}).get("layers")
            if not lyrs or len(lyrs) != 2:
                continue
            if a == model_name:
                found.add(int(lyrs[0]))
            if b == model_name:
                found.add(int(lyrs[1]))
    if not found:
        for (a, b), (la, lb) in published_pair_layers(results_dir).items():
            if a == model_name:
                found.add(int(la))
            if b == model_name:
                found.add(int(lb))
    valid = sorted(l for l in found if 0 <= l <= n_layers)
    return valid if valid else list(range(0, n_layers))


def extract_paraphrase_test_model(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    model_name: str,
    cache_dir: str | Path,
    layers: Sequence[int],
    templates: Sequence[int] = PARAPHRASE_TEMPLATES,
    batch_size: int = 128,
    max_new_tokens: int = 24,
    device: torch.device | str = "cuda",
    force: bool = False,
) -> dict[int, dict[str, Any]]:
    """Extract test-only residual activations and greedy recall for template_id in {1, 2}."""
    test_rows = split_rows(cache_dir, "test")
    target_layers = sorted({int(l) for l in layers})
    sites = [("resid", l) for l in target_layers]
    metas: dict[int, dict[str, Any]] = {}

    for t in templates:
        store = ParaphraseTestStore(cache_dir, model_name, int(t))
        if store.has_layers(target_layers) and not force:
            metas[int(t)] = store.meta()
            log.info("skip %s t=%d: paraphrase test cache exists (%d layers)", model_name, t, len(target_layers))
            continue

        encs: list[EncodedPrompt] = []
        valid_positions: list[int] = []
        valid_mask = torch.zeros(len(test_rows), dtype=torch.bool)
        n_skipped = 0
        for pos, r in enumerate(test_rows):
            try:
                encs.append(encode_prompt(tok, render(facts[r], template_id=int(t))))
                valid_positions.append(pos)
                valid_mask[pos] = True
            except TokenizerPrefixError:
                n_skipped += 1

        gr = run_greedy(
            model, tok, encs,
            batch_size=batch_size, max_new_tokens=max_new_tokens, device=device,
            record_sites=sites, record_positions=("subj",),
        )
        correct = torch.zeros(len(test_rows), dtype=torch.bool)
        gen_text = [""] * len(test_rows)
        for j, pos in enumerate(valid_positions):
            gen_text[pos] = gr.gen_text[j]
            correct[pos] = grade(gr.gen_text[j], facts[test_rows[pos]]).correct

        store.dir.mkdir(parents=True, exist_ok=True)
        vpos_t = torch.as_tensor(valid_positions, dtype=torch.long)
        for lyr in target_layers:
            rec_v = gr.records[("resid", lyr, "subj")]
            full = torch.zeros((len(test_rows), rec_v.shape[1]), dtype=torch.float32)
            full[vpos_t] = rec_v.float()
            torch.save(full, store.layer_path(lyr))

        torch.save(
            {"rows": [int(r) for r in test_rows], "valid": valid_mask, "correct": correct, "gen_text": gen_text},
            store.dir / "native.pt",
        )
        meta = {
            "model": model_name,
            "template_id": int(t),
            "facts_digest": facts_digest(facts),
            "layers": target_layers,
            "n_test": len(test_rows),
            "n_valid": int(valid_mask.sum()),
            "n_tok_prefix_skipped": n_skipped,
            "n_recalled": int(correct.sum()),
            "recall_rate": float(correct.float().mean()) if len(test_rows) else 0.0,
        }
        dump_json(meta, store.dir / "meta.json")
        metas[int(t)] = meta
        log.info("extracted paraphrase test %s t=%d: %d/%d recalled (%.1f%%)", model_name, t, meta["n_recalled"], meta["n_test"], 100.0 * meta["recall_rate"])
    return metas


def build_template_contexts(
    facts: Sequence[Fact],
    rows: Sequence[int],
    tok: Any,
    *,
    template_id: int,
    partner_recalled: set[int],
    partner_pool: Sequence[int],
    seed: int = 0,
) -> EvalContexts:
    """Pair each test fact with a same-relation, different-subject, non-overlapping partner under template_id."""
    by_rel: dict[str, list[int]] = defaultdict(list)
    for j in partner_pool:
        if j in partner_recalled:
            by_rel[facts[j].relation].append(j)
    keep, encs, partners, dropped = [], [], [], []
    for i in rows:
        f = facts[i]
        pool = [j for j in by_rel[f.relation] if facts[j].subject != f.subject and not answers_overlap(facts[j], f)]
        if not pool:
            dropped.append(i)
            continue
        partner = random.Random(f"partner:{seed}:{i}").choice(pool)
        try:
            ep = encode_prompt(tok, render(facts[partner], template_id=int(template_id)))
        except TokenizerPrefixError:
            dropped.append(i)
            continue
        keep.append(i)
        encs.append(ep)
        partners.append(partner)
    return EvalContexts(f"counterfactual_t{template_id}", keep, encs, partners, dropped)


def _subset_summaries(per_row: dict[str, dict[str, list]], masks: dict[str, list[bool]]) -> dict[str, dict[str, Any]]:
    return {
        sname: {
            "n_subset": int(sum(mask)),
            "conditions": {
                cname: accuracy_summary([c for c, v, m in zip(pr["correct"], pr["valid"], mask) if v and m])
                for cname, pr in per_row.items()
            },
        }
        for sname, mask in masks.items()
    }


def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    return None if (num is None or den is None or den <= 0) else float(num) / float(den)


def run_paraphrase_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    A: str,
    B: str,
    layers: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    seed: int = 0,
    batch_size: int = 128,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
    verified_layers: Optional[set[int]] = None,
) -> dict[str, Any]:
    """Evaluate fixed t=0 Plato's Key across all 7 (t_A, t_B) paraphrase conditions for (A -> B)."""
    la, lb = int(layers[0]), int(layers[1])
    if lb >= num_layers(model):
        raise ValueError(f"recipient layer {lb} >= n_layers={num_layers(model)}")

    fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    main_map = PlatosKey().fit(fit.Z_A, fit.Z_B)
    target_norm = main_map_norm(main_map, fit.Z_A, fit.Z_B)
    ctrl_unrot = UnrotatedControl().fit(fit.Z_A, fit.Z_B)
    ctrl_rand = RandomRotationControl(seed).fit(fit.Z_A, fit.Z_B)
    ctrl_shuf = ShuffledMap(seed).fit(fit.Z_A, fit.Z_B, relations=fit.relations, target_norm=target_norm)

    Y = fit.Z_B.to(DTYPE)
    mu_global = Y.mean(0)
    RY, rels_fit = fit.relation_states[0].to(DTYPE).to(Y.device), fit.relation_states[1]
    by_rel_fit: dict[str, list[int]] = defaultdict(list)
    for idx_r, rel in enumerate(rels_fit):
        by_rel_fit[rel].append(idx_r)
    rel_mu = {rel: RY[idxs].mean(0) for rel, idxs in by_rel_fit.items()}

    test_rows = split_rows(cache_dir, "test")
    require_disjoint(fit=fit.rows, dev=fit.dev_rows, eval=test_rows)

    views_A = {t: TemplateView(cache_dir, A, t, test_rows) for t in (0, 1, 2)}
    views_B = {t: TemplateView(cache_dir, B, t, test_rows) for t in (0, 1, 2)}

    if verified_layers is None or lb not in verified_layers:
        chk_rows = sample_rows(sorted(views_B[0].recalled_rows()), min(64, len(views_B[0].recalled_rows())), seed, "idchk")
        chk_encs = [encode_prompt(tok, render(facts[r], template_id=0)) for r in chk_rows]
        chk = identity_check(
            model, tok, facts, chk_encs, site, lb,
            batch_size=batch_size, max_new_tokens=max_new_tokens, device=device, position=position,
        )
        chk.pop("states", None)
        if not chk["passed"]:
            raise RuntimeError(f"identity check failed for {B} L{lb}: {chk['failures']}")
        id_check = chk
        if verified_layers is not None:
            verified_layers.add(lb)
    else:
        id_check = {"passed": True, "cached_for_recipient_layer": lb}

    unseen_mask_all = unseen_answer_mask(facts, fit.rows, test_rows)
    by_template_pair: dict[str, Any] = {}
    raw_per_pair: dict[tuple[int, int], tuple[list[int], dict[str, dict[str, list]], dict[str, list[bool]]]] = {}

    for t_a, t_b in ALL_TEMPLATE_PAIRS:
        key = f"t{t_a}_to_t{t_b}"
        rec_a, rec_b = views_A[t_a].recalled_rows(), views_B[t_b].recalled_rows()
        valid_b_tA, b_rec_tA = views_B[t_a].valid_rows(), views_B[t_a].recalled_rows()

        eligible = sample_rows(sorted((rec_a & rec_b) & valid_b_tA), limit_rows, seed, f"para_{t_a}_{t_b}")
        ctx = build_template_contexts(
            facts, eligible, tok, template_id=t_b, partner_recalled=rec_b, partner_pool=test_rows, seed=seed
        )
        if not ctx.rows:
            by_template_pair[key] = {"t_A": t_a, "t_B": t_b, "n_rows": 0, "conditions": {}}
            continue

        donor_states = views_A[t_a].load(la, ctx.rows).to(device)
        self_same_states = views_B[t_b].load(lb, ctx.rows).to(device)
        self_cross_states = self_same_states if t_a == t_b else views_B[t_a].load(lb, ctx.rows).to(device)
        wd = wrong_donor_indices(facts, ctx.rows, seed, avoid=ctx.partners)
        rel_vals = torch.stack([rel_mu.get(facts[r].relation, mu_global) for r in ctx.rows]).float()

        conds: list[Condition] = [
            Condition(NO_PATCH, "none"),
            Condition("map:rotation", "map", main_map),
            Condition(SELF_SAME_TEMPLATE, "values", values=self_same_states),
        ]
        if t_a != t_b:
            conds.append(Condition(SELF_CROSS_TEMPLATE, "values", values=self_cross_states))
        conds.extend(
            [
                Condition(UNROTATED, "map", ctrl_unrot),
                Condition(RANDOM_ROTATION, "map", ctrl_rand),
                Condition(SHUFFLED_MAIN, "map", ctrl_shuf),
                Condition(WRONG_DONOR, "map", main_map, donor=wd),
                Condition(RELATION_MEAN_STATE, "values", values=rel_vals),
            ]
        )
        ev = evaluate_conditions(
            model, tok, facts, ctx, conds,
            donor_states=donor_states, donor_rows=ctx.rows, own_states=self_same_states,
            site=site, layer=lb, batch_size=batch_size, max_new_tokens=max_new_tokens,
            device=device, position=position, keep_rows=True,
        )
        per_row = ev.pop("per_row")
        if t_a == t_b:
            ev["conditions"][SELF_CROSS_TEMPLATE] = dict(ev["conditions"][SELF_SAME_TEMPLATE])
            per_row[SELF_CROSS_TEMPLATE] = {k: list(v) for k, v in per_row[SELF_SAME_TEMPLATE].items()}

        paired_tests(facts, ctx.rows, per_row, ev["conditions"], "map:rotation")
        cue_a = [template_has_cue_before(facts[r].relation, t_a) for r in ctx.rows]
        cue_b = [template_has_cue_before(facts[r].relation, t_b) for r in ctx.rows]
        masks = {
            "all": [True] * len(ctx.rows),
            "unseen_answer": [bool(unseen_mask_all[r]) for r in ctx.rows],
            "flipped_cue_order": [ca != cb for ca, cb in zip(cue_a, cue_b)],
            "same_cue_order": [ca == cb for ca, cb in zip(cue_a, cue_b)],
            "cue_after_to_before": [(not ca) and cb for ca, cb in zip(cue_a, cue_b)],
            "cue_before_to_after": [ca and (not cb) for ca, cb in zip(cue_a, cue_b)],
            "b_also_recalls_tA": [r in b_rec_tA for r in ctx.rows],
        }
        rot_acc = ev["conditions"]["map:rotation"]["correct"]["acc"]
        ss_acc = ev["conditions"][SELF_SAME_TEMPLATE]["correct"]["acc"]
        sc_acc = ev["conditions"][SELF_CROSS_TEMPLATE]["correct"]["acc"]
        by_template_pair[key] = {
            "t_A": t_a,
            "t_B": t_b,
            "n_rows": len(ctx.rows),
            "n_dropped": len(ctx.dropped),
            "conditions": ev["conditions"],
            "subsets": _subset_summaries(per_row, masks),
            "retention_vs_self_same": _ratio(rot_acc, ss_acc),
            "retention_vs_self_cross": _ratio(rot_acc, sc_acc),
            "best_control": max(ev["conditions"][c]["correct"]["acc"] for c in CONTROLS),
        }
        raw_per_pair[(t_a, t_b)] = (list(ctx.rows), per_row, masks)

    by_regime: dict[str, Any] = {}
    standard_rot: Optional[float] = None
    all_cond_names = (NO_PATCH, "map:rotation", SELF_SAME_TEMPLATE, SELF_CROSS_TEMPLATE, *CONTROLS)
    all_subset_names = (
        "all", "unseen_answer", "flipped_cue_order", "same_cue_order",
        "cue_after_to_before", "cue_before_to_after", "b_also_recalls_tA",
    )

    for rname, tpairs in REGIME_TEMPLATE_PAIRS.items():
        pooled_pr: dict[str, dict[str, list]] = {c: {"correct": [], "valid": []} for c in all_cond_names}
        pooled_masks: dict[str, list[bool]] = {s: [] for s in all_subset_names}
        n_total = 0
        for tp in tpairs:
            if tp not in raw_per_pair:
                continue
            r_rows, pr, masks = raw_per_pair[tp]
            n_total += len(r_rows)
            for c in all_cond_names:
                pooled_pr[c]["correct"].extend(pr[c]["correct"])
                pooled_pr[c]["valid"].extend(pr[c]["valid"])
            for s in all_subset_names:
                pooled_masks[s].extend(masks[s])

        cond_summary = {
            c: accuracy_summary([x for x, v in zip(pooled_pr[c]["correct"], pooled_pr[c]["valid"]) if v])
            for c in all_cond_names
        }
        rot = cond_summary["map:rotation"]["acc"] if n_total else None
        ss = cond_summary[SELF_SAME_TEMPLATE]["acc"] if n_total else None
        sc = cond_summary[SELF_CROSS_TEMPLATE]["acc"] if n_total else None
        if rname == "standard":
            standard_rot = rot
        by_regime[rname] = {
            "template_pairs": [list(tp) for tp in tpairs],
            "n_trials": n_total,
            "conditions": cond_summary,
            "subsets": _subset_summaries(pooled_pr, pooled_masks),
            "retention_vs_self_same": _ratio(rot, ss),
            "retention_vs_self_cross": _ratio(rot, sc),
            "retention_vs_standard": _ratio(rot, standard_rot),
            "best_control": max((cond_summary[c]["acc"] for c in CONTROLS), default=None) if n_total else None,
        }

    return {
        "donor": A,
        "recipient": B,
        "layers": [la, lb],
        "site": site,
        "position": position,
        "n_fit_t0": len(fit.rows),
        "n_dev_t0": len(fit.dev_rows),
        "identity_check": id_check,
        "template_recall_test": {
            "donor": {f"t{t}": len(views_A[t].recalled_rows()) for t in (0, 1, 2)},
            "recipient": {f"t{t}": len(views_B[t].recalled_rows()) for t in (0, 1, 2)},
        },
        "by_regime": by_regime,
        "by_template_pair": by_template_pair,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("extract", "eval"))
    add_common_args(ap, default_batch_size=128)
    ap.add_argument("--pairs", default="primary", choices=("primary", "all132"))
    ap.add_argument("--models", nargs="+", default=None, help="models for --stage extract (default: all 12 base models)")
    ap.add_argument("--all-layers", action="store_true", help="cache all layers 0..L-1 during extract")
    args = ap.parse_args(argv)

    cache_dir, results_dir = setup_run(args)

    if args.stage == "extract":
        model_list = list(args.models) if args.models else list(MODELS)
        selected = shard_models_balanced(model_list, args.shard_id, args.num_shards)
        if args.dry_run:
            for m in selected:
                done = all(ParaphraseTestStore(cache_dir, m, t).exists() for t in PARAPHRASE_TEMPLATES) and not args.force
                print(f"  [para_extract] {m:15s}  status={'skip' if done else 'RUN '}")
            return
        facts = load_facts(args.facts)
        device = pick_device(args.device)
        for m in selected:
            spec = MODELS[m]
            layers = needed_layers_for_model(results_dir, m, spec.n_layers, all_layers=args.all_layers)
            if not args.force and all(ParaphraseTestStore(cache_dir, m, t).has_layers(layers) for t in PARAPHRASE_TEMPLATES):
                log.info("skip %s: paraphrase test cache complete (%d layers)", m, len(layers))
                continue
            with loaded_model(spec, device, args.dtype) as (model, tok):
                extract_paraphrase_test_model(
                    model, tok, facts,
                    model_name=m, cache_dir=cache_dir, layers=layers,
                    batch_size=effective_batch_size(m, args.batch_size),
                    max_new_tokens=args.max_new_tokens, device=device, force=args.force,
                )
        return

    pairs = list(ALL_12X12_PAIRS if args.pairs == "all132" else PRIMARY_PAIRS)
    by_rec, rec_order = group_pairs_by_recipient(pairs, args.shard_id, args.num_shards)
    if args.dry_run:
        for b in rec_order:
            for a in by_rec[b]:
                done = paraphrase_out_path(results_dir, a, b).exists() and not args.force
                print(f"  [para_eval]    {a:15s} -> {b:15s}  status={'skip' if done else 'RUN '}")
        return

    facts = load_facts(args.facts)
    device = pick_device(args.device)
    for B in rec_order:
        pending = [A for A in by_rec[B] if args.force or not paraphrase_out_path(results_dir, A, B).exists()]
        if not pending:
            continue
        with loaded_model(MODELS[B], device, args.dtype) as (model, tok):
            bs = effective_batch_size(B, args.batch_size)
            verified_layers: set[int] = set()
            for A in pending:
                out_p = paraphrase_out_path(results_dir, A, B)
                layers = resolve_pair_layers(results_dir, A, B)
                out = run_paraphrase_pair(
                    model, tok, facts,
                    cache_dir=cache_dir, A=A, B=B, layers=layers, device=device,
                    seed=args.seed, batch_size=bs, max_new_tokens=args.max_new_tokens,
                    outliers=args.outliers, limit_rows=args.limit_rows, verified_layers=verified_layers,
                )
                dump_json(out, out_p)
                reg = out["by_regime"]
                log.info(
                    "wrote %s (std=%.3f don_p=%.3f rec_p=%.3f cross=%.3f)",
                    out_p,
                    reg["standard"]["conditions"]["map:rotation"]["acc"],
                    reg["donor_paraphrase"]["conditions"]["map:rotation"]["acc"],
                    reg["recipient_paraphrase"]["conditions"]["map:rotation"]["acc"],
                    reg["cross_template"]["conditions"]["map:rotation"]["acc"],
                )


if __name__ == "__main__":
    main()
