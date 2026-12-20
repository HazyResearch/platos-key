"""Dark-memory storage probes and cross-model recovery evaluation (Section 4.3, Fig. 6, Table 6).

A recipient miss is labeled a dark memory if the frozen recipient misses the fact under direct
greedy prompting, yet generates the correct answer under at least one storage probe (3 worked
examples or a paraphrased template of the same relation).

Storage probes and their subject-swap null false-positive rates depend only on the recipient model B,
so they are computed once per recipient and cached across all donors A.
"""

from __future__ import annotations

import json
import logging
import os
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from platos_key.data import (
    RELATION_TEMPLATES,
    Fact,
    answers_overlap,
    dump_json,
    entity_key,
    grade,
    load_json,
    pick_demos,
    render,
    require_disjoint,
    sample_rows,
    unseen_answer_mask,
    worked_examples_prompt,
)
from platos_key.eval import (
    accuracy_summary,
    build_contexts,
    build_transfer_conditions,
    evaluate_conditions,
    load_fit_states,
    paired_tests,
    self_patch_states,
)
from platos_key.extract import (
    ActivationStore,
    EncodedPrompt,
    encode,
    num_layers,
    run_greedy,
    split_rows,
)
from platos_key.maps import PlatosKey

log = logging.getLogger("platos_key")
Tensor = torch.Tensor

GENERATIVE_TESTS: tuple[str, ...] = ("worked_examples", "paraphrase")
STORAGE_GROUPS: tuple[str, ...] = ("all", "dark_memory", "non_dark", "worked_examples", "paraphrase", "both_gen")
NULL_POOL_DESC = "train facts the recipient fails natively (and whose native answer is not the graded one)"


def _encode_for_generation(tok: Any, prompt) -> EncodedPrompt:
    """Encode a prompt for unpatched greedy decoding without requiring subject-prefix token alignment."""
    ids = encode(tok, prompt.text)
    return EncodedPrompt(prompt=prompt, input_ids=ids, subj_idx=0, last_idx=len(ids) - 1)


def _run_generative_checks(
    model: Any,
    tok: Any,
    queries: Sequence[tuple[Fact, Fact]],
    demo_pool: Sequence[Fact],
    *,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device | str,
    n_examples: int = 3,
    seed: int = 0,
) -> dict[str, list]:
    """Run worked-examples (3-shot) and paraphrase checks for [(rendered_fact, graded_fact)] queries."""
    n = len(queries)
    if n == 0:
        return {
            "worked_examples": [],
            "paraphrase": [],
            "dark_memory": [],
            "both_gen": [],
            "gen_worked_examples": [],
            "gen_paraphrase": [],
        }

    kw = dict(batch_size=batch_size, max_new_tokens=max_new_tokens, device=device)

    # Pre-group demo_pool by relation (preserving exact order) so pick_demos runs ~16x faster.
    demo_by_rel: dict[str, list[Fact]] = defaultdict(list)
    for d in demo_pool:
        demo_by_rel[d.relation].append(d)

    we_encs = [
        _encode_for_generation(
            tok, worked_examples_prompt(q, pick_demos(q, demo_by_rel[q.relation], n_examples, seed, avoid=(g,)))
        )
        for q, g in queries
    ]
    we_gens = run_greedy(model, tok, we_encs, **kw).gen_text
    worked = [grade(t, g).correct for t, (_, g) in zip(we_gens, queries)]

    para = [False] * n
    para_gens: list[list[str]] = [[] for _ in range(n)]
    max_t = max(len(v) for v in RELATION_TEMPLATES.values())
    for tid in range(1, max_t):
        idx: list[int] = []
        encs: list[EncodedPrompt] = []
        for j, (q, _) in enumerate(queries):
            if tid < len(RELATION_TEMPLATES[q.relation]):
                encs.append(_encode_for_generation(tok, render(q, tid)))
                idx.append(j)
        if encs:
            gens = run_greedy(model, tok, encs, **kw).gen_text
            for j, t in zip(idx, gens):
                para_gens[j].append(t)
                para[j] = para[j] or grade(t, queries[j][1]).correct

    dark = [bool(w or p) for w, p in zip(worked, para)]
    both = [bool(w and p) for w, p in zip(worked, para)]
    return {
        "worked_examples": worked,
        "paraphrase": para,
        "dark_memory": dark,
        "both_gen": both,
        "gen_worked_examples": we_gens,
        "gen_paraphrase": para_gens,
    }


def _per_relation_rates(facts: Sequence[Fact], rows: Sequence[int], verdicts: dict[str, list]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in (*GENERATIVE_TESTS, "dark_memory", "both_gen"):
        by: dict[str, list[bool]] = defaultdict(list)
        for r, v in zip(rows, verdicts[name]):
            by[facts[r].relation].append(bool(v))
        out[name] = {
            "overall": accuracy_summary([bool(v) for v in verdicts[name]]),
            "by_relation": {k: accuracy_summary(v) for k, v in sorted(by.items())},
        }
    return out


def _swap_partners(
    facts: Sequence[Fact],
    rows: Sequence[int],
    pool_rows: Sequence[int],
    seed: int,
    native_gen: Optional[dict[int, str]] = None,
) -> list[int]:
    """Select one same-relation subject-swap null partner per row from failed training facts."""
    by_rel: dict[str, list[int]] = defaultdict(list)
    for j in pool_rows:
        by_rel[facts[j].relation].append(j)
    out: list[int] = []
    for r in rows:
        key = entity_key(facts[r].subject)
        cands = [
            j
            for j in by_rel[facts[r].relation]
            if entity_key(facts[j].subject) != key
            and not answers_overlap(facts[j], facts[r])
            and not (native_gen is not None and j in native_gen and grade(native_gen[j], facts[r]).correct)
        ]
        out.append(random.Random(f"swap:{seed}:{r}").choice(cands) if cands else -1)
    return out


def storage_cache_path(results_dir: Path, recipient: str) -> Path:
    return results_dir / "dark" / "storage" / f"{recipient}.json"


def pair_dark_out_path(results_dir: Path, donor: str, recipient: str) -> Path:
    return results_dir / "dark" / "pairs" / f"{donor}__{recipient}.json"


def compute_recipient_storage_tests(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: str | Path,
    recipient: str,
    device: torch.device | str,
    split: str = "test",
    n_examples: int = 3,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    seed: int = 0,
    rows: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    """Compute and return recipient-only generative storage tests and subject-swap null rates."""
    store = ActivationStore(cache_dir, recipient)
    nat = store.native()
    rec_ok = nat["correct"].bool()
    nat_gens = nat.get("gen_text")
    gen_map: Optional[dict[int, str]] = (
        {i: str(g) for i, g in enumerate(nat_gens)} if nat_gens is not None else None
    )

    train_rows = split_rows(cache_dir, "train")
    test_rows = split_rows(cache_dir, split)
    miss_rows = [int(r) for r in test_rows if not bool(rec_ok[r])] if rows is None else [int(r) for r in rows]

    demo_pool = [facts[i] for i in train_rows if bool(rec_ok[i])]
    real = _run_generative_checks(
        model,
        tok,
        [(facts[r], facts[r]) for r in miss_rows],
        demo_pool,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        n_examples=n_examples,
        seed=seed,
    )

    null_pool = [i for i in train_rows if not bool(rec_ok[i])]
    swap = _swap_partners(facts, miss_rows, null_pool, seed, gen_map)
    keep = [i for i, j in enumerate(swap) if j >= 0]
    null_by_fact: dict[int, dict[str, bool]] = {}
    if keep:
        null_queries = [(replace(facts[swap[i]], idx=facts[miss_rows[i]].idx), facts[miss_rows[i]]) for i in keep]
        null_res = _run_generative_checks(
            model,
            tok,
            null_queries,
            demo_pool,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            n_examples=n_examples,
            seed=seed,
        )
        kept_rows = [miss_rows[i] for i in keep]
        for j, r in enumerate(kept_rows):
            null_by_fact[r] = {
                "null_worked_examples": bool(null_res["worked_examples"][j]),
                "null_paraphrase": bool(null_res["paraphrase"][j]),
                "null_dark_memory": bool(null_res["dark_memory"][j]),
            }
        null_report: dict[str, Any] = {
            "n": len(keep),
            "n_no_partner": len(miss_rows) - len(keep),
            "swap_pool": NULL_POOL_DESC,
            "false_positive_rates": _per_relation_rates(facts, kept_rows, null_res),
        }
    else:
        null_report = {
            "n": 0,
            "n_no_partner": len(miss_rows),
            "swap_pool": NULL_POOL_DESC,
            "false_positive_rates": {},
        }

    per_fact: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(miss_rows):
        entry: dict[str, Any] = {
            "worked_examples": bool(real["worked_examples"][i]),
            "paraphrase": bool(real["paraphrase"][i]),
            "dark_memory": bool(real["dark_memory"][i]),
            "both_gen": bool(real["both_gen"][i]),
            "gen_worked_examples": real["gen_worked_examples"][i],
            "gen_paraphrase": real["gen_paraphrase"][i],
        }
        if r in null_by_fact:
            entry.update(null_by_fact[r])
        per_fact[str(r)] = entry

    return {
        "recipient": recipient,
        "split": split,
        "definition": "worked_examples OR paraphrase (open-ended generative elicitation)",
        "n_examples": n_examples,
        "seed": seed,
        "n_recipient_misses": len(miss_rows),
        "counts": {
            "worked_examples": int(sum(real["worked_examples"])),
            "paraphrase": int(sum(real["paraphrase"])),
            "dark_memory": int(sum(real["dark_memory"])),
            "both_gen": int(sum(real["both_gen"])),
            "non_dark": int(len(miss_rows) - sum(real["dark_memory"])),
        },
        "rates": _per_relation_rates(facts, miss_rows, real),
        "subject_swap_null": null_report,
        "per_fact": per_fact,
    }


def load_or_compute_storage(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    results_dir: Path,
    recipient: str,
    device: torch.device | str,
    split: str = "test",
    n_examples: int = 3,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    seed: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """Load cached recipient storage tests if present, otherwise compute and save atomically."""
    out_p = storage_cache_path(results_dir, recipient)
    if out_p.exists() and not force:
        return load_json(out_p)
    doc = compute_recipient_storage_tests(
        model,
        tok,
        facts,
        cache_dir=cache_dir,
        recipient=recipient,
        device=device,
        split=split,
        n_examples=n_examples,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    dump_json(doc, out_p)
    return doc


def _group_masks(rows: Sequence[int], per_fact: dict[str, dict[str, Any]]) -> dict[str, list[bool]]:
    we = [bool(per_fact[str(r)]["worked_examples"]) for r in rows]
    pa = [bool(per_fact[str(r)]["paraphrase"]) for r in rows]
    dm = [bool(w or p) for w, p in zip(we, pa)]
    bg = [bool(w and p) for w, p in zip(we, pa)]
    return {
        "all": [True] * len(rows),
        "dark_memory": dm,
        "non_dark": [not v for v in dm],
        "worked_examples": we,
        "paraphrase": pa,
        "both_gen": bg,
    }


def _breakdown_by_storage(
    per_row: dict[str, dict[str, list]],
    groups: dict[str, list[bool]],
    extra_filter: Optional[Sequence[bool]] = None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cname, pr in per_row.items():
        out[cname] = {}
        for gname, gmask in groups.items():
            vals = [
                bool(c)
                for i, (c, v, gm) in enumerate(zip(pr["correct"], pr["valid"], gmask))
                if v and gm and (extra_filter is None or extra_filter[i])
            ]
            out[cname][gname] = accuracy_summary(vals)
    return out


def _donor_vs_self_counts(
    per_row: dict[str, dict[str, list]],
    mask: Sequence[bool],
    main_key: str = "map:rotation",
    self_key: str = "self_patch",
) -> dict[str, int]:
    if main_key not in per_row or self_key not in per_row:
        return {}
    pm, ps = per_row[main_key], per_row[self_key]
    both = donor_only = self_only = neither = 0
    for i, m in enumerate(mask):
        if not (m and pm["valid"][i] and ps["valid"][i]):
            continue
        dm = bool(pm["correct"][i])
        sm = bool(ps["correct"][i])
        if dm and sm:
            both += 1
        elif dm:
            donor_only += 1
        elif sm:
            self_only += 1
        else:
            neither += 1
    return {
        "n": both + donor_only + self_only + neither,
        "both": both,
        "donor_only": donor_only,
        "self_only": self_only,
        "neither": neither,
    }


def run_dark_memories_pair(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: Path,
    A: str,
    B: str,
    layers: Sequence[int],
    storage_doc: dict[str, Any],
    device: torch.device | str,
    contexts: Sequence[str] = ("counterfactual", "native"),
    site: str = "resid",
    position: str = "subj",
    split: str = "test",
    controls_mode: str = "full",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
    write_rows_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate dark-memory recovery for one directed pair (A -> B) using cached storage tests for B."""
    la, lb = int(layers[0]), int(layers[1])
    if position == "subj" and lb >= num_layers(model):
        raise ValueError(f"recipient layer {lb} >= n_layers={num_layers(model)}")

    donor_ok = ActivationStore(cache_dir, A).native()["correct"].bool()
    rec_ok = ActivationStore(cache_dir, B).native()["correct"].bool()
    test_all = split_rows(cache_dir, split)
    train_all = split_rows(cache_dir, "train")

    per_fact = storage_doc["per_fact"]
    miss_rows = [
        int(r)
        for r in test_all
        if bool(donor_ok[r]) and not bool(rec_ok[r]) and str(r) in per_fact
    ]
    miss_rows = sample_rows(miss_rows, limit_rows, seed, "dark")

    fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    main_map = PlatosKey().fit(fit.Z_A, fit.Z_B)
    require_disjoint(fit=fit.rows, dev=fit.dev_rows, eval=miss_rows)

    unseen_map = unseen_answer_mask(facts, train_all, miss_rows)
    pair_groups = _group_masks(miss_rows, per_fact)
    pair_unseen = [unseen_map[r] for r in miss_rows]

    out: dict[str, Any] = {
        "donor": A,
        "recipient": B,
        "layers": [la, lb],
        "site": site,
        "position": position,
        "split": split,
        "definition": storage_doc["definition"],
        "controls_mode": controls_mode,
        "n_fit": len(fit.rows),
        "n_misses": len(miss_rows),
        "counts": {
            g: int(sum(pair_groups[g])) for g in STORAGE_GROUPS
        },
        "counts_unseen": {
            g: int(sum(m and u for m, u in zip(pair_groups[g], pair_unseen))) for g in STORAGE_GROUPS
        },
        "recipient_null_fp": {
            k: v["overall"]
            for k, v in storage_doc.get("subject_swap_null", {}).get("false_positive_rates", {}).items()
        },
        "pair_null_fp": {
            k: accuracy_summary(
                [bool(per_fact[str(r)][f"null_{k}"]) for r in miss_rows if f"null_{k}" in per_fact[str(r)]]
            )
            for k in ("worked_examples", "paraphrase", "dark_memory")
        },
        "contexts": {},
    }

    if not miss_rows:
        out["empty"] = True
        return out

    own_all, id_check = self_patch_states(
        model,
        tok,
        facts,
        miss_rows,
        site,
        lb,
        position=position,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        allow_low_control_changed=(len(miss_rows) < 20),
    )
    out["identity_check"] = id_check
    donor_all = ActivationStore(cache_dir, A).load(site, position, la, miss_rows).to(device)
    pos_of = {r: i for i, r in enumerate(miss_rows)}

    for kind in contexts:
        ctx = build_contexts(facts, miss_rows, tok, kind, rec_ok, test_all, seed)
        if not ctx.rows:
            out["contexts"][kind] = {"context": kind, "n_rows": 0, "n_dropped": len(ctx.dropped), "empty": True}
            continue
        keep = [pos_of[r] for r in ctx.rows]
        keep_t = torch.as_tensor(keep, dtype=torch.long)
        conds = build_transfer_conditions(
            main_map,
            fit,
            facts,
            ctx,
            lambda ids: ActivationStore(cache_dir, B).load(site, position, lb, ids),
            controls_mode=controls_mode,
            seed=seed,
        )
        res = evaluate_conditions(
            model,
            tok,
            facts,
            ctx,
            conds,
            donor_states=donor_all[keep_t.to(donor_all.device)],
            donor_rows=ctx.rows,
            own_states=own_all[keep_t],
            site=site,
            layer=lb,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            position=position,
        )
        per_row = res.pop("per_row")
        paired_tests(facts, ctx.rows, per_row, res["conditions"], f"map:{main_map.tag}")

        ctx_groups = _group_masks(ctx.rows, per_fact)
        ctx_unseen = [unseen_map[r] for r in ctx.rows]
        ctx_seen = [not u for u in ctx_unseen]

        res["by_storage"] = _breakdown_by_storage(per_row, ctx_groups)
        res["by_storage_unseen"] = _breakdown_by_storage(per_row, ctx_groups, extra_filter=ctx_unseen)
        res["by_storage_seen"] = _breakdown_by_storage(per_row, ctx_groups, extra_filter=ctx_seen)
        res["donor_vs_self"] = {
            "dark_memory": _donor_vs_self_counts(per_row, ctx_groups["dark_memory"]),
            "dark_memory_unseen": _donor_vs_self_counts(
                per_row, [d and u for d, u in zip(ctx_groups["dark_memory"], ctx_unseen)]
            ),
        }

        dm_idx = [i for i, flag in enumerate(ctx_groups["dark_memory"]) if flag]
        if dm_idx:
            dm_rows = [ctx.rows[i] for i in dm_idx]
            dm_per_row = {
                cname: {
                    "correct": [pr["correct"][i] for i in dm_idx],
                    "valid": [pr["valid"][i] for i in dm_idx],
                }
                for cname, pr in per_row.items()
            }
            dm_conds = {cname: {} for cname in per_row}
            paired_tests(facts, dm_rows, dm_per_row, dm_conds, f"map:{main_map.tag}")
            res["dark_memory_paired_tests"] = {
                cname: v["paired_test_vs_main"] for cname, v in dm_conds.items() if "paired_test_vs_main" in v
            }
        else:
            res["dark_memory_paired_tests"] = {}

        out["contexts"][kind] = res

        if write_rows_dir is not None:
            write_rows_dir.mkdir(parents=True, exist_ok=True)
            rows_p = write_rows_dir / f"{A}__{B}__{kind}.rows.jsonl"
            tmp_p = rows_p.with_name(f".{rows_p.name}.{os.getpid()}.tmp")
            with open(tmp_p, "w", encoding="utf-8") as fh:
                for i, r in enumerate(ctx.rows):
                    pf = per_fact[str(r)]
                    rec = {
                        "idx": r,
                        "partner": ctx.partners[i],
                        "relation": facts[r].relation,
                        "unseen_answer": bool(ctx_unseen[i]),
                        "worked_examples": bool(pf["worked_examples"]),
                        "paraphrase": bool(pf["paraphrase"]),
                        "dark_memory": bool(pf["dark_memory"]),
                        "both_gen": bool(pf["both_gen"]),
                        **{
                            cname: {
                                "gen": pr["gen"][i],
                                "correct": bool(pr["correct"][i]),
                                "valid": bool(pr["valid"][i]),
                            }
                            for cname, pr in per_row.items()
                        },
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp_p.replace(rows_p)

    return out
