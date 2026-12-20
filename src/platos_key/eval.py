"""Counterfactual swap evaluation, five negative controls, and paired tests (Section 4.1, Appendix A)."""

from __future__ import annotations

import logging
import math
import random
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

from platos_key.data import (
    Fact,
    answers_overlap,
    dedupe,
    entity_key,
    grade,
    relation_rows,
    render,
    require_disjoint,
    sample_rows,
)
from platos_key.extract import (
    ActivationPatcher,
    ActivationStore,
    EncodedPrompt,
    PatchSpec,
    assert_finite,
    both_recall_rows,
    encode_prompt,
    forward,
    length_sorted_batches,
    load_pair,
    make_batch,
    num_layers,
    pad_id,
    run_greedy,
    split_rows,
)
from platos_key.maps import (
    DTYPE,
    BaseMap,
    LinearMap,
    PlatosKey,
    TraceProcrustes,
    drop_outlier_rows,
    haar_orthogonal,
)

log = logging.getLogger("platos_key")
Tensor = torch.Tensor

NO_PATCH = "no_patch"
SELF_PATCH = "self_patch"
UNROTATED = "unrotated_norm_matched"
RANDOM_ROTATION = "random_rotation_norm_matched"
SHUFFLED_MAIN = "shuffled_mainnorm"
WRONG_DONOR = "wrong_donor"
RELATION_MEAN_STATE = "relation_mean_state"

CONTROLS = (
    UNROTATED,
    RANDOM_ROTATION,
    SHUFFLED_MAIN,
    WRONG_DONOR,
    RELATION_MEAN_STATE,
)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def accuracy_summary(correct: Sequence[bool]) -> dict[str, Any]:
    n = len(correct)
    k = int(sum(bool(c) for c in correct))
    lo, hi = wilson_ci(k, n)
    return {"acc": k / n if n else float("nan"), "n_correct": k, "n": n, "ci95": [lo, hi]}


def _sign_flip_p(magnitudes: Sequence[int], s_obs: int) -> float:
    if s_obs <= 0 or not magnitudes:
        return 1.0
    T = int(sum(magnitudes))
    lp = torch.full((2 * T + 1,), -math.inf, dtype=torch.float64)
    lp[T] = 0.0
    log_half = math.log(0.5)
    for m in magnitudes:
        up, down = torch.full_like(lp, -math.inf), torch.full_like(lp, -math.inf)
        up[m:], down[:-m] = lp[:-m], lp[m:]
        lp = torch.logaddexp(up, down) + log_half
    sums = torch.arange(-T, T + 1)
    return min(1.0, float(torch.logsumexp(lp[sums.abs() >= s_obs], 0).exp()))


def paired_sign_flip_test(a: Sequence[bool], b: Sequence[bool], clusters: Sequence[Hashable]) -> dict[str, Any]:
    """Exact two-sided subject-clustered paired sign-flip test."""
    if not (len(a) == len(b) == len(clusters)):
        raise ValueError(f"paired sequences differ in length: {len(a)}, {len(b)}, {len(clusters)}")
    n = len(a)
    n01 = sum(1 for x, y in zip(a, b) if bool(x) and not bool(y))
    n10 = sum(1 for x, y in zip(a, b) if bool(y) and not bool(x))
    d: dict[Hashable, int] = {}
    for x, y, c in zip(a, b, clusters):
        d[c] = d.get(c, 0) + int(bool(x)) - int(bool(y))
    mags = [abs(v) for v in d.values() if v]
    p = _sign_flip_p(mags, abs(n01 - n10))
    return {
        "n": n,
        "n01": n01,
        "n10": n10,
        "n_discordant": n01 + n10,
        "delta_acc": (n01 - n10) / n if n else float("nan"),
        "p_value": p,
        "n_clusters": len(d),
        "n_discordant_clusters": len(mags),
        "test": "cluster_sign_flip_exact",
    }


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm step-down family-wise adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * pvals[i]))
        adj[i] = run
    return adj


def paired_tests(
    facts: Sequence[Fact],
    rows: Sequence[int],
    per_row: dict[str, dict[str, list]],
    conditions: dict[str, dict[str, Any]],
    main_name: str,
) -> None:
    """Attach exact subject-clustered paired tests vs. main_name with Holm adjustment."""
    n = len(rows)
    clusters = [entity_key(facts[r].subject) for r in rows]
    main = per_row[main_name]
    for name, pr in per_row.items():
        if name == main_name:
            continue
        both = [
            i
            for i, (va, vb) in enumerate(zip(main.get("valid", [True] * n), pr.get("valid", [True] * n)))
            if va and vb
        ]
        conditions[name]["paired_test_vs_main"] = paired_sign_flip_test(
            [main["correct"][i] for i in both],
            [pr["correct"][i] for i in both],
            [clusters[i] for i in both],
        )
    finite_tests = [
        (k, c["paired_test_vs_main"]["p_value"])
        for k, c in conditions.items()
        if "paired_test_vs_main" in c and math.isfinite(c["paired_test_vs_main"]["p_value"])
    ]
    for (k, _), q in zip(finite_tests, holm([p for _, p in finite_tests])):
        conditions[k]["paired_test_vs_main"]["p_holm"] = q


def within_group_derangement(groups: Sequence[Hashable], seed: int = 0, tag: str = "derange") -> list[int]:
    rng = random.Random(f"{tag}:{seed}")
    by: dict[Hashable, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    p = list(range(len(groups)))
    for g in sorted(by):
        idx = by[g][:]
        rng.shuffle(idx)
        for a, b in zip(idx, idx[1:] + idx[:1]):
            p[a] = b
    return p


def main_map_norm(main_map: BaseMap, fit_ZA: Tensor, fit_ZB: Tensor) -> float:
    P = main_map.transform(fit_ZA).to(DTYPE)
    return float((P - fit_ZB.to(P.device, DTYPE).mean(0)).norm())


class ShuffledMap(TraceProcrustes):
    name = SHUFFLED_MAIN

    def __init__(self, seed: int = 0):
        super().__init__()
        self.seed = seed

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None, target_norm: Optional[float] = None):
        if relations is None:
            raise ValueError("ShuffledMap requires relation labels")
        p = within_group_derangement(list(relations), self.seed)
        Z_perm = Z_A[torch.as_tensor(p, device=Z_A.device)]
        super().fit(Z_perm, Z_B)
        if target_norm is not None:
            assert self.mu_A is not None and self.R_core is not None
            XR = (Z_perm.to(DTYPE) - self.mu_A) @ self.R_core
            self.s = float(target_norm) / float(XR.norm().clamp_min(1e-300))
            self.extra["norm_target"] = "main_map"
        return self


class _NormMatchedControl(LinearMap):
    def _R(self, d_A: int, d_B: int, device) -> Tensor:
        raise NotImplementedError

    def fit(self, Z_A: Tensor, Z_B: Tensor, relations=None, dev=None, target_norm: Optional[float] = None):
        X, Y = self._center(Z_A, Z_B)
        self.R_core = self._R(X.shape[1], Y.shape[1], X.device)
        XR = X @ self.R_core
        target = float(Y.norm()) if target_norm is None else float(target_norm)
        self.s = target / float(XR.norm().clamp_min(1e-300))
        return self


class RandomRotationControl(_NormMatchedControl):
    name = RANDOM_ROTATION

    def __init__(self, seed: int = 0):
        super().__init__()
        self.seed = seed

    def _R(self, d_A: int, d_B: int, device) -> Tensor:
        return haar_orthogonal(d_A, d_B, self.seed, device=device)


class UnrotatedControl(_NormMatchedControl):
    name = UNROTATED

    def _R(self, d_A: int, d_B: int, device) -> Tensor:
        return torch.eye(d_A, d_B, dtype=DTYPE, device=device)


def wrong_donor_indices(
    facts: Sequence[Fact],
    rows: Sequence[int],
    seed: int = 0,
    avoid: Optional[Sequence[Optional[int]]] = None,
) -> list[int]:
    by_rel: dict[str, list[int]] = defaultdict(list)
    for i in rows:
        by_rel[facts[i].relation].append(i)
    ent = {i: entity_key(facts[i].subject) for i in rows}
    out: list[int] = []
    for pos, i in enumerate(rows):
        f = facts[i]
        av = avoid[pos] if avoid is not None else None
        ea = None if av is None else entity_key(facts[av].subject)
        pool = [
            j
            for j in by_rel[f.relation]
            if ent[j] != ent[i]
            and not answers_overlap(facts[j], f)
            and (av is None or (ent[j] != ea and not answers_overlap(facts[j], facts[av])))
        ]
        out.append(-1 if not pool else random.Random(f"wrongdonor:{seed}:{i}").choice(pool))
    return out


@dataclass
class FitStates:
    rows: list[int]
    dev_rows: list[int]
    Z_A: Tensor
    Z_B: Tensor
    relations: list[str]
    relation_states: tuple[Tensor, list[str]]
    outlier_report: dict[str, Any]


@dataclass
class EvalContexts:
    kind: str
    rows: list[int]
    encs: list[EncodedPrompt]
    partners: list[Optional[int]]
    dropped: list[int]


@dataclass
class Condition:
    name: str
    kind: str
    map: Optional[BaseMap] = None
    donor: Optional[list[int]] = None
    values: Optional[Tensor] = None
    valid: Optional[Tensor] = None


def filter_outliers_rows(
    cache_dir: str | Path,
    A: str,
    B: str,
    rows: Sequence[int],
    site: str,
    position: str,
    la: int,
    lb: int,
    *,
    outliers: str = "drop",
    device: Optional[torch.device | str] = None,
) -> tuple[list[int], dict[str, Any]]:
    rows_l = list(rows)
    if outliers != "drop" or not rows_l:
        return rows_l, {"mode": outliers, "n_dropped": 0, "dropped": []}
    ZA, ZB = load_pair(cache_dir, A, B, rows_l, site, position, la, lb, device)
    keep, rep = drop_outlier_rows(ZA, ZB, name=f"{A}->{B} L{la}->L{lb}")
    return [rows_l[i] for i in keep], {"mode": outliers, **rep}


def load_fit_states(
    facts: Sequence[Fact],
    cache_dir: str | Path,
    A: str,
    B: str,
    site: str,
    position: str,
    la: int,
    lb: int,
    *,
    outliers: str = "drop",
    device: Optional[torch.device | str] = None,
) -> FitStates:
    train_both = both_recall_rows(cache_dir, [A, B], "train")
    dev_both = both_recall_rows(cache_dir, [A, B], "dev")
    fit_raw = dedupe(facts, train_both, position)
    dev_raw = dedupe(facts, dev_both, position)
    fit_rows, orep = filter_outliers_rows(cache_dir, A, B, fit_raw, site, position, la, lb, outliers=outliers, device=device)
    dev_rows, _ = filter_outliers_rows(cache_dir, A, B, dev_raw, site, position, la, lb, outliers=outliers, device=device)
    require_disjoint(fit=fit_rows, dev=dev_rows)
    ZA, ZB = load_pair(cache_dir, A, B, fit_rows, site, position, la, lb, device)
    rel_pos, rel_labels = relation_rows(facts, fit_rows, train_both, position)
    return FitStates(
        rows=fit_rows,
        dev_rows=dev_rows,
        Z_A=ZA,
        Z_B=ZB,
        relations=[facts[i].relation for i in fit_rows],
        relation_states=(ZB[rel_pos], rel_labels),
        outlier_report=orep,
    )


def build_contexts(
    facts: Sequence[Fact],
    rows: Sequence[int],
    tok: Any,
    kind: str = "counterfactual",
    recipient_correct: Optional[Tensor] = None,
    partner_pool: Optional[Sequence[int]] = None,
    seed: int = 0,
) -> EvalContexts:
    """Pair each test fact with a same-relation, different-subject, non-overlapping-answer partner prompt."""
    keep, encs, partners, dropped = [], [], [], []
    by_rel: dict[str, list[int]] = defaultdict(list)
    if kind == "counterfactual":
        if recipient_correct is None or partner_pool is None:
            raise ValueError("counterfactual contexts require recipient_correct and partner_pool")
        for j in partner_pool:
            if bool(recipient_correct[j]):
                by_rel[facts[j].relation].append(j)
    for i in rows:
        f = facts[i]
        if kind == "native":
            p, partner = render(f), None
        elif kind == "counterfactual":
            pool = [j for j in by_rel[f.relation] if facts[j].subject != f.subject and not answers_overlap(facts[j], f)]
            if not pool:
                dropped.append(i)
                continue
            partner = random.Random(f"partner:{seed}:{i}").choice(pool)
            p = render(facts[partner])
        else:
            raise ValueError(f"unknown context kind {kind!r}")
        keep.append(i)
        encs.append(encode_prompt(tok, p))
        partners.append(partner)
    return EvalContexts(kind, keep, encs, partners, dropped)


@torch.no_grad()
def identity_check(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    encs: Sequence[EncodedPrompt],
    site: str,
    layer: int,
    *,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device | str,
    position: str = "subj",
    min_control_changed: float = 0.5,
    control_tol: float = 1e-4,
    hidden_tol: float = 2.5e-2,
    seed: int = 0,
) -> dict[str, Any]:
    """Record recipient native states and verify exact identity patching and logit reachability."""
    base = run_greedy(
        model,
        tok,
        encs,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        record_sites=[(site, layer)],
        record_positions=(position,),
    )
    Z = base.records[(site, layer, position)]
    positions = [e.position(position) for e in encs]
    patched = run_greedy(
        model,
        tok,
        encs,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        patch=PatchSpec(site, layer, positions, Z),
    )
    same = [a == b for a, b in zip(base.gen_ids, patched.gen_ids)]
    identical = sum(same) / len(same) if same else float("nan")
    failures: list[str] = []
    if not same:
        failures.append("no rows to check")
    elif identical < 1.0:
        failures.append(f"token identity {identical:.4f} < 1.0")
    if any(c != 1 for c in patched.patch_counts):
        failures.append(f"unexpected patch counts {patched.patch_counts}")

    L = num_layers(model)
    control_rate = float("nan")
    rel_err = float("nan")
    if not (position == "subj" and layer >= L) and len(encs) >= 2:
        perm = within_group_derangement([0] * len(encs), seed, tag="selfpatch-control")
        Zc = Z[perm]
        differs = (Zc != Z).any(1)
        pad = pad_id(tok)
        delta = torch.empty(len(encs), dtype=torch.float64)
        check_hidden = site == "resid" and layer < L
        max_rel = 0.0
        for idx in length_sorted_batches([e.length for e in encs], batch_size):
            batch = make_batch([encs[i].input_ids for i in idx], pad, device)
            sel = torch.as_tensor(idx, dtype=torch.long)
            kw = dict(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
                use_cache=True,
            )
            out_base = forward(model, {**kw, "output_hidden_states": check_hidden}, 1)
            ref = out_base.logits[:, -1].float()
            assert_finite(ref, "identity control base logits")
            if check_hidden:
                ap = batch.abs_positions([positions[i] for i in idx])
                h = out_base.hidden_states[layer][torch.arange(len(idx), device=ap.device), ap].float().cpu()
                max_rel = max(max_rel, float((h - Z[sel]).abs().max() / h.abs().max().clamp_min(1e-12)))
            patcher = ActivationPatcher(model, site, layer, batch.abs_positions([positions[i] for i in idx]), Zc[sel], batch.seq_len)
            with patcher:
                ctl = forward(model, kw, 1).logits[:, -1].float()
            assert_finite(ctl, "identity control patched logits")
            delta[sel] = (ctl - ref).abs().amax(-1).double().cpu()
        n_ctl = int(differs.sum())
        control_rate = float((delta[differs] > control_tol).double().mean()) if n_ctl else float("nan")
        if check_hidden:
            rel_err = max_rel
            if not rel_err <= hidden_tol:
                failures.append(f"hidden state mismatch (rel_err={rel_err:.3g})")
        if n_ctl == 0:
            failures.append("negative control undefined")
        elif not control_rate >= min_control_changed:
            failures.append(f"negative control: only {control_rate:.3f} of {n_ctl} rows changed logits")

    return {
        "site": site,
        "layer": layer,
        "position": position,
        "n": len(encs),
        "passed": not failures,
        "failures": failures,
        "token_identical_rate": identical,
        "control_changed_rate": control_rate,
        "hidden_states_rel_err": rel_err,
        "states": Z,
    }


def self_patch_states(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    rows: Sequence[int],
    site: str,
    layer: int,
    *,
    position: str,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device | str,
    allow_low_control_changed: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Record recipient self-swap states and verify identity patching."""
    encs = [encode_prompt(tok, render(facts[r])) for r in rows]
    check = identity_check(
        model,
        tok,
        facts,
        encs,
        site,
        layer,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        position=position,
    )
    states = check.pop("states")
    if not check["passed"]:
        hard_failures = [f for f in check["failures"] if not str(f).startswith("negative control: only")]
        if not allow_low_control_changed or hard_failures:
            raise RuntimeError(f"identity check failed at L{layer}: {check['failures']}")
        check["low_control_changed_allowed"] = True
    return states, check


def build_transfer_conditions(
    main_map: BaseMap,
    fit: Optional[FitStates],
    facts: Sequence[Fact],
    ctx: EvalContexts,
    recipient_states: Optional[Callable[[list[int]], Tensor]] = None,
    *,
    extra_maps: Optional[dict[str, BaseMap]] = None,
    controls_mode: str = "full",
    seed: int = 0,
) -> list[Condition]:
    """Construct evaluation conditions: no_patch, main map, extra maps, 5 core controls, and self_patch."""
    if controls_mode not in ("full", "none"):
        raise ValueError(f"controls_mode must be 'full' or 'none', got {controls_mode!r}")

    conds: list[Condition] = [Condition(NO_PATCH, "none"), Condition(f"map:{main_map.tag}", "map", main_map)]
    for tag, m in (extra_maps or {}).items():
        conds.append(Condition(f"map:{tag}", "map", m))

    if controls_mode == "full":
        if fit is None:
            raise ValueError("controls_mode='full' requires fit states")
        target = main_map_norm(main_map, fit.Z_A, fit.Z_B)
        conds.append(Condition(UNROTATED, "map", UnrotatedControl().fit(fit.Z_A, fit.Z_B)))
        conds.append(Condition(RANDOM_ROTATION, "map", RandomRotationControl(seed).fit(fit.Z_A, fit.Z_B)))
        conds.append(
            Condition(
                SHUFFLED_MAIN,
                "map",
                ShuffledMap(seed).fit(fit.Z_A, fit.Z_B, relations=fit.relations, target_norm=target),
            )
        )
        wd = wrong_donor_indices(facts, ctx.rows, seed, avoid=ctx.partners)
        conds.append(Condition(WRONG_DONOR, "map", main_map, donor=wd))

        # Donor-free relation-mean control (falls back to global training mean for unseen relations).
        Y = fit.Z_B.to(DTYPE)
        mu = Y.mean(0)
        n = len(ctx.rows)
        eval_rels = [facts[r].relation for r in ctx.rows]
        RY, rels = fit.relation_states[0].to(DTYPE).to(Y.device), fit.relation_states[1]
        by: dict[str, list[int]] = defaultdict(list)
        for idx_r, rel in enumerate(rels):
            by[rel].append(idx_r)
        rel_mu = {rel: RY[idxs].mean(0) for rel, idxs in by.items()}
        vals = torch.stack([rel_mu.get(r, mu) for r in eval_rels]).float() if n else mu[:0].float()
        conds.append(Condition(RELATION_MEAN_STATE, "values", values=vals))

    conds.append(Condition(SELF_PATCH, "native"))
    return conds


def evaluate_conditions(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    ctx: EvalContexts,
    conditions: Sequence[Condition],
    *,
    donor_states: Tensor,
    donor_rows: Sequence[int],
    own_states: Tensor,
    site: str,
    layer: int,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device | str,
    position: str = "subj",
    keep_rows: bool = True,
) -> dict[str, Any]:
    """Run every condition through greedy decoding, grade exact-answer flips, and summarize."""
    n = len(ctx.rows)
    pos_of = {r: i for i, r in enumerate(donor_rows)}
    positions = [e.position(position) for e in ctx.encs]
    results: dict[str, Any] = {}
    per_row: dict[str, dict[str, list]] = {}

    for cond in conditions:
        patch: Optional[PatchSpec]
        if cond.kind == "none":
            patch = None
        elif cond.kind == "native":
            patch = PatchSpec(site, layer, positions, own_states)
        elif cond.kind == "values":
            assert cond.values is not None
            patch = PatchSpec(site, layer, positions, cond.values, rows=cond.valid)
        elif cond.kind == "map":
            assert cond.map is not None
            src = [ctx.rows[i] if cond.donor is None else cond.donor[i] for i in range(n)]
            valid_t = torch.as_tensor([s >= 0 for s in src], dtype=torch.bool)
            fb = ctx.rows[0]
            Z = torch.stack([donor_states[pos_of[s]] if s >= 0 else donor_states[pos_of[fb]] for s in src])
            patch = PatchSpec(site, layer, positions, cond.map.transform(Z), rows=valid_t)
        else:
            raise ValueError(f"unknown condition kind {cond.kind!r}")

        valid = torch.ones(n, dtype=torch.bool) if patch is None or patch.rows is None else patch.rows.clone()
        gen = run_greedy(
            model,
            tok,
            ctx.encs,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            device=device,
            patch=patch,
        )
        correct = [grade(t, facts[r]).correct for t, r in zip(gen.gen_text, ctx.rows)]
        results[cond.name] = {
            "kind": cond.kind,
            "correct": accuracy_summary([c for c, v in zip(correct, valid.tolist()) if v]),
            "n_valid": int(valid.sum()),
            "info": cond.map.info() if cond.map is not None else {},
        }
        if keep_rows:
            per_row[cond.name] = {"gen": gen.gen_text, "correct": correct, "valid": valid.tolist()}

    return {
        "context": ctx.kind,
        "position": position,
        "n_rows": n,
        "n_dropped": len(ctx.dropped),
        "rows": list(ctx.rows),
        "partners": ctx.partners,
        "conditions": results,
        "per_row": per_row if keep_rows else None,
    }


def run_transfer(
    model: Any,
    tok: Any,
    facts: Sequence[Fact],
    *,
    cache_dir: str | Path,
    A: str,
    B: str,
    layers: Sequence[int],
    device: torch.device | str,
    site: str = "resid",
    position: str = "subj",
    main_map: Optional[BaseMap] = None,
    extra_maps: Optional[dict[str, BaseMap]] = None,
    controls_mode: str = "full",
    seed: int = 0,
    batch_size: int = 64,
    max_new_tokens: int = 24,
    outliers: str = "drop",
    limit_rows: Optional[int] = None,
    allow_low_control_changed: bool = False,
) -> dict[str, Any]:
    """Run a complete single-layer held-out transfer evaluation for (A -> B)."""
    la, lb = int(layers[0]), int(layers[1])
    if position == "subj" and lb >= num_layers(model):
        raise ValueError(f"recipient layer {lb} >= n_layers={num_layers(model)}")

    fit = load_fit_states(facts, cache_dir, A, B, site, position, la, lb, outliers=outliers, device=device)
    if main_map is None:
        main_map = PlatosKey().fit(fit.Z_A, fit.Z_B)

    test_rows = sample_rows(both_recall_rows(cache_dir, [A, B], "test"), limit_rows, seed, "eval")
    rec_ok = ActivationStore(cache_dir, B).native()["correct"]
    ctx = build_contexts(facts, test_rows, tok, "counterfactual", rec_ok, split_rows(cache_dir, "test"), seed)
    if not ctx.rows:
        raise ValueError(f"{A}->{B}: no eligible test rows")
    require_disjoint(fit=fit.rows, dev=fit.dev_rows, eval=ctx.rows)

    own, id_check = self_patch_states(
        model,
        tok,
        facts,
        ctx.rows,
        site,
        lb,
        position=position,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        allow_low_control_changed=allow_low_control_changed,
    )
    donor_states = ActivationStore(cache_dir, A).load(site, position, la, ctx.rows).to(device)
    conds = build_transfer_conditions(
        main_map,
        fit,
        facts,
        ctx,
        lambda ids: ActivationStore(cache_dir, B).load(site, position, lb, ids),
        extra_maps=extra_maps,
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
        layer=lb,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
        position=position,
    )
    per_row = res.pop("per_row")
    paired_tests(facts, ctx.rows, per_row, res["conditions"], f"map:{main_map.tag}")
    return {
        "donor": A,
        "recipient": B,
        "layers": [la, lb],
        "site": site,
        "position": position,
        "controls_mode": controls_mode,
        "n_fit": len(fit.rows),
        "n_dev": len(fit.dev_rows),
        "identity_check": id_check,
        "per_row": per_row,
        **res,
    }
