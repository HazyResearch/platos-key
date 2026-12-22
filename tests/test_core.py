"""Fast CPU unit tests for data, splits, grading, maps, layers, statistics, and chaining."""

from __future__ import annotations

import math

import pytest
import torch

from platos_key.chaining import ComposedMap, LRUMapCache, centered_cosine_summary, split_train_halves_by_subject
from platos_key.shared_space import GPAHub, build_multihop_trajectories, split_train_k_way_by_subject
from platos_key.data import (
    ALL_12X12_PAIRS,
    ALL_1320_CHAINS,
    BALANCED_132_CHAINS,
    CACHE_ENV_VAR,
    CHAIN_TRIPLES,
    DEFAULT_FACTS_PATH,
    DISJOINT_143_CHAINS,
    MODELS,
    MODEL_RUNTIME_WEIGHT,
    PRIMARY_PAIRS,
    RECIPIENT_LAYER_WINDOWS,
    RELATION_FOLDS_4,
    STITCHING_PAIRS,
    Fact,
    answers_overlap,
    assert_relation_and_subject_disjoint,
    effective_batch_size,
    entity_key,
    fact_statement,
    grade,
    load_facts,
    make_splits,
    pick_demos,
    published_pair_layers,
    relation_fold_split,
    render,
    resolve_cache_dir,
    shard_models_balanced,
    unseen_answer_mask,
    worked_examples_prompt,
)
from platos_key.eval import CONTROLS, holm, paired_sign_flip_test, wilson_ci
from platos_key.layers import linear_cka, mutual_knn
from platos_key.maps import (
    GromovWasserstein,
    PCAProcrustes,
    PlatosKey,
    RescaledBaseMap,
    ResidualMLP,
    Ridge,
    RidgeRescaled,
    TraceProcrustes,
    WassersteinProcrustes,
    Whitening,
    drop_outlier_rows,
    haar_orthogonal,
)


def test_registry_panels_and_cache_dir(monkeypatch, tmp_path):
    assert len(MODELS) == 12
    assert len(PRIMARY_PAIRS) == 20
    assert len(ALL_12X12_PAIRS) == 132
    assert len(set(ALL_12X12_PAIRS)) == 132
    assert all(a != b for a, b in ALL_12X12_PAIRS)
    assert len(STITCHING_PAIRS) == 6
    assert all(p in PRIMARY_PAIRS for p in STITCHING_PAIRS)
    assert len(CHAIN_TRIPLES) == 12
    assert len(DISJOINT_143_CHAINS) == 143
    assert len(ALL_1320_CHAINS) == 1320
    assert len(set(ALL_1320_CHAINS)) == 1320
    assert all(a != b and b != c and a != c for a, b, c in ALL_1320_CHAINS)
    assert len(BALANCED_132_CHAINS) == 132
    assert {(a, c) for a, _, c in BALANCED_132_CHAINS} == set(ALL_12X12_PAIRS)
    bridge_counts = {m: sum(1 for _, b, _ in BALANCED_132_CHAINS if b == m) for m in MODELS}
    assert all(cnt == 11 for cnt in bridge_counts.values())
    assert all(
        MODELS[b].family not in (MODELS[a].family, MODELS[c].family) for a, b, c in BALANCED_132_CHAINS
    )
    assert set(published_pair_layers()) == set(ALL_12X12_PAIRS)
    assert set(RECIPIENT_LAYER_WINDOWS) == set(MODELS)

    monkeypatch.setenv(CACHE_ENV_VAR, str(tmp_path / "cluster_acts"))
    assert resolve_cache_dir() == (tmp_path / "cluster_acts").resolve()
    assert resolve_cache_dir(tmp_path / "explicit") == (tmp_path / "explicit").resolve()

    for k in (1, 2, 3, 4):
        bshards = [shard_models_balanced(sorted(MODELS), i, k) for i in range(k)]
        assert sum(len(s) for s in bshards) == 12
        assert {m for s in bshards for m in s} == set(MODELS)
    b2 = [shard_models_balanced(sorted(MODELS), i, 2) for i in range(2)]
    w0 = sum(MODEL_RUNTIME_WEIGHT[m] for m in b2[0])
    w1 = sum(MODEL_RUNTIME_WEIGHT[m] for m in b2[1])
    assert abs(w0 - w1) / max(w0, w1) < 0.15
    assert effective_batch_size("gemma2-27b", 128) == 64
    assert effective_batch_size("gemma2-27b", 32) == 32
    assert effective_batch_size("llama3.1-8b", 128) == 128

    lru = LRUMapCache(max_entries=2)
    lru.put(("a",), (PlatosKey(), [0]))
    lru.put(("b",), (PlatosKey(), [1]))
    assert lru.get_hit(("a",)) is not None
    lru.put(("c",), (PlatosKey(), [2]))
    assert ("b",) not in lru and ("a",) in lru and ("c",) in lru and len(lru) == 2


def test_dataset_splits_relation_folds_and_grader():
    facts = load_facts(DEFAULT_FACTS_PATH)
    assert len(facts) == 8800
    assert [f.idx for f in facts] == list(range(8800))
    rels = {f.relation for f in facts}
    assert len(rels) == 16
    assert set().union(*RELATION_FOLDS_4) == rels
    assert sum(len(f) for f in RELATION_FOLDS_4) == 16

    f_sym = Fact(0, "Sodium", "chemical symbol", "Na")
    assert grade(" Na.", f_sym).correct
    assert not grade(" na.", f_sym).correct
    f_yr = Fact(1, "Event", "founding year", "1979")
    assert grade(" 1979, in Europe", f_yr).correct
    assert not grade(" 1979 or 1980", f_yr).correct
    assert not grade(" 1979 - 1980", f_yr).correct
    f_auth = Fact(2, "Book", "author", "Jules Verne")
    assert grade(" the French author Jules Verne.", f_auth).correct
    assert answers_overlap(Fact(3, "A", "capital", "Paris"), Fact(4, "B", "capital", "Paris", ("City of Light",)))

    toy = [Fact(i, f"Subj{i // 2}", ("capital", "country")[i % 2], f"Obj{i}") for i in range(20)]
    sp = make_splits(toy, seed=0)
    assert len(sp["train"]) + len(sp["dev"]) + len(sp["test"]) == 20
    train_s = {entity_key(toy[i].subject) for i in sp["train"]}
    test_s = {entity_key(toy[i].subject) for i in sp["test"]}
    assert train_s.isdisjoint(test_s)

    fit_pool, test_pool = relation_fold_split(toy, sp["train"], sp["test"], ["capital"])
    assert all(toy[i].relation == "country" for i in fit_pool)
    assert all(toy[i].relation == "capital" for i in test_pool)
    assert_relation_and_subject_disjoint(toy, fit_pool, test_pool)
    with pytest.raises(RuntimeError):
        assert_relation_and_subject_disjoint(toy, [0], [2])


def test_maps_exact_properties_and_rescaled_mlp_parity():
    g = torch.Generator().manual_seed(7)
    n_fit, n_dev, n_test, d_a, d_b = 120, 32, 24, 20, 28
    Q = haar_orthogonal(d_a, d_b, seed=3)
    Z_A = torch.randn(n_fit, d_a, generator=g) * 1.8 + 0.5
    Z_B = (Z_A @ Q.float()) * 2.5 - 1.0 + 0.25 * torch.randn(n_fit, d_b, generator=g)
    dA = torch.randn(n_dev, d_a, generator=g) * 1.8 + 0.5
    dB = (dA @ Q.float()) * 2.5 - 1.0 + 0.25 * torch.randn(n_dev, d_b, generator=g)
    tA = torch.randn(n_test, d_a, generator=g) * 1.8 + 0.5

    pk = PlatosKey().fit(Z_A, Z_B)
    pred = pk.transform(Z_A)
    assert torch.allclose(pred.mean(0), Z_B.mean(0), atol=1e-4)
    assert torch.allclose((pred - pred.mean(0)).norm(), (Z_B - Z_B.mean(0)).norm(), rtol=1e-4)

    tp = TraceProcrustes().fit(Z_A, Z_B)
    assert tp.s <= pk.s + 1e-6
    pca_m = PCAProcrustes(rank=12).fit(Z_A, Z_B)
    assert pca_m.transform(tA).shape == (n_test, d_b)
    wm, _ = Whitening.tune(Z_A, Z_B, (dA, dB))
    assert wm.transform(tA).shape == (n_test, d_b)

    ridge, _ = Ridge.tune(Z_A, Z_B, dA, dB)
    ridge_r = RidgeRescaled.from_map(ridge, Z_A, Z_B)
    mlp0 = ResidualMLP(hidden=16, epochs=0, min_epochs=0, patience=1, seed=0).fit(Z_A, Z_B, dev=(dA, dB))
    mlp0_r = RescaledBaseMap.from_map(mlp0, Z_A, Z_B, name="mlp_rescaled")
    p_train = mlp0_r.transform(Z_A)
    assert torch.allclose(p_train.mean(0), Z_B.mean(0), atol=1e-4)
    assert torch.allclose((p_train - p_train.mean(0)).norm(), (Z_B - Z_B.mean(0)).norm(), rtol=1e-4)
    assert torch.allclose(mlp0_r.transform(tA), ridge_r.transform(tA), atol=1e-3, rtol=1e-3)

    wp = WassersteinProcrustes(rank=8, n_iter=3, batch_size=32, n_init=32, n_restarts=1, n_refine=1).fit(Z_A, Z_B)
    gw = GromovWasserstein(rank=8, eps_schedule=(0.05,), n_outer=2, n_sinkhorn=40, n_max=32, n_refine=1).fit(Z_A, Z_B)
    assert wp.transform(tA).shape == (n_test, d_b)
    assert gw.transform(tA).shape == (n_test, d_b)

    Z_bad = Z_A.clone()
    Z_bad[0] = 500.0
    keep, rep = drop_outlier_rows(Z_bad, Z_B, name="unit")
    assert rep["n_dropped"] == 1 and 0 not in keep


def test_geometry_stats_and_disjoint_chaining():
    g = torch.Generator().manual_seed(11)
    Z = torch.randn(40, 16, generator=g)
    Q = haar_orthogonal(16, 16, seed=2).float()
    Z_rot = Z @ Q + 3.0
    assert math.isclose(mutual_knn(Z, Z_rot, k=5), 1.0, abs_tol=1e-6)
    assert math.isclose(linear_cka(Z, Z_rot), 1.0, abs_tol=1e-6)

    lo, hi = wilson_ci(40, 100)
    assert 0.3 < lo < 0.4 < hi < 0.5
    pt = paired_sign_flip_test([True] * 12, [False] * 12, list(range(12)))
    assert pt["p_value"] < 1e-3
    assert holm([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]
    assert CONTROLS == (
        "unrotated_norm_matched",
        "random_rotation_norm_matched",
        "shuffled_mainnorm",
        "wrong_donor",
        "relation_mean_state",
    )

    m1 = PlatosKey().fit(Z, Z_rot)
    m2 = PlatosKey().fit(Z_rot, Z)
    comp = ComposedMap([m1, m2], custom_tag="roundtrip")
    assert torch.allclose(comp.transform(Z), Z, atol=1e-4)
    cos = centered_cosine_summary(comp.transform(Z), Z, Z.mean(0))
    assert math.isclose(cos["median"], 1.0, abs_tol=1e-5)

    facts = [Fact(2 * i + r, f"Ent{i}", ("capital", "country")[r], f"Obj{i}_{r}") for i in range(30) for r in range(2)]
    h0, h1 = split_train_halves_by_subject(facts, list(range(len(facts))), seed=0)
    assert set(h0).isdisjoint(h1)
    assert {entity_key(facts[i].subject) for i in h0}.isdisjoint({entity_key(facts[i].subject) for i in h1})
    assert render(facts[0]).text.startswith("Fact: ")

    demo_facts = [
        Fact(0, "France", "capital", "Paris"),
        Fact(1, "Germany", "capital", "Berlin"),
        Fact(2, "Italy", "capital", "Rome"),
        Fact(3, "Spain", "capital", "Madrid"),
        Fact(4, "Japan", "capital", "Tokyo"),
        Fact(5, "Gaul", "capital", "Paris", ("City of Light",)),
    ]
    demos = pick_demos(demo_facts[0], demo_facts, k=3, seed=0, avoid=(demo_facts[1],))
    assert len(demos) == 3
    assert all(d.subject not in ("France", "Germany", "Gaul") for d in demos)
    assert all(d.object not in ("Paris", "Berlin") for d in demos)
    we_p = worked_examples_prompt(demo_facts[0], demos)
    assert we_p.text.endswith(render(demo_facts[0]).text)
    assert we_p.text.count("\n") == 3
    assert fact_statement(demo_facts[0]).endswith("Paris.")
    u_mask = unseen_answer_mask(demo_facts, train_rows=[0, 1, 2], query_rows=[3, 4, 5])
    assert u_mask == {3: True, 4: True, 5: False}


def test_gpa_hub_parity_and_multihop_disjoint():
    g = torch.Generator().manual_seed(7)
    n, d1, d2, d3 = 48, 24, 32, 20
    Z_true = torch.randn(n, 12, generator=g, dtype=torch.float64)
    Q1 = haar_orthogonal(12, d1, seed=1)
    Q2 = haar_orthogonal(12, d2, seed=2)
    Q3 = haar_orthogonal(12, d3, seed=3)
    Z1 = (Z_true @ Q1 * 2.0 + 0.5).float()
    Z2 = (Z_true @ Q2 * 3.5 - 1.0).float()
    Z3 = (Z_true @ Q3 * 1.5 + 2.0).float()
    rows = list(range(n))

    hub2 = GPAHub(rank=12, n_iters=30, tol=1e-10).fit({"a": (rows, Z1), "b": (rows, Z2)})
    m_gpa2 = hub2.make_pair_map("a", "b", tag="gpa2")
    m_pca = PCAProcrustes(rank=12).fit(Z1, Z2)
    assert torch.allclose(m_gpa2.transform(Z1), m_pca.transform(Z1), atol=1e-4)

    hub3 = GPAHub(rank=12, n_iters=30, tol=1e-10).fit({
        "m1": (rows[:40], Z1[:40]),
        "m2": (rows[8:], Z2[8:]),
        "m3": (rows[:36], Z3[:36]),
    })
    for vs in hub3.views.values():
        Q = vs.P @ vs.R
        assert torch.allclose(Q.T @ Q, torch.eye(12, dtype=torch.float64), atol=1e-8)
    assert torch.allclose(hub3.make_pair_map("m1", "m3", tag="m1_m3").transform(Z1), Z3, atol=1e-3)

    facts = [Fact(2 * i + r, f"Ent{i}", ("capital", "country")[r], f"Obj{i}_{r}") for i in range(40) for r in range(2)]
    for k in (2, 3, 4):
        buckets = split_train_k_way_by_subject(facts, list(range(len(facts))), k=k, seed=0)
        assert len(buckets) == k and sum(len(b) for b in buckets) == len(facts)
        subj_sets = [{entity_key(facts[i].subject) for i in b} for b in buckets]
        for i in range(k):
            for j in range(i + 1, k):
                assert subj_sets[i].isdisjoint(subj_sets[j])

    trajs = build_multihop_trajectories()
    assert len(trajs) == 12
    assert {t["donor"] for t in trajs} == set(MODELS)
    assert {t["recipient"] for t in trajs} == set(MODELS)
    for t in trajs:
        assert MODELS[t["donor"]].family != MODELS[t["recipient"]].family
        assert len(t["strong_first_bridges"]) == 10
        assert t["weak_first_bridges"] == list(reversed(t["strong_first_bridges"]))
        assert set([t["donor"], t["recipient"], *t["strong_first_bridges"]]) == set(MODELS)


def test_literature_baselines_exact_identities():
    from platos_key.layers import procrustes_shape_distance
    from platos_key.maps import MaiorcaStdOrtho, RelativeRepMap, RescaledBaseMap, fit_map_suite, svd_checked

    g = torch.Generator().manual_seed(42)
    n, d = 64, 16
    raw = torch.randn(n, d, generator=g, dtype=torch.float64)
    raw = raw - raw.mean(0)
    # Centered isotropic latent base (exact unit covariance -> invariant column stds under orthogonal Q)
    Z_base, _, _ = svd_checked(raw)
    Z_base = Z_base * math.sqrt(n)
    c_A = torch.linspace(0.5, 4.0, d, dtype=torch.float64)
    c_B = torch.linspace(3.0, 0.25, d, dtype=torch.float64)
    Q = haar_orthogonal(d, d, seed=9)
    Z_A = (Z_base * c_A + 1.5).float()
    Z_B = ((Z_base @ Q) * c_B - 2.0).float()

    m_mai = MaiorcaStdOrtho().fit(Z_A, Z_B)
    assert torch.allclose(m_mai.transform(Z_A), Z_B, atol=1e-4)
    Z_dead = Z_A.clone()
    Z_dead[:, 0] = 7.0
    m_dead = MaiorcaStdOrtho().fit(Z_dead, Z_B)
    assert m_dead.extra["n_dead_A"] == 1 and torch.isfinite(m_dead.transform(Z_dead)).all()

    lam = 0.05
    m_rel = RelativeRepMap(lam=lam).fit(Z_A, Z_B)
    A64, B64 = Z_A.double(), Z_B.double()
    mu_A, mu_B = A64.mean(0), B64.mean(0)
    A_hat = (A64 - mu_A) / (A64 - mu_A).norm(dim=1, keepdim=True)
    S_A = A_hat @ A_hat.T
    W_explicit = torch.linalg.solve(S_A + lam * torch.eye(n, dtype=torch.float64), B64 - mu_B)
    Z_test = (torch.randn(10, d, generator=g, dtype=torch.float64) * c_A + 1.5).float()
    Zt_hat = (Z_test.double() - mu_A) / (Z_test.double() - mu_A).norm(dim=1, keepdim=True)
    pred_explicit = (mu_B + (Zt_hat @ A_hat.T) @ W_explicit).float()
    assert torch.allclose(m_rel.transform(Z_test), pred_explicit, atol=1e-5)

    m_rel_r = RescaledBaseMap.from_map(m_rel, Z_A, Z_B, name="relative_rep_rescaled")
    pred_tr = m_rel_r.transform(Z_A).double()
    assert math.isclose(
        float((pred_tr - pred_tr.mean(0)).norm()),
        float((B64 - mu_B).norm()),
        rel_tol=1e-5,
    )
    fitted, _ = fit_map_suite(
        ("rotation", "maiorca_std_ortho", "maiorca_std_ortho_rescaled", "relative_rep", "relative_rep_rescaled"),
        Z_A[:48],
        Z_B[:48],
        dev=(Z_A[48:], Z_B[48:]),
    )
    assert len(fitted) == 5

    Z_rect = (torch.randn(n, 24, generator=g, dtype=torch.float64)).float()
    assert math.isclose(procrustes_shape_distance(Z_base.float(), (Z_base @ Q + 5.0).float()), 0.0, abs_tol=1e-6)
    d_ab = procrustes_shape_distance(Z_A, Z_rect)
    d_ba = procrustes_shape_distance(Z_rect, Z_A)
    assert math.isclose(d_ab, d_ba, abs_tol=1e-12)
    X_n = (Z_A.double() - Z_A.double().mean(0)); X_n = X_n / X_n.norm()
    Y_n = (Z_rect.double() - Z_rect.double().mean(0)); Y_n = Y_n / Y_n.norm()
    Ux, Sx, _ = svd_checked(X_n); Uy, Sy, _ = svd_checked(Y_n)
    nuc_fast = float(torch.linalg.svdvals((Sx[:, None] * Ux.T) @ (Uy * Sy[None, :])).sum())
    d_fast = math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, nuc_fast)))
    assert math.isclose(d_ab, d_fast, abs_tol=1e-12)

    from platos_key.layers import (
        _groger_calibrate_grid,
        groger_null_calibrate_scalar,
        knn_indices,
        linear_cka,
        linear_cka_debiased,
    )

    assert math.isclose(linear_cka_debiased(Z_base.float(), (Z_base @ Q + 12.3).float()), 1.0, abs_tol=1e-6)
    assert math.isclose(
        linear_cka_debiased(Z_A.double(), Z_B.double()),
        linear_cka_debiased(Z_A.double() + 7.5, Z_B.double() - 3.2),
        abs_tol=1e-12,
    )

    X_a = Z_A.double()
    Y_b = Z_B.double()
    Xa_c = X_a - X_a.mean(0)
    Yb_c = Y_b - Y_b.mean(0)
    Ga = (Xa_c @ Xa_c.T) / (Xa_c @ Xa_c.T).norm()
    Gb = (Yb_c @ Yb_c.T) / (Yb_c @ Yb_c.T).norm()
    gen_perm = torch.Generator(device="cpu").manual_seed(12345)
    K_perm = 25
    brute_null = torch.empty(K_perm, dtype=torch.float64)
    vec_null = torch.empty((K_perm, 1, 1), dtype=torch.float64)
    for k_i in range(K_perm):
        pi = torch.randperm(n, generator=gen_perm)
        brute_null[k_i] = linear_cka(X_a, Y_b[pi])
        Gb_pi = Gb.index_select(0, pi).index_select(1, pi)
        vec_null[k_i, 0, 0] = (Ga * Gb_pi).sum()
    assert torch.allclose(brute_null, vec_null[:, 0, 0], atol=1e-10)
    obs_cka = linear_cka(X_a, Y_b)
    scal_b, p_b, tau_b = groger_null_calibrate_scalar(obs_cka, brute_null, alpha=0.05, smax=1.0)
    grid_cal = _groger_calibrate_grid(torch.tensor([[obs_cka]], dtype=torch.float64), vec_null, alpha=0.05, smax=1.0)
    assert math.isclose(float(grid_cal["S_cal"][0, 0]), scal_b, abs_tol=1e-12)
    assert math.isclose(float(grid_cal["p_cell"][0, 0]), p_b, abs_tol=1e-12)
    assert math.isclose(float(grid_cal["tau_cell"][0, 0]), tau_b, abs_tol=1e-12)
    assert math.isclose(grid_cal["T_cal"], scal_b, abs_tol=1e-12)

    k_nn = 6
    na = knn_indices(Z_A, k_nn, tie_seed=1)
    nb = knn_indices(Z_B, k_nn, tie_seed=2)
    row_i = torch.arange(n).unsqueeze(1).expand(n, k_nn)
    Ma = torch.zeros((n, n), dtype=torch.float32); Ma[row_i, na] = 1.0
    Mb = torch.zeros((n, n), dtype=torch.float32); Mb[row_i, nb] = 1.0
    pi = torch.randperm(n, generator=torch.Generator().manual_seed(99))
    inv_pi = torch.empty_like(pi); inv_pi[pi] = torch.arange(n)
    # Row i of Y[pi] was originally row pi[i]; its k neighbors in Y[pi] have new indices inv_pi[nb[pi[i]]].
    nb_perm = inv_pi[nb[pi]].sort(dim=1).values
    pos = torch.searchsorted(nb_perm, na.contiguous()).clamp(max=k_nn - 1)
    mknn_explicit = float((nb_perm.gather(1, pos) == na).sum(dim=1).float().mean() / float(k_nn))
    mknn_vec = float((Ma * Mb.index_select(0, pi).index_select(1, pi)).sum()) / float(n * k_nn)
    assert math.isclose(mknn_explicit, mknn_vec, abs_tol=1e-6)


def test_precision_gpa_hub_multi_donor_pooling_and_theory_diagnostics():
    from platos_key.shared_space import estimate_loo_view_variances
    from platos_key.theory import (
        PANEL_ROPE_THETA,
        gauss_markov_consensus_variance,
        procrustes_shrinkage_report,
        rope_kv_intertwiner_min_defect,
    )

    # 1. Exact closed-form LOO variance inversion (M >= 3)
    true_vars = [0.02, 0.05, 0.30, 0.90]
    m_views = len(true_vars)
    loo_expected = [
        true_vars[i] + sum(true_vars[j] for j in range(m_views) if j != i) / float((m_views - 1) ** 2)
        for i in range(m_views)
    ]
    est_vars, gm_weights = estimate_loo_view_variances(loo_expected, variance_floor=1e-8)
    for ev, tv in zip(est_vars, true_vars):
        assert math.isclose(ev, tv, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(sum(gm_weights) / m_views, 1.0, abs_tol=1e-10)
    assert gm_weights[0] > gm_weights[1] > gm_weights[2] > gm_weights[3]

    gm_rep = gauss_markov_consensus_variance(true_vars)
    assert gm_rep["beats_every_single_view"]
    assert gm_rep["optimal_variance"] < gm_rep["uniform_variance"]

    # 2. Procrustes RMS vs. trace shrinkage identity
    g = torch.Generator().manual_seed(2026)
    n_train, n_test, r_lat = 96, 32, 10
    Z_lat = torch.randn(n_train + n_test, r_lat, generator=g, dtype=torch.float64)
    dims = [16, 20, 18, 22, 16, 24]
    sigmas = [0.03, 0.04, 0.70, 0.75, 0.80, 0.85]
    scales = [2.0, 3.0, 1.7, 2.4, 1.3, 2.8]
    clean_views: dict[str, torch.Tensor] = {}
    noisy_views: dict[str, torch.Tensor] = {}
    for idx, (d_v, sig, sc) in enumerate(zip(dims, sigmas, scales)):
        Q_v = haar_orthogonal(r_lat, d_v, seed=100 + idx)
        bias_v = torch.randn(1, d_v, generator=g, dtype=torch.float64) * 1.5
        clean = Z_lat @ Q_v * sc + bias_v
        noise = torch.randn(n_train + n_test, d_v, generator=g, dtype=torch.float64) * (sig * sc)
        clean_views[f"v{idx}"] = clean.float()
        noisy_views[f"v{idx}"] = (clean + noise).float()

    # Equal/expanding dim (d_A <= d_B: v0=16 -> v2=18) has alpha == 1, while contracting dim (v2=18 -> v0=16) has alpha < 1
    sh_eq = procrustes_shrinkage_report(noisy_views["v0"][:n_train], noisy_views["v2"][:n_train])
    assert math.isclose(sh_eq["subspace_norm_factor_alpha"], 1.0, rel_tol=1e-6)
    assert math.isclose(sh_eq["s_trace"], sh_eq["procrustes_correlation_rho"] * sh_eq["s_rms"], rel_tol=1e-6)
    assert math.isclose(sh_eq["rms_norm_retention"], 1.0, rel_tol=1e-5)
    assert math.isclose(sh_eq["trace_norm_retention"], sh_eq["procrustes_correlation_rho"], rel_tol=1e-5)

    sh_rect = procrustes_shrinkage_report(noisy_views["v2"][:n_train], noisy_views["v0"][:n_train])
    assert sh_rect["subspace_norm_factor_alpha"] < 1.0
    assert sh_rect["procrustes_correlation_rho"] < 0.99
    assert math.isclose(sh_rect["s_ls"], sh_rect["procrustes_correlation_rho"] * sh_rect["s_proj_rms"], rel_tol=1e-6)
    assert math.isclose(
        sh_rect["s_trace"],
        sh_rect["subspace_norm_factor_alpha"] * sh_rect["procrustes_correlation_rho"] * sh_rect["s_rms"],
        rel_tol=1e-6,
    )

    # 3. Precision-weighted GPAHub & multi-donor pooling beat uniform GPAHub under heterogeneous view noise
    rows = list(range(n_train))
    train_data = {k: (rows, v[:n_train]) for k, v in noisy_views.items()}
    hub_unif = GPAHub(rank=r_lat, n_iters=25, tol=1e-9, weighting="uniform").fit(train_data)
    hub_prec = GPAHub(rank=r_lat, n_iters=25, tol=1e-9, weighting="precision").fit(train_data)

    # Single-donor pool_donors matches make_pair_map.transform identically
    t_v1 = noisy_views["v1"][n_train:]
    assert torch.allclose(
        hub_prec.pool_donors({"v1": t_v1}, "v0"),
        hub_prec.make_pair_map("v1", "v0", tag="p10").transform(t_v1),
        atol=1e-5,
    )
    assert hub_prec.views["v0"].consensus_weight > 5.0 * hub_prec.views["v5"].consensus_weight

    target_clean = clean_views["v0"][n_train:]
    donors_test = {f"v{i}": noisy_views[f"v{i}"][n_train:] for i in range(1, 6)}
    pred_pool_unif = hub_unif.pool_donors(donors_test, "v0", weighting="uniform")
    pred_pool_prec = hub_prec.pool_donors(donors_test, "v0", weighting="precision")
    err_unif = float(((pred_pool_unif - target_clean) ** 2).mean())
    err_prec = float(((pred_pool_prec - target_clean) ** 2).mean())
    assert err_prec < 0.65 * err_unif

    # 4. Schur RoPE KV-cache intertwiner defect (> 0 across distinct bases, == 0 on identical base & residual stream)
    d_diff = rope_kv_intertwiner_min_defect(
        PANEL_ROPE_THETA["gemma2-9b"], PANEL_ROPE_THETA["qwen2.5-7b"], d_head=128, plane_idx=2
    )
    assert not d_diff["exact_nonzero_kv_intertwiner_exists"]
    assert d_diff["min_intertwiner_rms_defect"] > 1e-3
    assert d_diff["residual_stream_defect"] == 0.0

    d_same = rope_kv_intertwiner_min_defect(
        PANEL_ROPE_THETA["qwen2.5-1.5b"], PANEL_ROPE_THETA["qwen2.5-14b"], d_head=128, plane_idx=2
    )
    assert d_same["exact_nonzero_kv_intertwiner_exists"]

    from platos_key.theory import main as theory_cli_main, run_synthetic_demo

    demo = run_synthetic_demo()
    assert demo["heldout_clean_mse_precision"] < 0.75 * demo["heldout_clean_mse_uniform"]
    assert demo["gauss_markov"]["variance_reduction_ratio"] < 0.7
    theory_cli_main([])


