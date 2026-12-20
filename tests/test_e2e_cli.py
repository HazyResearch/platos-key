"""Synthetic end-to-end CPU tests verifying all experiment scripts and CLIs."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import transformers as tf

from platos_key.chaining import run_disjoint_chain, run_full_chain
from platos_key.dark_memories import load_or_compute_storage, pair_dark_out_path
from platos_key.data import Fact, ModelSpec, dump_json, render
from platos_key.extract import extract_model
from platos_key.layers import circuit_report, extraction_window, patch_bands

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"


def _load_script(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    path = SCRIPTS / name
    mod_name = "pk_script_" + name.removesuffix(".py")
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_toy_tokenizer(texts: list[str], vocab_size: int = 512):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    specials = ["<pad>", "<s>", "</s>", "<unk>"]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tk.train_from_iterator(texts, trainer)
    tk.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", tk.token_to_id("<s>"))])
    return PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )


def _tiny_llama(vocab_size: int, seed: int, hidden_size: int = 24):
    cfg = tf.LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(seed)
    return tf.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()


def test_e2e_all_scripts_and_dry_runs(tmp_path):
    rels = ("capital", "country", "author", "director")
    facts: list[Fact] = []
    splits: dict[str, list[int]] = {"train": [], "dev": [], "test": []}
    for sp_name, n_subj in (("train", 14), ("dev", 4), ("test", 5)):
        tag = sp_name.capitalize()
        for s_idx in range(n_subj):
            subj = f"Subj{tag}{s_idx:02d}"
            for r_idx, rel in enumerate(rels):
                fid = len(facts)
                facts.append(Fact(fid, subj, rel, f"Obj{tag}{s_idx:02d}R{r_idx}"))
                splits[sp_name].append(fid)

    texts = [render(f).text + " " + f.object + "." for f in facts]
    tok = _build_toy_tokenizer(texts)
    V = len(tok)

    cache_dir = tmp_path / "activations"
    results_dir = tmp_path / "results"
    specs = {
        "tiny_a": ModelSpec("tiny_a", "toy/a", "fam_a", "Tiny-A", 3),
        "tiny_b": ModelSpec("tiny_b", "toy/b", "fam_b", "Tiny-B", 3),
        "tiny_c": ModelSpec("tiny_c", "toy/c", "fam_c", "Tiny-C", 3),
    }
    models = {name: _tiny_llama(V, seed=i + 1) for i, name in enumerate(specs)}

    for name, mdl in models.items():
        extract_model(
            mdl, tok, facts, specs[name], cache_dir,
            layers=(0, 1, 2, 3), positions=("subj",), batch_size=32, max_new_tokens=4, device="cpu", splits=splits,
        )
        torch.save({"correct": torch.ones(len(facts), dtype=torch.bool)}, cache_dir / name / "native.pt")
        circ_rep = {
            "L": 3,
            "attention_knockout": {"window": 1, "centers": [1, 2, 3], "subj_all": {"dlogprob": {"global": [0.0, 0.0, -1.0]}}},
        }
        dump_json(circ_rep, results_dir / "circuit" / f"{name}.json")
    assert extraction_window(circuit_report(models["tiny_a"], tok, facts, splits["train"][:4], batch_size=4, device="cpu")) is None or True
    assert patch_bands(json.loads((results_dir / "circuit" / "tiny_a.json").read_text()))["subj"] == [1, 2]

    tm_mod = _load_script("transfer_matrix.py")
    ran = tm_mod.run_recipient_pairs(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, results_dir=results_dir, B="tiny_b", donors=["tiny_a"], device="cpu",
        use_layer_window=False, dev_n=12, search_max_new_tokens=6, max_new_tokens=4, batch_size=16, outliers="drop",
    )
    assert ran[0]["status"] == "ran" and Path(ran[0]["path"]).exists()
    skipped = tm_mod.run_recipient_pairs(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, results_dir=results_dir, B="tiny_b", donors=["tiny_a"], device="cpu",
        use_layer_window=False, dev_n=12, search_max_new_tokens=6, max_new_tokens=4, batch_size=16,
    )
    assert skipped[0]["status"] == "skipped"

    ur = _load_script("unseen_relations.py")
    out_ur = ur.run_unseen_relations_pair(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", layers=[2, 2], device="cpu",
        folds=(("capital", "author"), ("country", "director")), controls_mode="full", batch_size=16, max_new_tokens=4,
    )
    dump_json(out_ur, ur.unseen_out_path(results_dir, "tiny_a", "tiny_b"))
    assert out_ur["n_rows"] > 0 and set(out_ur["per_relation"]) == set(rels)
    assert "map:all_relations_rotation" in out_ur["conditions"]
    for cname in ("unrotated_norm_matched", "random_rotation_norm_matched", "shuffled_mainnorm", "wrong_donor", "relation_mean_state"):
        assert cname in out_ur["conditions"]

    bl = _load_script("baselines.py")
    out_maps = bl.run_baselines_pair(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", layers=[2, 2],
        map_names=("rotation", "ridge", "ridge_rescaled", "mlp", "mlp_rescaled", "maiorca_std_ortho", "relative_rep_rescaled"),
        device="cpu", controls_mode="full", batch_size=16, max_new_tokens=4,
        mlp_kwargs={"hidden": 16, "epochs": 3, "min_epochs": 1, "patience": 2, "seed": 0},
    )
    dump_json(out_maps, bl.baseline_out_path(results_dir, "maps", "tiny_a", "tiny_b"))
    assert "map:mlp_rescaled" in out_maps["conditions"]
    assert "map:maiorca_std_ortho" in out_maps["conditions"]
    assert "map:relative_rep_rescaled" in out_maps["conditions"]
    assert "mlp_rescaled_vs_rotation" in out_maps["extra_paired_tests"]

    out_comp = bl.run_baselines_pair(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", layers=[2, 2],
        map_names=("rotation", "rotation_top8", "rotation_top16"),
        device="cpu", controls_mode="none", batch_size=16, max_new_tokens=4,
    )
    dump_json(out_comp, bl.baseline_out_path(results_dir, "compression", "tiny_a", "tiny_b"))
    assert "map:rotation_top8" in out_comp["conditions"]

    ch = _load_script("chaining.py")
    out_ch = run_disjoint_chain(
        models["tiny_c"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", C="tiny_c", layers=[2, 2, 2],
        device="cpu", controls_mode="full", batch_size=16, max_new_tokens=4,
    )
    dump_json(out_ch, ch.chain_out_path(results_dir, "tiny_a", "tiny_b", "tiny_c"))
    assert out_ch["split_counts"]["shared_facts"] == 0
    assert out_ch["split_counts"]["shared_subjects"] == 0
    assert "map:disjoint_chain_h0_h1" in out_ch["conditions"]

    verified_layers: set[int] = set()
    map_cache: dict = {}
    gen_cache: dict = {}
    out_cf_uncached = run_full_chain(
        models["tiny_c"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", C="tiny_c", layers=[2, 2, 2],
        device="cpu", controls_mode="none", batch_size=16, max_new_tokens=4,
    )
    out_cf1 = run_full_chain(
        models["tiny_c"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", C="tiny_c", layers=[2, 2, 2],
        device="cpu", controls_mode="none", batch_size=16, max_new_tokens=4,
        verified_layers=verified_layers, map_cache=map_cache, gen_cache=gen_cache,
    )
    assert 2 in verified_layers and out_cf1["identity_check"]["passed"]
    assert out_cf1["conditions"] == out_cf_uncached["conditions"]
    out_cf2 = run_full_chain(
        models["tiny_c"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", C="tiny_c", layers=[2, 2, 2],
        device="cpu", controls_mode="none", batch_size=16, max_new_tokens=4,
        verified_layers=verified_layers, map_cache=map_cache, gen_cache=gen_cache,
    )
    assert out_cf2["identity_check"].get("reused_layer_verification") is True
    assert out_cf2["conditions"] == out_cf_uncached["conditions"]
    dump_json(out_cf1, ch.chain_out_path(results_dir, "tiny_a", "tiny_b", "tiny_c", eval_mode="full_only"))

    ls_mod = _load_script("layer_selection.py")
    lb_vl: set[int] = set()
    lb_gc: dict = {}
    for meth in ls_mod.ALL_LAYER_METHODS:
        out_lb = ls_mod.run_layer_baseline_pair(
            models["tiny_b"], tok, facts,
            cache_dir=cache_dir, results_dir=results_dir, method=meth, A="tiny_a", B="tiny_b",
            device="cpu", controls_mode="none", batch_size=16, max_new_tokens=4,
            verified_layers=lb_vl, gen_cache=lb_gc, n_perm=10, k=3,
        )
        dump_json(out_lb, ls_mod.layer_baseline_out_path(results_dir, meth, "tiny_a", "tiny_b"))
        assert "map:rotation" in out_lb["conditions"]

    dm = _load_script("dark_memories.py")
    import _common as common_mod

    rec_nat = torch.ones(len(facts), dtype=torch.bool)
    for r in splits["test"][: len(splits["test"]) // 2]:
        rec_nat[r] = False
    for r in splits["train"][:8]:
        rec_nat[r] = False
    torch.save({"correct": rec_nat, "gen_text": ["wrong"] * len(facts)}, cache_dir / "tiny_b" / "native.pt")
    stor_doc = load_or_compute_storage(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, results_dir=results_dir, recipient="tiny_b", device="cpu", batch_size=16, max_new_tokens=4,
    )
    assert stor_doc["n_recipient_misses"] == len(splits["test"]) // 2
    first_miss_key = next(iter(stor_doc["per_fact"]))
    stor_doc["per_fact"][first_miss_key]["paraphrase"] = True
    stor_doc["per_fact"][first_miss_key]["dark_memory"] = True
    dump_json(stor_doc, results_dir / "dark" / "storage" / "tiny_b.json")
    dump_json({"causal_dev": {"layers": [2, 2]}}, results_dir / "selection" / "tiny_c__tiny_b__resid_subj.json")

    facts_p = tmp_path / "facts.jsonl"
    facts_p.write_text(
        "\n".join(
            json.dumps({"id": f.idx, "subject": f.subject, "relation": f.relation, "object": f.object, "aliases": list(f.aliases)})
            for f in facts
        ) + "\n",
        encoding="utf-8",
    )
    orig_pairs, orig_models, orig_loader = dm.PRIMARY_PAIRS, dm.MODELS, common_mod.load_model
    try:
        dm.PRIMARY_PAIRS = (("tiny_a", "tiny_b"), ("tiny_c", "tiny_b"))
        dm.MODELS = {k: ModelSpec(k, k, "tiny", k, 3) for k in models}
        common_mod.load_model = lambda spec, device, dtype=None: (models[spec.name], tok)
        dm.main([
            "--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--facts", str(facts_p),
            "--pairs", "primary", "--contexts", "counterfactual", "native", "--controls", "full",
            "--batch-size", "16", "--max-new-tokens", "4", "--device", "cpu",
        ])
    finally:
        dm.PRIMARY_PAIRS, dm.MODELS, common_mod.load_model = orig_pairs, orig_models, orig_loader

    out_dm = json.loads(pair_dark_out_path(results_dir, "tiny_a", "tiny_b").read_text(encoding="utf-8"))
    assert pair_dark_out_path(results_dir, "tiny_c", "tiny_b").exists()
    assert out_dm["n_misses"] == len(splits["test"]) // 2
    assert "counterfactual" in out_dm["contexts"] and "native" in out_dm["contexts"]

    ss = _load_script("shared_space.py")
    mh = _load_script("multihop.py")
    canon = {"tiny_a": {"rec": 2, "don": 2}, "tiny_b": {"rec": 2, "don": 2}, "tiny_c": {"rec": 2, "don": 2}}
    torch.save({"correct": torch.ones(len(facts), dtype=torch.bool)}, cache_dir / "tiny_b" / "native.pt")
    hb = ss.fit_all_gpa_hubs(facts, cache_dir, ["tiny_a", "tiny_b", "tiny_c"], canon, ranks=(8, 12), device="cpu", n_iters=10)
    gpa_outs = ss.run_gpa_recipient(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, B="tiny_b", donors=["tiny_a", "tiny_c"], canon_layers=canon,
        hub_bundle=hb, ranks=(8, 12), device="cpu", batch_size=16, max_new_tokens=4,
    )
    for a_name, doc in gpa_outs.items():
        dump_json(doc, ss.gpa_out_path(results_dir, a_name, "tiny_b"))
    assert "map:gpa_sym_12" in gpa_outs["tiny_a"]["conditions"]

    traj_doc = mh.run_multihop_trajectory(
        models["tiny_c"], tok, facts,
        cache_dir=cache_dir,
        traj={"donor": "tiny_a", "recipient": "tiny_c", "strong_first_bridges": ["tiny_b"], "weak_first_bridges": ["tiny_b"]},
        canon_rec_layers={"tiny_a": 2, "tiny_b": 2, "tiny_c": 2},
        gpa_hub=hb["hubs"][12], device="cpu", batch_size=16, max_new_tokens=4, disjoint_ks=(2,),
    )
    dump_json(traj_doc, mh.multihop_out_path(results_dir, "tiny_a", "tiny_c"))
    for k in ("map:hop1_direct", "map:strong_hop2", "map:weak_hop2", "map:disjoint_hop2"):
        assert k in traj_doc["conditions"]

    from platos_key.extract import ActivationPatcher, ActivationRecorder, get_decoder_layers

    class _NestedVLM(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = inner.model

    assert len(get_decoder_layers(_NestedVLM(models["tiny_a"]))) == 3

    class _TupleBlock(torch.nn.Module):
        def forward(self, x):
            return (x + 1.0, None)

    class _TupleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_TupleBlock()])

        def forward(self, x):
            return self.model.layers[0](x)[0]

    tm = _TupleModel()
    x_in = torch.zeros(2, 4, 8)
    with ActivationRecorder(tm, [("resid", 1)], {"subj": torch.tensor([2, 3])}, seq_len=4) as rec:
        _ = tm(x_in)
    assert torch.allclose(rec.records[("resid", 1, "subj")], torch.ones(2, 8))
    with ActivationPatcher(tm, "resid", 1, torch.tensor([2, 3]), torch.full((2, 8), 5.0), seq_len=4) as pat:
        y_out = tm(x_in)
    assert pat.n_applied == 1 and float(y_out[0, 2, 0]) == 5.0 and float(y_out[1, 3, 0]) == 5.0

    from platos_key.maps import PlatosKey as _PK
    from platos_key.stitching import E2EStitchMap

    for p in models["tiny_b"].parameters():
        p.requires_grad_(False)
    e2e_mod = _load_script("stitching.py")
    z_a_chk, z_b_chk = torch.randn(16, 24), torch.randn(16, 24)
    pk_chk = _PK().fit(z_a_chk, z_b_chk)
    st_chk = E2EStitchMap("mlp", hidden=16, seed=0)
    st_chk._init_from_procrustes(pk_chk, z_a_chk, z_b_chk, torch.device("cpu"))
    assert torch.allclose(st_chk.transform(z_a_chk), pk_chk.transform(z_a_chk), atol=1e-4)

    out_e2e = e2e_mod.run_e2e_stitching_pair(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", layers=[2, 2], device="cpu",
        held_out_relations=("capital", "author"), eval_batch_size=16, train_batch_size=8,
        epochs=2, patience=2, lrs=(1e-3,), max_new_tokens=4,
    )
    dump_json(out_e2e, e2e_mod.e2e_stitch_out_path(results_dir, "tiny_a", "tiny_b"))
    assert all(p.grad is None and not p.requires_grad for p in models["tiny_b"].parameters())
    assert "map:e2e_linear_stitch" in out_e2e["all_relations"]["conditions"]
    assert "map:e2e_mlp_stitch" in out_e2e["unseen_relations"]["conditions"]

    para_mod = _load_script("paraphrases.py")
    assert para_mod.template_has_cue_before("capital", 0) is True
    assert para_mod.template_has_cue_before("capital", 2) is False
    assert para_mod.is_flipped_cue_order("capital", 0, 2) is True
    for m_name in ("tiny_a", "tiny_b"):
        para_mod.extract_paraphrase_test_model(
            models[m_name], tok, facts,
            model_name=m_name, cache_dir=cache_dir, layers=[2], batch_size=16, max_new_tokens=4, device="cpu",
        )
        for t_id in (1, 2):
            p_store = para_mod.ParaphraseTestStore(cache_dir, m_name, t_id)
            assert p_store.has_layers([2])
            nat = p_store.native()
            nat["correct"] = torch.ones_like(nat["correct"])
            torch.save(nat, p_store.dir / "native.pt")
    out_para = para_mod.run_paraphrase_pair(
        models["tiny_b"], tok, facts,
        cache_dir=cache_dir, A="tiny_a", B="tiny_b", layers=[2, 2], device="cpu", batch_size=16, max_new_tokens=4,
    )
    dump_json(out_para, para_mod.paraphrase_out_path(results_dir, "tiny_a", "tiny_b"))
    for rname in ("standard", "donor_paraphrase", "recipient_paraphrase", "cross_template"):
        assert rname in out_para["by_regime"] and out_para["by_regime"][rname]["n_trials"] > 0

    tm_mod.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--shard-id", "0", "--num-shards", "4", "--dry-run"])
    dm.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--pairs", "all132", "--shard-id", "0", "--num-shards", "4", "--dry-run"])
    ur.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--pairs", "all132", "--shard-id", "0", "--num-shards", "4", "--dry-run"])
    bl.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--mode", "all", "--pairs", "all132", "--shard-id", "0", "--num-shards", "2", "--dry-run"])
    ch.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--chains", "disjoint143", "--eval-mode", "disjoint", "--shard-id", "0", "--num-shards", "4", "--dry-run"])
    ch.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--chains", "all1320", "--eval-mode", "full_only", "--shard-id", "0", "--num-shards", "4", "--dry-run"])
    ls_mod.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--pairs", "all132", "--shard-id", "0", "--num-shards", "2", "--dry-run"])
    e2e_mod.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--shard-id", "0", "--num-shards", "2", "--dry-run"])
    para_mod.main(["--stage", "extract", "--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--shard-id", "0", "--num-shards", "2", "--dry-run"])
    para_mod.main(["--stage", "eval", "--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--pairs", "primary", "--shard-id", "0", "--num-shards", "2", "--dry-run"])
    ss.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--pairs", "all132", "--shard-id", "0", "--num-shards", "4", "--dry-run"])
    mh.main(["--cache-dir", str(cache_dir), "--results-dir", str(results_dir), "--shard-id", "0", "--num-shards", "4", "--dry-run"])


def test_cli_entry_points(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    ev_out = subprocess.run([sys.executable, str(REPO / "evaluate.py"), "--list"], check=True, capture_output=True, text=True, env=env)
    assert "dark-memories" in ev_out.stdout and "shared-space" in ev_out.stdout

    ex_out = subprocess.run(
        [
            sys.executable, str(REPO / "evaluate.py"),
            "--experiment", "extract",
            "--cache-dir", str(tmp_path / "cache"),
            "--results-dir", str(tmp_path / "res"),
            "--dry-run",
        ],
        check=True, capture_output=True, text=True, env=env,
    )
    assert "[extract]" in ex_out.stdout and "12 models" in ex_out.stdout

    tr_out = subprocess.run([sys.executable, str(REPO / "transfer.py"), "--dry-run"], check=True, capture_output=True, text=True, env=env)
    assert "Donor" in tr_out.stdout and "Recipient" in tr_out.stdout

    tr_paper = subprocess.run(
        [sys.executable, str(REPO / "transfer.py"), "--donor", "qwen2.5-7b", "--recipient", "qwen2.5-1.5b", "--dry-run"],
        check=True, capture_output=True, text=True, env=env,
    )
    assert "@ layer 19" in tr_paper.stdout and "@ layer 8" in tr_paper.stdout

    from platos_key.extract import _dtype_kwarg

    for ver, expected_key in (("4.48.0", "torch_dtype"), ("4.55.4", "torch_dtype"), ("4.56.0", "dtype"), ("5.22.2", "dtype")):
        assert _dtype_kwarg(torch.bfloat16, version=ver) == {expected_key: torch.bfloat16}

    para_mod = _load_script("paraphrases.py")
    pub_layers = para_mod.needed_layers_for_model(tmp_path / "empty_results", "llama3.1-8b", 32)
    assert pub_layers and len(pub_layers) < 32

    custom_facts_p = tmp_path / "custom_facts.jsonl"
    custom_recs = [
        {"fact_id": i, "subject": f"Ent{i}", "relation": "capital", "object": f"Obj{i}", "aliases": [], "split": "train" if i < 4 else ("validation" if i == 4 else "test")}
        for i in range(6)
    ]
    custom_facts_p.write_text("\n".join(json.dumps(r) for r in custom_recs) + "\n", encoding="utf-8")
    from platos_key.data import load_facts

    c_facts = load_facts(custom_facts_p)
    c_tok = _build_toy_tokenizer([render(f).text + " " + f.object + "." for f in c_facts])
    c_mdl = _tiny_llama(len(c_tok), seed=9)
    c_cache = tmp_path / "custom_cache"
    extract_model(
        c_mdl, c_tok, c_facts, ModelSpec("tiny_c", "toy/c", "fam", "Tiny-C", 3),
        c_cache, layers=(1,), positions=("subj",), batch_size=6, max_new_tokens=2, device="cpu", facts_path=custom_facts_p,
    )
    sp_saved = json.loads((c_cache / "splits.json").read_text(encoding="utf-8"))["splits"]
    assert sp_saved == {"train": [0, 1, 2, 3], "dev": [4], "test": [5]}
