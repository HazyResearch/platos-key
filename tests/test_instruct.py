"""Tests for the 3-model instruction-tuned geometry check (Section 4.1, Table 3)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from platos_key.data import (
    ALL_MODELS,
    INSTRUCT_BASE_PAIRING,
    INSTRUCT_EVAL_PAIRS,
    INSTRUCT_MODEL_NAMES,
    INSTRUCT_MODELS,
    MODEL_NAMES,
    MODELS,
    shard_models_balanced,
)
from platos_key.maps import PlatosKey

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import instruct as instruct_script  # noqa: E402


def test_instruct_registry_and_pair_structure() -> None:
    assert len(MODELS) == 12
    assert len(MODEL_NAMES) == 12
    assert len(ALL_MODELS) == 15

    assert set(INSTRUCT_MODEL_NAMES) == {"llama3.1-8b-inst", "qwen2.5-7b-inst", "gemma2-9b-it"}
    for base, inst in INSTRUCT_BASE_PAIRING:
        assert base in MODELS
        assert inst in INSTRUCT_MODELS
        assert inst in ALL_MODELS
        assert MODELS[base].n_layers == INSTRUCT_MODELS[inst].n_layers
        assert MODELS[base].family == INSTRUCT_MODELS[inst].family

    assert len(INSTRUCT_EVAL_PAIRS) == 12
    blocks = [blk for _, _, blk in INSTRUCT_EVAL_PAIRS]
    assert blocks.count("base_to_instruct") == 3
    assert blocks.count("instruct_to_base") == 3
    assert blocks.count("instruct_to_instruct") == 6
    assert len({(a, b) for a, b, _ in INSTRUCT_EVAL_PAIRS}) == 12

    by_rec: dict[str, list[tuple[str, str]]] = {}
    for a, b, blk in INSTRUCT_EVAL_PAIRS:
        by_rec.setdefault(b, []).append((a, blk))
    counts = {r: len(v) for r, v in by_rec.items()}
    s0 = shard_models_balanced(sorted(by_rec), 0, 2, counts=counts)
    s1 = shard_models_balanced(sorted(by_rec), 1, 2, counts=counts)
    assert set(s0) | set(s1) == set(by_rec)
    assert set(s0) & set(s1) == set()
    p0 = sum(len(by_rec[r]) for r in s0)
    p1 = sum(len(by_rec[r]) for r in s1)
    assert p0 + p1 == 12
    assert abs(p0 - p1) <= 2


def test_wide_bands_and_rotation_drift_metrics() -> None:
    for m in INSTRUCT_MODEL_NAMES:
        LA = instruct_script.wide_donor_band(m)
        LB = instruct_script.wide_recipient_band(m)
        LB_wide = instruct_script.wide_recipient_band(m, pad_lo=3, pad_hi=4)
        assert LA[0] == 1 and LA[-1] < ALL_MODELS[m].n_layers
        assert LB[0] >= 1 and LB[-1] < ALL_MODELS[m].n_layers
        assert len(LB) == 6 and len(LB_wide) >= 10

    g = torch.Generator().manual_seed(0)
    Z = torch.randn(64, 16, generator=g)
    pk_id = PlatosKey().fit(Z, 2.5 * Z + 0.3)
    dr = instruct_script.compute_rotation_drift_metrics(pk_id)
    assert abs(dr["mean_diag_R"] - 1.0) < 1e-5
    assert dr["rel_fro_R_minus_I"] < 1e-4

    Q = torch.zeros(16, 16)
    for i in range(0, 16, 2):
        Q[i, i + 1] = 1.0
        Q[i + 1, i] = -1.0
    pk_rot = PlatosKey().fit(Z, Z @ Q)
    dr_rot = instruct_script.compute_rotation_drift_metrics(pk_rot)
    assert abs(dr_rot["mean_diag_R"]) < 1e-5
    assert abs(dr_rot["rel_fro_R_minus_I"] - 1.0) < 1e-4


def test_instruct_cli_dry_runs(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    for stage in ("extract", "eval"):
        cp = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "instruct.py"),
                "--stage",
                stage,
                "--cache-dir",
                str(tmp_path / "cache"),
                "--results-dir",
                str(tmp_path / "res"),
                "--shard-id",
                "0",
                "--num-shards",
                "2",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert cp.returncode == 0
        if stage == "eval":
            assert "Shard 0/2:" in cp.stdout and "pairs" in cp.stdout


def test_instruct_unseen_answer_breakdown(tmp_path: Path) -> None:
    """Verify run_instruct_pair indexes unseen_answer_mask by row ID (not dict keys)."""
    from platos_key.data import Fact, ModelSpec, dump_json, render
    from platos_key.extract import extract_model
    from test_e2e_cli import _build_toy_tokenizer, _tiny_llama

    facts: list[Fact] = []
    splits: dict[str, list[int]] = {"train": [], "dev": [], "test": []}
    for sp_name, n_subj in (("train", 10), ("dev", 4), ("test", 6)):
        tag = sp_name.capitalize()
        for s_idx in range(n_subj):
            fid = len(facts)
            # Half of test facts reuse a training answer ("SharedObj"), half use a novel answer.
            obj = "SharedObj" if (sp_name == "train" and s_idx == 0) or (sp_name == "test" and s_idx < 3) else f"Obj{tag}{s_idx:02d}"
            facts.append(Fact(fid, f"Subj{tag}{s_idx:02d}", "capital", obj))
            splits[sp_name].append(fid)

    tok = _build_toy_tokenizer([render(f).text + " " + f.object + "." for f in facts])
    V = len(tok)
    cache_dir, results_dir = tmp_path / "cache", tmp_path / "res"
    m_a, m_b = _tiny_llama(V, seed=1), _tiny_llama(V, seed=2)
    for name, mdl in (("tiny_base", m_a), ("tiny_inst", m_b)):
        extract_model(
            mdl, tok, facts, ModelSpec(name, f"toy/{name}", "tiny", name, 3),
            cache_dir, layers=(1, 2), positions=("subj",), batch_size=16, max_new_tokens=3, device="cpu", splits=splits,
        )
        torch.save({"correct": torch.ones(len(facts), dtype=torch.bool)}, cache_dir / name / "native.pt")

    dump_json({"causal_dev": {"layers": [2, 2]}}, results_dir / "instruct" / "selection" / "tiny_base__tiny_inst__resid_subj.json")
    out = instruct_script.run_instruct_pair(
        m_b, tok, facts,
        cache_dir=cache_dir, results_dir=results_dir, A="tiny_base", B="tiny_inst", block="base_to_instruct",
        device="cpu", batch_size=16, max_new_tokens=3,
    )
    assert out["n_unseen_answer"] == 3
    assert out["unseen_answer_conditions"]["map:rotation"]["n"] == 3
