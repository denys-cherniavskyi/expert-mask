"""Checks for the looped-MoE trace helpers (expert_mask/loop_analysis.py) and scripts/inkling_estimate.py: no model."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from expert_mask.loop_analysis import fold_columns, layer_masks, looped_layers, mask_recall, pass_overlap, passes

ROOT = Path(__file__).resolve().parents[1]
# The tiny model's visit order: layers 2-3 run three times (tests/test_inkling.py).
VISITS = [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]


def trace(experts, prompt_len=0, moe_layers=VISITS):
    return SimpleNamespace(experts=np.asarray(experts, dtype=np.uint16), prompt_len=prompt_len, moe_layers=np.array(moe_layers))


def test_passes_and_looped_layers():
    assert passes(VISITS).tolist() == [0, 0, 0, 0, 1, 1, 2, 2, 0, 0]
    assert looped_layers(VISITS) == {2: [2, 4, 6], 3: [3, 5, 7]}
    assert passes([0, 1, 2]).tolist() == [0, 0, 0] and looped_layers([0, 1, 2]) == {}


def test_fold_sums_the_passes_of_each_layer():
    per_column = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    folded = fold_columns(per_column, VISITS)
    assert folded[:, 0].tolist() == [0, 1, 2 + 4 + 6, 3 + 5 + 7, 8, 9]


def rows_with(passes_experts, k=2, rows=6):
    """[rows, 10, k] with layer 2's passes picking `passes_experts[p]` and everything else expert 0, 1."""
    out = np.tile(np.arange(k), (rows, len(VISITS), 1))
    for p, chosen in enumerate(passes_experts):
        out[:, [2, 4, 6][p]] = chosen
    return out


def test_overlap_is_one_when_every_pass_picks_the_same_and_zero_when_none_share():
    same = pass_overlap([trace(rows_with([[3, 5], [3, 5], [3, 5]]))], 8)
    assert same[2] == {"pairs": {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0}, "all": 1.0, "distinct": 1.0}
    apart = pass_overlap([trace(rows_with([[0, 1], [2, 3], [4, 5]]))], 8)
    assert apart[2] == {"pairs": {(0, 1): 0.0, (0, 2): 0.0, (1, 2): 0.0}, "all": 0.0, "distinct": 3.0}
    half = pass_overlap([trace(rows_with([[0, 1], [1, 2], [0, 1]]))], 8)
    assert half[2]["pairs"] == {(0, 1): 0.5, (0, 2): 1.0, (1, 2): 0.5} and half[2]["distinct"] == 1.5


def test_overlap_keeps_prompt_and_answer_apart():
    experts = np.concatenate([rows_with([[0, 1], [0, 1], [0, 1]], rows=4), rows_with([[0, 1], [2, 3], [4, 5]], rows=3)])
    t = trace(experts, prompt_len=4)
    assert pass_overlap([t], 8, "prefill")[2]["all"] == 1.0
    assert pass_overlap([t], 8, "decode")[2]["all"] == 0.0


def test_random_picks_share_about_k_over_e():
    rng = np.random.default_rng(0)
    experts = np.stack([np.stack([rng.choice(64, 8, replace=False) for _ in VISITS]) for _ in range(3000)])
    got = pass_overlap([trace(experts)], 64)
    assert got[2]["pairs"][(0, 1)] == pytest.approx(8 / 64, abs=0.01)


def test_masks_are_per_layer_with_passes_pooled():
    # Layer 2: pass 0 uses 3, 4; passes 1 and 2 use 5, 4. Pooled, 4 is first and 5 second.
    t = trace(rows_with([[3, 4], [4, 5], [4, 5]]))
    masks = layer_masks([t], 8, VISITS, 2)
    assert len(masks) == 6 and masks[2] == [4, 5] and masks[0] == [0, 1]


def test_mask_recall_shared_own_and_first_pass():
    pick = [trace(rows_with([[0, 1], [0, 1], [2, 3]]))]
    evaluate = [trace(rows_with([[0, 1], [0, 1], [2, 3]]))]
    recall = mask_recall(pick, evaluate, 8, 2)
    assert recall[2] == {"shared": [1.0, 1.0, 0.0], "own": [1.0, 1.0, 1.0], "first": [1.0, 1.0, 0.0]}


def test_estimate_of_the_real_checkpoint(tmp_path):
    if not (ROOT / "data" / "inkling2-mini" / "config.json").exists():
        pytest.skip("data/inkling2-mini (the checkpoint's config and index) not here")
    spec = importlib.util.spec_from_file_location("inkling_estimate", ROOT / "scripts" / "inkling_estimate.py")
    estimate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(estimate)
    estimate.main(["--out", str(tmp_path / "e.md")])
    text = (tmp_path / "e.md").read_text()
    assert "48 MoE calls per token" in text and "layers 20-23 {'bits': 4, 'group_size': 64, 'mode': 'affine'}" in text
    assert (ROOT / "runs" / "2026-11-27_inkling_estimate.md").read_text() == text  # the committed estimate is this output
