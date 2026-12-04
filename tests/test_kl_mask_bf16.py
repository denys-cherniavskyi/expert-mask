"""scripts/kl_mask_bf16.py (prereg/mask_bf16.md) end to end on a tiny bf16 qwen3_moe model, written before the rental:
the layout outside the experts is oQ's (attention, embeddings, head at 8 bits, routers in bf16), the experts are rounded
once from bf16, each own mask is scored on its own workload against the reference files, the uniform variant on all."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models import qwen3_moe
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from tests.test_record import VOCAB
from tests.test_scripts import SETS, build, run, script  # noqa: F401 (run is a fixture)

ROOT = Path(__file__).resolve().parents[1]


def dense():
    """The tiny qwen3_moe of the tests with dimensions that groups of 64 divide, in bf16, as a bf16 checkpoint loads."""
    mx.random.seed(1)
    args = qwen3_moe.ModelArgs(model_type="qwen3_moe", hidden_size=64, num_hidden_layers=3, intermediate_size=64, num_attention_heads=4,
                               num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[1], moe_intermediate_size=64,
                               rms_norm_eps=1e-6, vocab_size=VOCAB, num_key_value_heads=2, head_dim=16, rope_theta=10000.0,
                               tie_word_embeddings=False, max_position_embeddings=512, norm_topk_prob=True)
    model = qwen3_moe.Model(args)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def test_masks_from_bf16_in_the_oq_layout(run, tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_lm, "load", lambda path, *a, **k: (dense(), None) if path == "bf16" else (build(), None))
    ref = tmp_path / "ref"
    monkeypatch.setattr(sys, "argv", ["kl_eval.py", str(run), "--out", str(ref), "--budgets", "3", "--kinds", "set",
                                      "--reference-model", "bf16", "--reference-only"])
    script("kl_eval").main()
    km = script("kl_mask_bf16")
    model = dense()
    nn.quantize(model, group_size=64, bits=8, class_predicate=km.layout_predicate)
    layer = model.model.layers[0]
    assert isinstance(layer.self_attn.q_proj, nn.QuantizedLinear) and layer.self_attn.q_proj.bits == 8
    assert isinstance(model.model.embed_tokens, nn.QuantizedEmbedding) and isinstance(model.lm_head, nn.QuantizedLinear)
    assert type(layer.mlp.gate) is nn.Linear  # the router stays bf16
    assert not isinstance(layer.mlp.switch_mlp.gate_proj, QuantizedSwitchLinear)  # experts left to the masks
    out = tmp_path / "out"
    km.main([str(run), "--pick", "2", "--eval-skip", "1", "--bf16", "bf16", "--reference", str(ref), "--out", str(out),
             "--budgets", "3", "--uniform", "3"])
    rows = {json.loads(l)["variant"]: json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()}
    assert sorted(rows) == sorted([f"bf16 4/2 hot=3 mask=set:{s}" for s in SETS] + ["bf16 all-3bit"])
    for s in SETS:
        line = rows[f"bf16 4/2 hot=3 mask=set:{s}"]
        assert list(line["requests"]) == [f"{s}/3"]  # own workload only, the first evaluated request skipped
        assert abs(line["bits_per_weight"] - (3 * 4.5 + 5 * 2.5) / 8) < 1e-9
        assert all(r["kl"] >= -1e-6 for r in line["requests"].values())
    assert len(rows["bf16 all-3bit"]["requests"]) == 5 and abs(rows["bf16 all-3bit"]["bits_per_weight"] - 3.5) < 1e-9
    assert rows["bf16 all-3bit"]["total_bytes"] > rows["bf16 all-3bit"]["bytes"]
    km.main([str(run), "--pick", "2", "--eval-skip", "1", "--bf16", "bf16", "--reference", str(ref), "--out", str(out),
             "--budgets", "3", "--uniform", "3"])  # resumable: nothing added
    assert len((out / "results.jsonl").read_text().splitlines()) == 6
