"""scripts/checkpoint_size.py on tiny made-up checkpoints: sizes come from the safetensors headers, and an oQ
checkpoint is matched with the variant of the same total memory (prereg/oq_olmoe.md)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("checkpoint_size", ROOT / "scripts" / "checkpoint_size.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

CONFIG = {"num_hidden_layers": 2, "num_experts": 4, "hidden_size": 64, "intermediate_size": 32}
EXPERT_WEIGHTS = 2 * 4 * 3 * 64 * 32  # 49,152


def checkpoint(folder: Path, expert_bits: int, other_bits: int, split: bool = False) -> Path:
    """Two layers of four experts packed at expert_bits (affine, group 64: 16-bit scale and offset per 64 weights),
    attention and embeddings at other_bits, one norm in fp16; optionally split over two files."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(CONFIG))

    def packed(rows, cols, bits):
        return {"weight": np.zeros((rows, cols * bits // 32), np.uint32),
                "scales": np.zeros((rows, cols // 64), np.float16), "biases": np.zeros((rows, cols // 64), np.float16)}

    tensors = {}
    for layer in range(2):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            # four experts of 32 x 64 weights each; only the bytes matter here, so stored as 128 rows of 64
            for key, value in packed(128, 64, expert_bits).items():
                tensors[f"model.layers.{layer}.mlp.switch_mlp.{proj}.{key}"] = value
        for key, value in packed(64, 64, other_bits).items():
            tensors[f"model.layers.{layer}.self_attn.q_proj.{key}"] = value
    for key, value in packed(100, 64, other_bits).items():
        tensors[f"model.embed_tokens.{key}"] = value
    tensors["model.norm.weight"] = np.zeros(64, np.float16)
    if split:
        names = sorted(tensors)
        save_file({n: tensors[n] for n in names[::2]}, str(folder / "model-00001-of-00002.safetensors"))
        save_file({n: tensors[n] for n in names[1::2]}, str(folder / "model-00002-of-00002.safetensors"))
    else:
        save_file(tensors, str(folder / "model.safetensors"))
    return folder


def test_sizes_come_from_the_headers(tmp_path):
    four = cs.size(checkpoint(tmp_path / "four", 4, 4))
    assert four["expert_weights"] == EXPERT_WEIGHTS
    assert four["expert_bits_per_weight"] == 4.5  # 4 bits plus 32 bits of scale and offset per 64 weights
    on_disk = sum(p.stat().st_size for p in (tmp_path / "four").glob("*.safetensors"))
    assert four["bytes"] < on_disk < four["bytes"] + 4096  # tensors plus the headers
    split = cs.size(checkpoint(tmp_path / "split", 4, 4, split=True))
    assert (split["bytes"], split["expert_bytes"]) == (four["bytes"], four["expert_bytes"])


def test_a_checkpoint_matches_the_variant_of_the_same_memory(tmp_path):
    source = cs.size(checkpoint(tmp_path / "source", 4, 4))
    other = source["bytes"] - source["expert_bytes"]
    # experts at 3 bits (3.5 with scales) and the rest at 4: the memory of a 4/2 variant at half its experts hot
    same = cs.size(checkpoint(tmp_path / "same", 3, 4))
    match = cs.compare(same, source, 3.5, 0.01)
    assert match["partner_bytes"] == other + EXPERT_WEIGHTS * 3.5 / 8 and match["ratio"] == 1.0 and match["matches"]
    # the same experts with the rest at 8 bits holds more memory than the variant: no match
    more = cs.size(checkpoint(tmp_path / "more", 3, 8))
    assert not cs.compare(more, source, 3.5, 0.01)["matches"]


def test_the_script_fails_on_a_mismatch(tmp_path, capsys):
    source = checkpoint(tmp_path / "source", 4, 4)
    same = checkpoint(tmp_path / "same", 3, 4)
    assert cs.main([str(same), "--name", "x", "--partner", str(source), "--partner-expert-bpw", "3.5"]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["name"] == "x" and line["matches"]
    assert cs.main([str(same), "--partner", str(source), "--partner-expert-bpw", "3.0"]) == 1


def test_the_line_names_no_local_path(tmp_path, monkeypatch):
    """A Hugging Face cache snapshot is named repo@revision, a folder under the working directory relative to it, so
    sizes.jsonl can go out with the release."""
    snap = tmp_path / "hub" / "models--mlx-community--OLMoE-1B-7B-0125-Instruct-4bit" / "snapshots" / "e2384419"
    snap.mkdir(parents=True)
    assert cs.shown(snap) == "mlx-community/OLMoE-1B-7B-0125-Instruct-4bit@e2384419"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "olmoe-oq3e").mkdir(parents=True)
    assert cs.shown(Path("models/olmoe-oq3e")) == "models/olmoe-oq3e"
    assert cs.shown(tmp_path / "models" / "olmoe-oq3e") == "models/olmoe-oq3e"


def test_closest_hot_count_by_memory():
    import importlib.util
    spec = importlib.util.spec_from_file_location("checkpoint_size_closest", ROOT / "scripts" / "checkpoint_size.py")
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    partner = {"folder": "src", "bytes": 17180913664, "expert_bytes": 16307453952, "expert_weights": 28991029248}
    line = cs.closest_hot({"bytes": 13557035008}, partner, 128, 0.01)  # exactly the memory of 64 hot (uniform 3 bits)
    assert line["hot"] == 64 and line["ratio"] == 1.0 and line["partner_expert_bits_per_weight"] == 3.5
    line = cs.closest_hot({"bytes": 13900000000}, partner, 128, 0.01)
    assert line["hot"] == 70 and line["matches"]
    assert not cs.closest_hot({"bytes": 30_000_000_000}, partner, 128, 0.01)["matches"]  # beyond 128 hot
