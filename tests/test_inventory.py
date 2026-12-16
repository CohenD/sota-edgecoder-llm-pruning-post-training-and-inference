from edgecoder.arch.inventory import Inventory, TensorInfo


def _inv():
    inv = Inventory("x/y", "deadbeef")
    rows = [
        ("layers.0.ffn.experts.0.w1.weight", "I8", [8, 4], 32),
        ("layers.0.ffn.experts.1.w1.weight", "I8", [8, 4], 32),
        ("layers.0.ffn.experts.0.w1.scale", "F8_E8M0", [8, 1], 8),
        ("layers.0.ffn.experts.1.w1.scale", "F8_E8M0", [8, 1], 8),
        ("layers.0.ffn.shared_experts.w1.weight", "F8_E4M3", [8, 8], 64),
        ("layers.0.ffn.gate.weight", "BF16", [2, 8], 32),
        ("layers.0.attn.wq_a.weight", "F8_E4M3", [8, 8], 64),
        ("layers.1.engram.embed.weight", "F8_E4M3", [100, 8], 800),
        ("model.layers.0.mlp.experts.3.down_proj.weight", "BF16", [4, 4], 32),
        ("embed.weight", "BF16", [10, 8], 160),
        ("vision.blocks.0.attn.wqkv.weight", "BF16", [4, 4], 32),
    ]
    for n, d, s, b in rows:
        inv.tensors[n] = TensorInfo(n, d, s, b, "shard")
    return inv


def test_categorize_and_summary():
    inv = _inv()
    cats = inv.categorize()
    assert cats["layers.0.ffn.experts.0.w1.scale"] == "routed_experts"
    assert cats["layers.0.ffn.shared_experts.w1.weight"] == "shared_experts"
    assert cats["layers.0.ffn.gate.weight"] == "router"
    assert cats["layers.1.engram.embed.weight"] == "engram_tables"
    assert cats["model.layers.0.mlp.experts.3.down_proj.weight"] == "routed_experts"
    assert cats["vision.blocks.0.attn.wqkv.weight"] == "vision"
    s = inv.summary()
    assert s["total_bytes"] == sum(t.nbytes for t in inv.tensors.values())
    assert s["experts_per_layer"] == [3]  # layer 0: experts 0, 1 (ffn) and 3 (hf naming)


def test_roundtrip(tmp_path):
    inv = _inv()
    p = tmp_path / "inv.json"
    inv.save(p)
    assert Inventory.load(p).summary() == inv.summary()
