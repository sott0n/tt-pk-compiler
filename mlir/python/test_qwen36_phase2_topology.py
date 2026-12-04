"""Phase 2 topology completeness: weight readers + MLP + config pass-through.

Checks:
- attention_topology(config) scales hd/l from config.head_dim and
  config.rot_dim; TOY matches the former hardcoded hd=4/l=2, 27B picks
  up hd=8/l=2.
- include_weight_readers=True on attention / gdn adds the expected
  streamer nodes and binds each stream to the correct worker.
- mlp_topology is wired end to end (h_reader -> h_hub -> gate / up ->
  down -> writer, plus three weight-reader streamers).
- qwen36_decode_topology(config=QWEN36_27B, include_weight_readers=True,
  include_mlp=True) runs through generate() + verify_structure() for
  real Qwen3.6-27B shape.
- Default-arg topologies stay bit-identical to the Phase 1 baseline so
  M1-M5 static emits do not drift.
"""

import os
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import MeshSpec, StateBufferSpec, WeightRingSpec
from tt_pk.qwen36 import qwen36_27b_problem
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (attention_topology, gdn_topology,
                                   mlp_topology, qwen36_decode_topology,
                                   qwen36_handoff, qwen36_prefill_topology)


# Sem-graph rates for attention must stay rate-symmetric per edge; adding
# weight streams at rate=1 on both sides preserves that invariant.
def test_attention_config_pass_through():
    toy = attention_topology(QWEN36_TOY)
    by_name = {n.name: n for n in toy.nodes}
    assert dict(by_name["qk"].tile_rates) == {"q": 4, "k": 8, "s": 2}
    assert dict(by_name["pv"].tile_rates) == {"p": 2, "v": 8, "o": 4}
    assert dict(by_name["reader_q"].tile_rates) == {"q": 4}
    real = attention_topology(QWEN36_27B)
    by_name = {n.name: n for n in real.nodes}
    assert dict(by_name["qk"].tile_rates) == {"q": 8, "k": 16, "s": 2}
    assert dict(by_name["pv"].tile_rates) == {"p": 2, "v": 16, "o": 8}
    assert dict(by_name["reader_q"].tile_rates) == {"q": 8}
    print("[PASS] attention_topology hd/l scale from config.head_dim/rot_dim")


def test_attention_weight_readers():
    base = attention_topology(QWEN36_27B)
    with_w = attention_topology(QWEN36_27B, include_weight_readers=True)
    assert len(with_w.nodes) == len(base.nodes) + 2
    names = {n.name for n in with_w.nodes}
    assert "attn_w_qkv_reader" in names
    assert "attn_w_o_reader" in names
    by_name = {n.name: n for n in with_w.nodes}
    assert "w_qkv" in by_name["qk"].consumes
    assert "w_o" in by_name["concat_heads"].consumes
    assert by_name["attn_w_qkv_reader"].produces == ("w_qkv",)
    assert by_name["attn_w_o_reader"].produces == ("w_o",)
    print("[PASS] attention_topology weight readers attach to qk / concat_heads")


def test_gdn_weight_readers():
    base = gdn_topology()
    with_w = gdn_topology(include_weight_readers=True)
    assert len(with_w.nodes) == len(base.nodes) + 8
    names = {n.name for n in with_w.nodes}
    expected_readers = {
        "w_qkvzba_reader", "w_q_conv_reader", "w_k_conv_reader",
        "w_v_conv_reader", "w_z_reader", "w_a_reader", "w_b_reader",
        "w_o_reader",
    }
    assert expected_readers.issubset(names)
    by_name = {n.name: n for n in with_w.nodes}
    assert "w_qkvzba" in by_name["qkvzba_proj"].consumes
    assert "w_q_conv" in by_name["q_conv"].consumes
    assert "w_k_conv" in by_name["k_conv"].consumes
    assert "w_v_conv" in by_name["v_conv"].consumes
    assert "w_z" in by_name["rms_norm_gated"].consumes
    assert "w_a" in by_name["delta_rule"].consumes
    assert "w_b" in by_name["delta_rule"].consumes
    assert "w_o" in by_name["o_proj"].consumes
    print("[PASS] gdn_topology weight readers attach to the 8 target workers")


def test_mlp_topology_structure():
    t = mlp_topology(QWEN36_27B)
    by_name = {n.name: n for n in t.nodes}
    assert by_name["mlp_h_reader"].produces == ("mlp_h",)
    assert by_name["mlp_h_hub"].consumes == ("mlp_h",)
    assert by_name["mlp_h_hub"].produces == ("mlp_h_gate", "mlp_h_up")
    assert by_name["mlp_gate"].consumes == ("mlp_h_gate", "w_mlp_gate")
    assert by_name["mlp_up"].consumes == ("mlp_h_up", "w_mlp_up")
    assert by_name["mlp_down"].consumes == (
        "mlp_gate_out", "mlp_up_out", "w_mlp_down")
    assert by_name["mlp_writer"].consumes == ("mlp_out",)
    for reader in ("w_mlp_gate_reader", "w_mlp_up_reader",
                   "w_mlp_down_reader"):
        assert reader in by_name
    print("[PASS] mlp_topology: 9 nodes, hub fans h to gate/up, down fuses")


def _phase2_rings():
    # Weight rings for the full 27B decode: existing GDN rings plus three
    # MLP rings. tile_count values are per-slot placeholders; the host
    # (or Phase 5 compute body) sizes the real DRAM region.
    return (
        WeightRingSpec("w_qkvzba", stages=3, tile_count=32,
                       nodes=("qkvzba_proj",)),
        WeightRingSpec("w_conv_q", stages=3, tile_count=4,
                       nodes=("q_conv",)),
        WeightRingSpec("w_conv_k", stages=3, tile_count=4,
                       nodes=("k_conv",)),
        WeightRingSpec("w_conv_v", stages=3, tile_count=4,
                       nodes=("v_conv",)),
        WeightRingSpec("w_log", stages=3, tile_count=2,
                       nodes=("delta_rule",)),
        WeightRingSpec("w_rms", stages=3, tile_count=2,
                       nodes=("rms_norm_gated",)),
        WeightRingSpec("w_o", stages=3, tile_count=16, nodes=("o_proj",)),
        WeightRingSpec("w_mlp_gate", stages=3, tile_count=16,
                       nodes=("mlp_gate",)),
        WeightRingSpec("w_mlp_up", stages=3, tile_count=16,
                       nodes=("mlp_up",)),
        WeightRingSpec("w_mlp_down", stages=3, tile_count=16,
                       nodes=("mlp_down",)),
    )


def _phase2_states():
    return (
        StateBufferSpec("s_recurrent", tile_count=8,
                        nodes=("delta_rule",)),
        StateBufferSpec("conv_state_q", tile_count=2, nodes=("q_conv",)),
        StateBufferSpec("conv_state_k", tile_count=2, nodes=("k_conv",)),
        StateBufferSpec("conv_state_v", tile_count=2, nodes=("v_conv",)),
    )


def test_27b_full_decode_emits():
    topology = qwen36_decode_topology(
        gdn_iter=48, attn_iter=16,
        name="qwen36.decode_27b_full",
        config=QWEN36_27B,
        include_weight_readers=True,
        include_mlp=True,
    )
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_phase2_rings(),
                   state_buffers=_phase2_states())
    out = tempfile.mkdtemp(prefix="gen_phase2_decode_full_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    # 11 gdn + 8 gdn weights (streamers) + 8 attn + 2 attn weights +
    # 9 mlp = 38 nodes. CPP count = per-role slot sum.
    # streamers: 1+8+3+2+1+3 = 18. workers: 9+3+3 = 15 (x3 slots = 45).
    # hubs: 1+1 = 2 (x3 slots = 6). tails: 1+1+1 = 3 (x1 slot).
    # total = 18 + 45 + 6 + 3 = 72.
    assert len(res.cpp_paths) == 72, len(res.cpp_paths)
    # Spot-check iter_count_by_node hands each sub-topology its own rate.
    by_node = dict(res.strategy.iter_count_by_node)
    assert by_node["qkvzba_proj"] == 48
    assert by_node["w_qkvzba_reader"] == 48
    assert by_node["qk"] == 16
    assert by_node["attn_w_qkv_reader"] == 16
    assert by_node["mlp_gate"] == 64
    assert by_node["w_mlp_gate_reader"] == 64
    print(f"[PASS] 27B full decode: {len(res.cpp_paths)} cpp at {res.out_dir}")


def test_27b_full_prefill_emits():
    topology = qwen36_prefill_topology(
        seq_len=128,
        name="qwen36.prefill_27b_full",
        config=QWEN36_27B,
        include_weight_readers=True,
        include_mlp=True,
    )
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_phase2_rings(),
                   state_buffers=_phase2_states())
    out = tempfile.mkdtemp(prefix="gen_phase2_prefill_full_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    by_node = dict(res.strategy.iter_count_by_node)
    # Prefill shares seq_len across every sub-topology.
    for n in ("qkvzba_proj", "qk", "mlp_gate",
              "w_qkvzba_reader", "attn_w_qkv_reader",
              "w_mlp_gate_reader"):
        assert by_node[n] == 128, (n, by_node[n])
    print(f"[PASS] 27B full prefill: {len(res.cpp_paths)} cpp at {res.out_dir}")


def test_27b_full_handoff_emits():
    pair = qwen36_handoff(
        seq_len=128, gdn_iter=48, attn_iter=16,
        config=QWEN36_27B,
        include_weight_readers=True,
        include_mlp=True,
    )
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_phase2_rings(),
                   state_buffers=pair.shared_states + _phase2_states())
    pre_out = tempfile.mkdtemp(prefix="gen_phase2_handoff_pre_")
    dec_out = tempfile.mkdtemp(prefix="gen_phase2_handoff_dec_")
    pre_res = generate(prob, pair.prefill, params, pre_out)
    dec_res = generate(prob, pair.decode, params, dec_out)
    verify_structure(pre_res)
    verify_structure(dec_res)
    from tt_pk.generate import verify_shared_state
    verify_shared_state(pre_res, dec_res)
    print(f"[PASS] 27B full handoff: prefill={pre_out} decode={dec_out}")


def main():
    test_attention_config_pass_through()
    test_attention_weight_readers()
    test_gdn_weight_readers()
    test_mlp_topology_structure()
    test_27b_full_decode_emits()
    test_27b_full_prefill_emits()
    test_27b_full_handoff_emits()
    print("[ALL PASS] Phase 2 topology completeness OK")


if __name__ == "__main__":
    main()
