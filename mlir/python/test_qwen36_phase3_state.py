"""Phase 3 state semantics: config-driven KV / recurrent / conv sizing,
GDN rate wiring, attention KV chunk pattern, DRAM-storage L1 skip.

Checks:
- Qwen36Config carries max_pos and kv_block with the expected defaults.
- handoff_states(config) derives kv_cache tile_count from
  (num_kv_heads, head_dim, max_pos) and recurrent_s from (NV, DK, DV),
  both with storage="dram" and the right shared_identity.
- gdn_resident_states(config) places conv_state_* with depth
  gdn_conv_k - 1.
- gdn_topology(..., wire_rates=True) sets per-head tile_rates
  derived from DK/TILE and DV/TILE on every GDN worker, and the sem
  graph stays rate-symmetric.
- attention_topology(..., chunk_kv=True) swaps the KV rates for
  (kv_block * HD/TILE) and cycles the KV stream over max_pos/TILE.
- StateBufferSpec(storage="dram") is skipped by the L1 budget check.
- 27B full decode with handoff_states + gdn_resident_states and
  wire_rates / chunk_kv on compiles through generate() without
  StrategyError.
"""

import os
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate, verify_shared_state, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import (AnalysisProblem, MeshSpec, StateBufferSpec,
                           WeightRingSpec)
from tt_pk.qwen36 import qwen36_27b_problem
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (TILE, attention_topology, gdn_resident_states,
                                   gdn_topology, handoff_states,
                                   qwen36_decode_topology, qwen36_handoff,
                                   qwen36_prefill_topology)
from tt_pk.strategy import StrategyError, compute_strategy


def test_config_state_defaults():
    assert QWEN36_TOY.max_pos == 2048
    assert QWEN36_TOY.kv_block == 8
    assert QWEN36_27B.max_pos == 2048
    assert QWEN36_27B.kv_block == 8
    print("[PASS] Qwen36Config exposes max_pos=2048, kv_block=8 on TOY/27B")


def test_handoff_states_config_derived():
    for cfg in (QWEN36_TOY, QWEN36_27B):
        specs = handoff_states(cfg)
        by_name = {s.name: s for s in specs}
        kv = by_name["kv_cache"]
        rs = by_name["recurrent_s"]
        expected_kv = (
            2 * (cfg.max_pos // TILE)
            * (cfg.num_kv_heads * cfg.head_dim // TILE))
        expected_rs = (
            cfg.gdn_num_v_heads
            * (cfg.gdn_head_dim_k // TILE)
            * (cfg.gdn_head_dim_v // TILE))
        assert kv.tile_count == expected_kv, (cfg.name, kv.tile_count,
                                              expected_kv)
        assert rs.tile_count == expected_rs, (cfg.name, rs.tile_count,
                                              expected_rs)
        assert kv.dtype == "bfp8_b"
        assert rs.dtype == "fp32"
        assert kv.storage == "dram"
        assert rs.storage == "dram"
        assert kv.shared_identity == "qwen36.kv_cache"
        assert rs.shared_identity == "qwen36.recurrent_s"
        assert kv.nodes == ("qk", "pv")
        assert rs.nodes == ("delta_rule",)
    print("[PASS] handoff_states derives KV from (NKV,HD,max_pos), "
          "recurrent_s from (NV,DK,DV); both DRAM / shared_identity set")


def test_gdn_resident_states_conv_depth():
    for cfg in (QWEN36_TOY, QWEN36_27B):
        specs = gdn_resident_states(cfg)
        expected_depth = cfg.gdn_conv_k - 1
        for s in specs:
            assert s.name.startswith("conv_state_")
            assert s.tile_count == expected_depth, (cfg.name, s.name,
                                                    s.tile_count)
            assert s.storage == "l1"
        assert tuple(s.name for s in specs) == (
            "conv_state_q", "conv_state_k", "conv_state_v")
    print("[PASS] gdn_resident_states: conv_state_{q,k,v} depth = "
          "gdn_conv_k - 1, storage=l1")


def test_gdn_wire_rates_from_config():
    for cfg in (QWEN36_TOY, QWEN36_27B):
        topo = gdn_topology(config=cfg, wire_rates=True)
        by_name = {n.name: n for n in topo.nodes}
        dk = cfg.gdn_head_dim_k // TILE
        dv = cfg.gdn_head_dim_v // TILE
        assert dict(by_name["qkvzba_proj"].tile_rates) == {
            "q": dk, "k": dk, "v": dv, "z": dv,
            "beta_pre": 1, "a_pre": 1}
        assert dict(by_name["q_conv"].tile_rates) == {
            "q": dk, "q_c": dk}
        assert dict(by_name["v_conv"].tile_rates) == {
            "v": dv, "v_c": dv}
        assert dict(by_name["delta_rule"].tile_rates) == {
            "q_n": dk, "k_n": dk, "v_c": dv,
            "beta_pre": 1, "a_pre": 1, "o": dv}
        assert dict(by_name["rms_norm_gated"].tile_rates) == {
            "o": dv, "z": dv, "o_norm": dv}
    print("[PASS] gdn_topology(wire_rates=True) sets tile_rates from "
          "DK/TILE, DV/TILE per GDN op")


def test_gdn_wire_rates_sem_graph_rate_parity():
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=(), state_buffers=())
    topo = gdn_topology(config=QWEN36_27B, wire_rates=True)
    strat = compute_strategy(prob, topo, StrategyParams(
        roles=RoleCount(streamer=1, worker=36, tail=1)))
    for e in strat.sem_graph:
        assert e.tile_rate_in == e.tile_rate_out, (
            e.stream, e.src, e.dst, e.tile_rate_in, e.tile_rate_out)
    print(f"[PASS] gdn wire_rates sem graph: {len(strat.sem_graph)} edges "
          f"all rate-symmetric")


def test_attention_chunk_kv_pattern():
    for cfg in (QWEN36_TOY, QWEN36_27B):
        topo = attention_topology(config=cfg, chunk_kv=True)
        by_name = {n.name: n for n in topo.nodes}
        hd = cfg.head_dim // TILE
        expected_rate = cfg.kv_block * hd
        expected_cycle = cfg.max_pos // TILE
        assert dict(by_name["reader_k"].tile_rates) == {
            "k": expected_rate}
        assert dict(by_name["reader_k"].output_cycle) == {
            "k": expected_cycle}
        assert dict(by_name["reader_v"].output_cycle) == {
            "v": expected_cycle}
        qk_rates = dict(by_name["qk"].tile_rates)
        assert qk_rates["k"] == expected_rate
        pv_rates = dict(by_name["pv"].tile_rates)
        assert pv_rates["v"] == expected_rate
    print("[PASS] attention_topology(chunk_kv=True) sets KV rate = "
          "kv_block*HD/TILE, cycle = max_pos/TILE")


def test_dram_storage_skips_l1_budget():
    # One giant DRAM-backed spec that would blow L1 if counted, plus a
    # small L1-resident spec that fits. compute_strategy must not raise
    # because the DRAM spec is skipped.
    huge = StateBufferSpec(
        name="kv_cache", tile_count=_very_big_count(),
        dtype="bfp8_b", nodes=("qk", "pv"),
        shared_identity="qwen36.kv_cache", storage="dram")
    small = StateBufferSpec("conv_state_q", tile_count=3,
                            nodes=("q_conv",), storage="l1")
    topo = qwen36_decode_topology(gdn_iter=48, attn_iter=16,
                                  config=QWEN36_27B)
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_gdn_only_rings(),
                   state_buffers=(huge, small))
    compute_strategy(prob, topo, params)
    print(f"[PASS] DRAM storage ({huge.tile_count} tiles) skipped by "
          f"L1 budget check")


def test_dram_storage_mlir_marker():
    topo = qwen36_decode_topology(gdn_iter=48, attn_iter=16,
                                  config=QWEN36_27B)
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_gdn_only_rings(),
                   state_buffers=handoff_states(QWEN36_27B))
    out = tempfile.mkdtemp(prefix="gen_phase3_dram_marker_")
    res = generate(prob, topo, params, out)
    verify_structure(res)
    with open(res.mlir_path) as f:
        mlir = f.read()
    assert 'storage = "dram"' in mlir
    assert 'name = "kv_cache"' in mlir
    assert 'name = "recurrent_s"' in mlir
    print("[PASS] DRAM-storage specs carry storage=\"dram\" in MLIR")


def test_27b_phase3_full_decode_emits():
    topo = qwen36_decode_topology(
        gdn_iter=48, attn_iter=16,
        name="qwen36.decode_27b_phase3",
        config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_phase3_rings(),
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    out = tempfile.mkdtemp(prefix="gen_phase3_decode_27b_")
    res = generate(prob, topo, params, out)
    verify_structure(res)
    # Node and cpp counts match the Phase 2 full decode: 38 nodes, 72 cpp.
    assert len(res.strategy.roles) == 38, len(res.strategy.roles)
    assert len(res.cpp_paths) == 72, len(res.cpp_paths)
    attn_edges = [e for e in res.strategy.sem_graph
                  if e.stream.startswith("attn_")]
    for e in attn_edges:
        assert e.tile_rate_in == e.tile_rate_out, (e.stream,
                                                   e.tile_rate_in,
                                                   e.tile_rate_out)
    gdn_edges = [e for e in res.strategy.sem_graph
                 if not e.stream.startswith("attn_")]
    for e in gdn_edges:
        assert e.tile_rate_in == e.tile_rate_out, (e.stream,
                                                   e.tile_rate_in,
                                                   e.tile_rate_out)
    print(f"[PASS] 27B Phase 3 full decode: {len(res.cpp_paths)} cpp, "
          f"sem graph rate-symmetric "
          f"(attn={len(attn_edges)}, gdn={len(gdn_edges)}), "
          f"out={res.out_dir}")


def test_27b_phase3_handoff_emits():
    pair = qwen36_handoff(
        seq_len=128, gdn_iter=48, attn_iter=16,
        config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=_phase3_rings(),
                   state_buffers=(pair.shared_states
                                  + gdn_resident_states(QWEN36_27B)))
    pre = tempfile.mkdtemp(prefix="gen_phase3_handoff_pre_")
    dec = tempfile.mkdtemp(prefix="gen_phase3_handoff_dec_")
    pre_res = generate(prob, pair.prefill, params, pre)
    dec_res = generate(prob, pair.decode, params, dec)
    verify_structure(pre_res)
    verify_structure(dec_res)
    verify_shared_state(pre_res, dec_res)
    print(f"[PASS] 27B Phase 3 handoff: pre={pre} dec={dec}, "
          f"shared_identity cross-check OK")


def _very_big_count():
    return (
        2
        * (QWEN36_27B.max_pos // TILE)
        * (QWEN36_27B.num_kv_heads * QWEN36_27B.head_dim // TILE))


def _gdn_only_rings():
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
    )


def _phase3_rings():
    return _gdn_only_rings() + (
        WeightRingSpec("w_mlp_gate", stages=3, tile_count=16,
                       nodes=("mlp_gate",)),
        WeightRingSpec("w_mlp_up", stages=3, tile_count=16,
                       nodes=("mlp_up",)),
        WeightRingSpec("w_mlp_down", stages=3, tile_count=16,
                       nodes=("mlp_down",)),
    )


def main():
    test_config_state_defaults()
    test_handoff_states_config_derived()
    test_gdn_resident_states_conv_depth()
    test_gdn_wire_rates_from_config()
    test_gdn_wire_rates_sem_graph_rate_parity()
    test_attention_chunk_kv_pattern()
    test_dram_storage_skips_l1_budget()
    test_dram_storage_mlir_marker()
    test_27b_phase3_full_decode_emits()
    test_27b_phase3_handoff_emits()
    print("[ALL PASS] Phase 3 state semantics OK")


if __name__ == "__main__":
    main()
