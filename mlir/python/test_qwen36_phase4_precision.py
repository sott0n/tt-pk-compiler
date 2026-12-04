"""Phase 4 precision: per-weight dtype policy, dtype-aware L1 budget,
math_fidelity selection, 27B full decode emit.

Checks:
- Qwen36Config.dtype_for picks the resident-aligned dtype per ring and
  falls back to bf16 for unlisted names; TOY stays empty so bit-identity
  with Phase 1-3 output holds.
- codegen_types canonical_dtype / tile_bytes / math_fidelity_for map
  the TTNN spellings (bfp8_b / bfp4_b / fp32) to tt-mlir canonicals
  and the resident fidelity table.
- strategy.compute_strategy sizes weight-stream CBs by the ring dtype,
  threads the dtype through CBLayout, and _check_l1_budget bills bfp8_b
  / bfp4_b at the matching per-tile bytes.
- strategy.node_fidelities picks the lowest-precision ring per node and
  the MLIR artifact carries it under tt_pk.node_fidelities.
- qwen36_weight_rings builds a resident-aligned WeightRingSpec tuple and
  a 27B full decode emits end-to-end with bfp8_b / bfp4_b weights.
"""

import os
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.codegen_types import (TILE_BYTES_BY_DTYPE, canonical_dtype,
                                 math_fidelity_for, tile_bytes)
from tt_pk.generate import generate, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import (AnalysisProblem, HardwareSpec, MeshSpec,
                           StateBufferSpec, WeightRingSpec)
from tt_pk.qwen36 import (bh_p150_hardware, qwen36_27b_problem,
                          qwen36_weight_rings)
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (gdn_resident_states, handoff_states,
                                   qwen36_decode_topology)
from tt_pk.strategy import StrategyError, compute_strategy


def test_canonical_dtype_aliases():
    assert canonical_dtype("bf16") == "bf16"
    assert canonical_dtype("bfloat16") == "bf16"
    assert canonical_dtype("bfp8_b") == "bfp_bf8"
    assert canonical_dtype("bfloat8_b") == "bfp_bf8"
    assert canonical_dtype("bfp_bf8") == "bfp_bf8"
    assert canonical_dtype("bfp4_b") == "bfp_bf4"
    assert canonical_dtype("bfp_bf4") == "bfp_bf4"
    assert canonical_dtype("fp32") == "f32"
    assert canonical_dtype("float32") == "f32"
    assert canonical_dtype("f32") == "f32"
    try:
        canonical_dtype("fp13")
    except ValueError as e:
        assert "fp13" in str(e)
    else:
        raise AssertionError("expected ValueError for unknown dtype")
    print("[PASS] canonical_dtype maps TTNN + tt-mlir spellings, "
          "rejects unknowns")


def test_tile_bytes_per_dtype():
    assert tile_bytes("bf16") == 2048
    assert tile_bytes("bfloat16") == 2048
    assert tile_bytes("bfp8_b") == 1088
    assert tile_bytes("bfp4_b") == 576
    assert tile_bytes("fp32") == 4096
    for canon, want in TILE_BYTES_BY_DTYPE.items():
        assert tile_bytes(canon) == want
    print("[PASS] tile_bytes matches tt-mlir getTileSizeBytes across "
          f"{len(TILE_BYTES_BY_DTYPE)} dtypes")


def test_math_fidelity_policy():
    assert math_fidelity_for("bf16") == "hifi4"
    assert math_fidelity_for("bf16", "bf16") == "hifi4"
    assert math_fidelity_for("bfp8_b") == "hifi2"
    assert math_fidelity_for("bfp_bf8") == "hifi2"
    assert math_fidelity_for("bfp4_b") == "lofi"
    assert math_fidelity_for("bfp_bf4") == "lofi"
    assert math_fidelity_for("bf16", "bfp8_b") == "hifi2"
    assert math_fidelity_for("bfp8_b", "bfp4_b") == "lofi"
    print("[PASS] math_fidelity_for matches resident: bf16=HiFi4, "
          "bfp8=HiFi2, bfp4=LoFi")


def test_config_dtype_policy():
    for name in ("attn_w_qkv", "attn_w_o", "w_o", "w_mlp_down"):
        assert QWEN36_27B.dtype_for(name) == "bfp8_b", name
    for name in ("w_mlp_gate", "w_mlp_up"):
        assert QWEN36_27B.dtype_for(name) == "bfp4_b", name
    for name in ("w_qkvzba", "w_conv_q", "w_log", "unlisted_weight"):
        assert QWEN36_27B.dtype_for(name) == "bf16", name
    # TOY stays empty so Phase 1-3 bit-identity holds.
    for name in ("attn_w_qkv", "w_mlp_gate", "anything"):
        assert QWEN36_TOY.dtype_for(name) == "bf16", name
    assert QWEN36_TOY.weight_dtypes == ()
    print("[PASS] Qwen36Config.dtype_for picks resident 27B policy, "
          "TOY stays all-bf16 for bit-identity")


def test_cb_dtype_threaded_through_strategy():
    topo = qwen36_decode_topology(gdn_iter=2, attn_iter=2,
                                  name="qwen36.phase4_cb_dtype",
                                  config=QWEN36_27B,
                                  include_weight_readers=True,
                                  include_mlp=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    strat = compute_strategy(prob, topo, params)
    cb_by_name = {c.name: c for c in strat.cbs}
    # Weight streams CBs carry the ring dtype (canonicalised to tt-mlir).
    assert cb_by_name["attn_w_qkv"].dtype == "bfp_bf8"
    assert cb_by_name["attn_w_qkv"].page_size == 1088
    assert cb_by_name["w_mlp_gate"].dtype == "bfp_bf4"
    assert cb_by_name["w_mlp_gate"].page_size == 576
    assert cb_by_name["w_mlp_down"].dtype == "bfp_bf8"
    # Activation streams stay bf16 as Phase 1-3.
    assert cb_by_name["attn_q"].dtype == "bf16"
    assert cb_by_name["attn_q"].page_size == 2048
    print("[PASS] CBLayout dtype threaded from WeightRingSpec: "
          f"{sum(1 for c in strat.cbs if c.dtype != 'bf16')} non-bf16 "
          "weight CBs, activations stay bf16")


def test_l1_budget_dtype_aware_bfp8_savings():
    # A worker whose single weight ring is 800 tiles overflows at bf16
    # (800 * 2048 = 1,638,400 > 1,572,864) but fits at bfp8_b
    # (800 * 1088 = 870,400). The budget check must size by dtype and
    # pass the bfp8_b case without raising.
    big_bf16 = WeightRingSpec("big_w", stages=3, tile_count=800,
                              dtype="bf16", nodes=("qkvzba_proj",))
    big_bfp8 = WeightRingSpec("big_w", stages=3, tile_count=800,
                              dtype="bfp8_b", nodes=("qkvzba_proj",))
    topo = qwen36_decode_topology(gdn_iter=2, attn_iter=2,
                                  name="qwen36.phase4_budget",
                                  config=QWEN36_27B)
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    base = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec())
    overflow = replace(base, weight_rings=(big_bf16,),
                       state_buffers=())
    try:
        compute_strategy(overflow, topo, params)
    except StrategyError as e:
        assert "L1 over budget" in str(e)
    else:
        raise AssertionError("expected L1 over budget at bf16 800 tiles")
    fits = replace(base, weight_rings=(big_bfp8,), state_buffers=())
    compute_strategy(fits, topo, params)
    print("[PASS] L1 budget dtype-aware: 800 tiles overflow at bf16, "
          "fit at bfp8_b (savings: 768 KiB per ring)")


def test_l1_budget_fp32_state_overflow():
    # A per-core fp32 recurrent slot of 400 tiles (400 * 4096 = 1,600,000
    # bytes) overflows the 1.5 MiB budget on its own. Before Phase 4 the
    # check used a hardcoded bf16 tile byte count and would have passed
    # this silently (400 * 2048 = 819,200).
    topo = qwen36_decode_topology(gdn_iter=2, attn_iter=2,
                                  name="qwen36.phase4_fp32_state",
                                  config=QWEN36_27B)
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    big_fp32 = StateBufferSpec("s_recurrent", tile_count=400,
                               dtype="fp32", nodes=("delta_rule",),
                               storage="l1")
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=(), state_buffers=(big_fp32,))
    try:
        compute_strategy(prob, topo, params)
    except StrategyError as e:
        assert "L1 over budget" in str(e)
    else:
        raise AssertionError(
            "expected L1 over budget for 400 fp32 tiles (1,600,000 bytes)")
    print("[PASS] L1 budget bills fp32 at 4096 B/tile: 400 tiles "
          "overflow (bf16 accounting would have passed silently)")


def test_node_fidelities_derived_from_rings():
    topo = qwen36_decode_topology(gdn_iter=2, attn_iter=2,
                                  name="qwen36.phase4_fidelity",
                                  config=QWEN36_27B,
                                  include_weight_readers=True,
                                  include_mlp=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    strat = compute_strategy(prob, topo, params)
    fid = dict(strat.node_fidelities)
    # qk consumes attn_w_qkv (bfp8_b) -> HiFi2.
    assert fid["qk"] == "hifi2", fid.get("qk")
    # concat_heads consumes attn_w_o (bfp8_b) -> HiFi2.
    assert fid["concat_heads"] == "hifi2", fid.get("concat_heads")
    # mlp_gate consumes w_mlp_gate (bfp4_b) -> LoFi.
    assert fid["mlp_gate"] == "lofi", fid.get("mlp_gate")
    assert fid["mlp_up"] == "lofi", fid.get("mlp_up")
    # mlp_down consumes w_mlp_down (bfp8_b) -> HiFi2.
    assert fid["mlp_down"] == "hifi2", fid.get("mlp_down")
    # qkvzba_proj consumes w_qkvzba (default bf16) -> HiFi4.
    assert fid["qkvzba_proj"] == "hifi4", fid.get("qkvzba_proj")
    # Nodes with no weight ring stay HiFi4.
    assert fid["softmax"] == "hifi4", fid.get("softmax")
    print("[PASS] node_fidelities: qk/concat_heads/mlp_down=HiFi2, "
          "mlp_gate/mlp_up=LoFi, qkvzba_proj/softmax=HiFi4")


def test_27b_full_decode_emits_with_precision():
    topo = qwen36_decode_topology(
        gdn_iter=48, attn_iter=16,
        name="qwen36.decode_27b_phase4",
        config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4))
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    out = tempfile.mkdtemp(prefix="gen_phase4_decode_27b_")
    res = generate(prob, topo, params, out)
    verify_structure(res)
    with open(res.mlir_path) as f:
        mlir = f.read()
    # Weight rings carry the dtype attribute (serialised format).
    assert 'name = "attn_w_qkv", stages = 3' in mlir
    assert 'name = "attn_w_qkv"' in mlir and 'dtype = "bfp8_b"' in mlir
    assert 'name = "w_mlp_gate"' in mlir and 'dtype = "bfp4_b"' in mlir
    # Node fidelity attribute present and resident-aligned.
    assert 'tt_pk.node_fidelities' in mlir
    assert 'node = "qk", math = "hifi2"' in mlir
    assert 'node = "mlp_gate", math = "lofi"' in mlir
    assert 'node = "qkvzba_proj", math = "hifi4"' in mlir
    # CB dtype for the bfp8 weight stream surfaces in the MLIR artifact.
    assert 'name = "attn_w_qkv", buffer_index' in mlir
    assert 'dtype = "bfp_bf8"' in mlir
    assert 'dtype = "bfp_bf4"' in mlir
    print(f"[PASS] 27B Phase 4 full decode: {len(res.cpp_paths)} cpp, "
          f"MLIR carries bfp8_b / bfp4_b weight rings + node_fidelities, "
          f"out={res.out_dir}")


def test_toy_bit_identity_preserved():
    # TOY config with the same Phase 3 fixtures must emit the same shape
    # and all-bf16 CBs. node_fidelities are added but every entry is
    # HiFi4 because weight_dtypes is empty.
    from tt_pk.qwen36_topology import gdn_topology, decoder_layer_topology
    prob_base = qwen36_27b_problem(QWEN36_TOY)
    prob = replace(prob_base, mesh=MeshSpec(),
                   weight_rings=(WeightRingSpec("w", stages=3,
                                                tile_count=16),),
                   state_buffers=())
    strat = compute_strategy(prob, decoder_layer_topology(),
                             StrategyParams(roles=RoleCount(worker=36)))
    for cb in strat.cbs:
        assert cb.dtype == "bf16", (cb.name, cb.dtype)
        assert cb.page_size == 2048
    for n, f in strat.node_fidelities:
        assert f == "hifi4", (n, f)
    print("[PASS] TOY config: all CBs bf16/2048, all node_fidelities "
          "HiFi4, Phase 1-3 bit-identity invariant holds")


def main():
    test_canonical_dtype_aliases()
    test_tile_bytes_per_dtype()
    test_math_fidelity_policy()
    test_config_dtype_policy()
    test_cb_dtype_threaded_through_strategy()
    test_l1_budget_dtype_aware_bfp8_savings()
    test_l1_budget_fp32_state_overflow()
    test_node_fidelities_derived_from_rings()
    test_27b_full_decode_emits_with_precision()
    test_toy_bit_identity_preserved()
    print("[ALL PASS] Phase 4 precision OK")


if __name__ == "__main__":
    main()
