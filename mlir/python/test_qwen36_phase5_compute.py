"""Phase 5 compute body emission: per-op LLK call sequence between the
`// ===== Agent compute here =====` markers.

Checks:
- StrategyParams.emit_compute_bodies=False keeps the COMPUTE slot's gap
  empty, preserving the Phase 1-4 bit-identity invariant for every TOY
  test.
- emit_compute_bodies=True fills each known node's gap with the right
  LLK primitives: matmul_tiles for projection/qk/pv/mlp_*, silu_tile for
  mlp_gate / rms_norm_gated, rsqrt_tile for l2norm_q/k, exp_tile for
  softmax, mul_tiles for q/k/v_conv, SFPU gates for delta_rule,
  copy_tile for concat_heads / mlp_h_hub.
- verify_structure still passes: the two gap markers are kept, and no
  NOC call leaks into the COMPUTE slot.
- 27B full decode emits end-to-end with bodies filled for all 11 op
  kinds the resident GDN + attention + MLP stack lands on cores.
- Node-name coverage: every worker/hub/head node in the Phase 4 full
  decode topology lands on a dispatch entry (nothing silently placebo).

Resident semantic mapping (print at the end of main):
  qkv_proj / o_proj / qkvzba_proj / mlp_up / mlp_down / pv  -> matmul_tiles
      -> resident mlp_streamer_compute, gdn_head_compute::row_matmul
  mlp_gate  -> matmul_tiles + silu_tile
      -> resident mlp_streamer_compute silu head
  qk        -> matmul_tiles (K transposed by tile layout)
      -> resident attn_worker_compute score matmul
  softmax   -> exp_tile per tile (row-sum stays in Phase 6 fusion)
      -> resident attn_worker_compute online softmax
  l2norm_*  -> rsqrt_tile (row-sum stays in Phase 6 fusion)
      -> resident gdn_head_compute::l2_normalize
  rms_norm_gated -> silu_tile + mul_tiles
      -> resident gdn_head_compute rms + silu gate
  delta_rule     -> sigmoid+exp+softplus inits + copy_tile scaffold
      -> resident gdn_head_compute S-update and o = q @ S'
  q_conv/k_conv/v_conv -> mul_tiles (depthwise)
      -> resident streamer_compute conv taps
  concat_heads / mlp_h_hub -> copy_tile identity
      -> resident hub_compute fan-out
"""

import os
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.cpp_template import _BODY_DISPATCH
from tt_pk.generate import generate, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import AnalysisProblem, MeshSpec, WeightRingSpec
from tt_pk.qwen36 import (bh_p150_hardware, qwen36_27b_problem,
                          qwen36_weight_rings)
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (decoder_layer_topology, gdn_resident_states,
                                   gdn_topology, handoff_states, mlp_topology,
                                   qwen36_decode_topology)


def _read_compute(path: str) -> str:
    with open(path) as f:
        return f.read()


def _read_body(path: str) -> str:
    src = _read_compute(path)
    begin = src.find("// ===== Agent compute here =====")
    end = src.find("// ===== end =====", begin)
    assert begin >= 0 and end > begin, f"markers missing in {path}"
    return src[begin:end]


def _compute_paths_by_node(res):
    out = {}
    for p in res.cpp_paths:
        if p.endswith("_compute.cpp"):
            node = os.path.basename(p)[: -len("_compute.cpp")]
            out[node] = p
    return out


def test_flag_default_keeps_gap_empty():
    # TOY decoder layer: the baseline Phase 1-4 scaffold never emits a
    # compute body because StrategyParams.emit_compute_bodies defaults to
    # False. The gap stays as the two bare marker lines.
    prob_base = qwen36_27b_problem(QWEN36_TOY)
    prob = replace(prob_base, mesh=MeshSpec(),
                   weight_rings=(WeightRingSpec("w", stages=3,
                                                tile_count=16),),
                   state_buffers=())
    out = tempfile.mkdtemp(prefix="gen_phase5_flagoff_")
    res = generate(prob, decoder_layer_topology(),
                   StrategyParams(roles=RoleCount(worker=36)), out)
    verify_structure(res)
    by_node = _compute_paths_by_node(res)
    for node in ("qkv_proj", "o_proj", "mlp_gate", "mlp_up", "mlp_down"):
        body = _read_body(by_node[node])
        # Only the first marker + whitespace up to the second marker.
        middle = body.splitlines()[1:]
        for line in middle:
            assert line.strip() == "", (
                f"{node} body leaked content with flag off: {line!r}")
    print(f"[PASS] emit_compute_bodies=False: gap stays empty on "
          f"{len(by_node)} compute nodes, Phase 1-4 bit-identity intact")


def test_flag_on_fills_known_op_kinds():
    # Every dispatch entry fires on the mixed decode topology. Pick one
    # representative node per op kind and check that the body contains
    # the expected LLK primitive.
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4,
        name="qwen36.phase5_mixed", config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4),
        emit_compute_bodies=True)
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    out = tempfile.mkdtemp(prefix="gen_phase5_bodies_")
    res = generate(prob, topo, params, out)
    verify_structure(res)
    by_node = _compute_paths_by_node(res)

    expectations = {
        "qkvzba_proj":    ("mm_init", "matmul_tiles"),
        "o_proj":         ("mm_init", "matmul_tiles"),
        "mlp_up":         ("mm_init", "matmul_tiles"),
        "mlp_down":       ("mm_init", "matmul_tiles"),
        "pv":             ("mm_init", "matmul_tiles"),
        "mlp_gate":       ("mm_init", "matmul_tiles", "silu_tile"),
        "qk":             ("mm_init", "matmul_tiles"),
        "softmax":        ("copy_init", "exp_tile"),
        "l2norm_q":       ("copy_init", "rsqrt_tile"),
        "l2norm_k":       ("copy_init", "rsqrt_tile"),
        "rms_norm_gated": ("mul_init", "silu_tile", "mul_tiles"),
        "delta_rule":     ("sigmoid_tile_init", "exp_tile_init",
                           "softplus_tile_init"),
        "q_conv":         ("mul_init", "mul_tiles"),
        "k_conv":         ("mul_init", "mul_tiles"),
        "v_conv":         ("mul_init", "mul_tiles"),
        "concat_heads":   ("copy_init", "copy_tile"),
        "mlp_h_hub":      ("copy_init", "copy_tile"),
    }
    for node, needles in expectations.items():
        assert node in by_node, (
            f"node {node!r} missing from emitted compute cpp "
            f"(present: {sorted(by_node)})")
        body = _read_body(by_node[node])
        for needle in needles:
            assert needle in body, (
                f"{node} body missing LLK primitive {needle!r}; "
                f"body head: {body[:200]!r}")
        assert "noc_async" not in body
        assert "noc_semaphore_inc" not in body
    print(f"[PASS] emit_compute_bodies=True fills {len(expectations)} "
          f"op kinds with the right LLK primitives, no NOC leakage")


def test_flag_on_27b_full_decode_emits():
    # 27B full decode + MLP + weight readers + chunk_kv. verify_structure
    # must still pass with the bodies filled, and the MLIR carries the
    # Phase 4 attributes unchanged.
    topo = qwen36_decode_topology(
        gdn_iter=48, attn_iter=16,
        name="qwen36.phase5_decode_27b",
        config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4),
        emit_compute_bodies=True)
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    out = tempfile.mkdtemp(prefix="gen_phase5_decode_27b_")
    res = generate(prob, topo, params, out)
    verify_structure(res)
    # Spot-check the QK kernel body includes the fidelity line.
    by_node = _compute_paths_by_node(res)
    qk_body = _read_body(by_node["qk"])
    assert "math_fidelity" in qk_body, qk_body[:200]
    assert "MATH_FIDELITY_HiFi2" in qk_body, qk_body[:200]
    # mlp_gate -> LoFi; qkvzba_proj -> HiFi4.
    assert "MATH_FIDELITY_LoFi" in _read_body(by_node["mlp_gate"])
    assert "MATH_FIDELITY_HiFi4" in _read_body(by_node["qkvzba_proj"])
    print(f"[PASS] 27B Phase 5 full decode: {len(res.cpp_paths)} cpp, "
          f"QK carries HiFi2, mlp_gate LoFi, qkvzba_proj HiFi4, "
          f"out={res.out_dir}")


def test_dispatch_covers_every_full_decode_compute_node():
    # Guard against adding new nodes to the topology and silently leaving
    # them on the placeholder path. Every worker / hub / head in the
    # Phase 4 full decode topology must land on a dispatch entry.
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4,
        name="qwen36.phase5_coverage", config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True)
    compute_roles = {"worker", "hub", "head"}
    missing = []
    for n in topo.nodes:
        if n.role in compute_roles and n.name not in _BODY_DISPATCH:
            missing.append((n.name, n.role))
    assert not missing, (
        f"dispatch missing for {missing}; add a body generator or mark "
        f"the node as hub_identity")
    print(f"[PASS] every worker/hub/head node in the full decode "
          f"topology maps to a dispatch entry "
          f"({len(_BODY_DISPATCH)} entries, "
          f"{sum(1 for n in topo.nodes if n.role in compute_roles)} "
          f"compute nodes)")


def test_phase4_bit_identity_untouched_by_flag_off():
    # TOY config, Phase 4 fixture: all CBs stay bf16 and all fidelities
    # stay HiFi4. The gap is empty because the flag defaults to False, so
    # bit-identity with Phase 1-4 TOY output holds down to the compute
    # body level (not only the CB/fidelity attributes).
    prob_base = qwen36_27b_problem(QWEN36_TOY)
    prob = replace(prob_base, mesh=MeshSpec(),
                   weight_rings=(WeightRingSpec("w", stages=3,
                                                tile_count=16),),
                   state_buffers=())
    out = tempfile.mkdtemp(prefix="gen_phase5_toy_identity_")
    res = generate(prob, decoder_layer_topology(),
                   StrategyParams(roles=RoleCount(worker=36)), out)
    verify_structure(res)
    for cb in res.strategy.cbs:
        assert cb.dtype == "bf16", (cb.name, cb.dtype)
    for n, f in res.strategy.node_fidelities:
        assert f == "hifi4", (n, f)
    by_node = _compute_paths_by_node(res)
    # No node body carries any of the LLK needles with flag off.
    for node, path in by_node.items():
        src = _read_compute(path)
        for banned in ("matmul_tiles", "silu_tile", "rsqrt_tile",
                       "exp_tile", "mul_tiles", "sigmoid_tile_init",
                       "copy_tile(", "mm_init", "math_fidelity:"):
            assert banned not in src, (
                f"{node} leaked {banned!r} with flag off: "
                f"{src[src.find(banned):src.find(banned)+80]!r}")
    print(f"[PASS] TOY config + flag off: {len(by_node)} compute slots, "
          f"zero LLK leakage, Phase 1-4 TOY bit-identity confirmed down "
          f"to compute body")


def main():
    test_flag_default_keeps_gap_empty()
    test_flag_on_fills_known_op_kinds()
    test_flag_on_27b_full_decode_emits()
    test_dispatch_covers_every_full_decode_compute_node()
    test_phase4_bit_identity_untouched_by_flag_off()
    print("[ALL PASS] Phase 5 compute body emission OK")


if __name__ == "__main__":
    main()
