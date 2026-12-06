"""Phase 6 compute body completion: Phase 5 scaffold finishes that the
compute kernels need before the agent runner starts iterating on device
numerics.

Checks:
- qk: matmul_init / mm_init now carries the transpose-K flag so the LLK
  reads K in column order and matmul_tiles computes Q @ K^T, matching
  resident attn_compute_common.hpp scores().
- mlp_down: body emits an elementwise gate*up mul (mul_tiles) before the
  matmul_tiles contraction with w_mlp_down. One body per worker; the
  elementwise pass precedes the contraction pass.
- delta_rule: body carries sigmoid_tile + softplus_tile + exp_tile for
  the beta/decay gates plus a matmul_tiles contraction over q_n/k_n for
  the readout. Still a Phase 6 scaffold where helper CB infrastructure
  lands in Phase 6b, but the gate math is no longer a bare copy.
- Weight rings: qwen36_weight_rings produces one ring per GDN reader
  stream (w_q_conv / w_k_conv / w_v_conv / w_a / w_b / w_z), and does
  NOT emit the old w_conv_q / w_conv_k / w_conv_v / w_log / w_rms names.
- bit-identity: TOY + emit_compute_bodies=False still keeps the gap
  empty on every compute slot; Phase 1-4 TOY output stays unchanged.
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
from tt_pk.problem import MeshSpec, WeightRingSpec
from tt_pk.qwen36 import qwen36_27b_problem, qwen36_weight_rings
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (decoder_layer_topology, gdn_resident_states,
                                   handoff_states, qwen36_decode_topology)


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


def _generate_27b_flag_on(outdir_prefix: str):
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4,
        name="qwen36.phase6_mixed", config=QWEN36_27B,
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
    out = tempfile.mkdtemp(prefix=outdir_prefix)
    res = generate(prob, topo, params, out)
    verify_structure(res)
    return res


def test_qk_uses_mm_init_with_transpose_k():
    res = _generate_27b_flag_on("gen_phase6_qk_")
    by_node = _compute_paths_by_node(res)
    qk_body = _read_body(by_node["qk"])
    # mm_init(cb_q, cb_k, cb_s, 1) carries the transpose-K flag. The old
    # Phase 5 form mm_init(cb_q, cb_k, cb_s) sits without the flag and
    # computes Q @ K instead of Q @ K^T.
    assert "mm_init(cb_attn_q, cb_attn_k, cb_attn_s, 1)" in qk_body, (
        f"qk mm_init missing the transpose-K flag; body head:\n"
        f"{qk_body[:400]!r}")
    assert "matmul_tiles(cb_attn_q, cb_attn_k" in qk_body, qk_body[:400]
    print("[PASS] qk mm_init carries transpose-K flag")


def test_mlp_down_fuses_gate_up_mul_before_matmul():
    res = _generate_27b_flag_on("gen_phase6_mlp_down_")
    by_node = _compute_paths_by_node(res)
    body = _read_body(by_node["mlp_down"])
    # Elementwise mul_tiles on (mlp_gate_out, mlp_up_out) must precede the
    # matmul_tiles against w_mlp_down. The strict ordering guarantees the
    # DST-side act = gate * up lands before the contraction consumes it.
    mul_idx = body.find("mul_tiles(cb_mlp_gate_out, cb_mlp_up_out")
    mm_idx = body.find("matmul_tiles(cb_mlp_gate_out, cb_w_mlp_down")
    assert mul_idx >= 0, f"mlp_down missing gate*up mul_tiles; body:\n{body}"
    assert mm_idx > mul_idx, (
        f"mlp_down mul_tiles must precede matmul_tiles; "
        f"mul_idx={mul_idx} mm_idx={mm_idx} body:\n{body}")
    assert "mul_init(cb_mlp_gate_out, cb_mlp_up_out)" in body, body
    print("[PASS] mlp_down: gate*up mul precedes matmul with w_mlp_down")


def test_delta_rule_emits_full_gate_sequence_and_readout():
    res = _generate_27b_flag_on("gen_phase6_delta_")
    by_node = _compute_paths_by_node(res)
    body = _read_body(by_node["delta_rule"])
    # beta  = sigmoid(b): consumes beta_pre.
    assert "sigmoid_tile(0)" in body, body
    assert "copy_tile(cb_beta_pre, 0, 0)" in body, body
    # decay stub: softplus then exp on a_pre.
    assert "softplus_tile(0)" in body, body
    assert "exp_tile(0)" in body, body
    assert "copy_tile(cb_a_pre, 0, 0)" in body, body
    # Readout contraction over q_n/k_n writes rate_out tiles to o.
    assert "mm_init(cb_q_n, cb_k_n, cb_o)" in body, body
    assert "matmul_tiles(cb_q_n, cb_k_n" in body, body
    assert "pack_tile(0, cb_o," in body, body
    # No bare copy_tile from q_n (Phase 5 scaffold leftover).
    assert "copy_tile(cb_q_n," not in body, body
    print("[PASS] delta_rule emits sigmoid+softplus+exp gates and q_n @ k_n "
          "readout")


def test_weight_rings_match_gdn_reader_streams():
    rings = qwen36_weight_rings(QWEN36_27B)
    names = {r.name for r in rings}
    # Rings that the GDN streamer readers push must own entries. The old
    # names (w_conv_q / w_conv_k / w_conv_v / w_log / w_rms) are dropped
    # so _split_weight_act never silently demotes a conv/gate weight edge
    # to an activation.
    required = {"w_q_conv", "w_k_conv", "w_v_conv", "w_a", "w_b", "w_z"}
    missing = required - names
    assert not missing, (
        f"qwen36_weight_rings is missing {sorted(missing)} rings; got "
        f"{sorted(names)}")
    banned = {"w_conv_q", "w_conv_k", "w_conv_v", "w_log", "w_rms"}
    leaked = names & banned
    assert not leaked, (
        f"qwen36_weight_rings still exposes the old names {sorted(leaked)}; "
        f"rename them to the GDN reader stream names")
    print(f"[PASS] weight ring names mirror GDN reader streams: "
          f"{sorted(required)}")


def test_depthwise_conv_identifies_weight_by_name():
    res = _generate_27b_flag_on("gen_phase6_conv_")
    by_node = _compute_paths_by_node(res)
    # q_conv/k_conv/v_conv should operate with (x, w_<name>_conv) so the
    # emit uses the weight ring's name in the mul_init / mul_tiles call.
    for node, weight in (("q_conv", "w_q_conv"),
                         ("k_conv", "w_k_conv"),
                         ("v_conv", "w_v_conv")):
        body = _read_body(by_node[node])
        assert f"mul_init(cb_{node[0]}_c, cb_{weight})" in body or \
               f"mul_init(cb_{node[0]}, cb_{weight})" in body, (
            f"{node} body expected mul_init with {weight!r} as operand B; "
            f"body:\n{body}")
    print("[PASS] depthwise_conv bodies identify the weight edge by name")


def test_toy_flag_off_bit_identity_untouched():
    # Phase 1-4 TOY bit-identity: emit_compute_bodies=False still keeps
    # the compute gap empty for every slot on the TOY decoder layer.
    prob_base = qwen36_27b_problem(QWEN36_TOY)
    prob = replace(prob_base, mesh=MeshSpec(),
                   weight_rings=(WeightRingSpec("w", stages=3,
                                                tile_count=16),),
                   state_buffers=())
    out = tempfile.mkdtemp(prefix="gen_phase6_toy_")
    res = generate(prob, decoder_layer_topology(),
                   StrategyParams(roles=RoleCount(worker=36)), out)
    verify_structure(res)
    by_node = _compute_paths_by_node(res)
    banned = ("matmul_tiles", "silu_tile", "rsqrt_tile",
              "exp_tile", "mul_tiles", "sigmoid_tile_init",
              "softplus_tile_init", "copy_tile(")
    for node, path in by_node.items():
        src = _read_compute(path)
        for needle in banned:
            assert needle not in src, (
                f"{node} leaked {needle!r} with flag off: "
                f"{src[src.find(needle):src.find(needle)+80]!r}")
    print(f"[PASS] TOY + flag off: {len(by_node)} compute slots, "
          f"Phase 1-4 bit-identity intact")


def main():
    test_qk_uses_mm_init_with_transpose_k()
    test_mlp_down_fuses_gate_up_mul_before_matmul()
    test_delta_rule_emits_full_gate_sequence_and_readout()
    test_weight_rings_match_gdn_reader_streams()
    test_depthwise_conv_identifies_weight_by_name()
    test_toy_flag_off_bit_identity_untouched()
    print("[ALL PASS] Phase 6 compute body completion OK")


if __name__ == "__main__":
    main()
