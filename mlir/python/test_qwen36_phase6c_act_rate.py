"""Phase 6c activation-side rate wiring: matmul k-loops carry the real
projection width once wire_act_rates=True threads x_norm / mlp_h /
mlp_gate_out / mlp_up_out / o_norm through Topology, Strategy, and the
cpp_template matmul bodies.

Checks:
- 27B + wire_rates=True + wire_act_rates=True + include_mlp=True +
  emit_compute_bodies=True: qkvzba_proj / mlp_gate / mlp_up matmul
  k-loops run hidden/TILE = 160 iterations, mlp_down runs
  intermediate/TILE = 544, o_proj runs NV*DV/TILE = 192. Activation
  CBs are capped via cb_sizes so strategy clears L1 budget; the agent
  owns the dtype / burst split that makes the scaffold run.
- TOY + wire_act_rates=True: matmul k-loops carry the config-matched
  activation widths (hidden/TILE=128, intermediate/TILE=344,
  NV*DV/TILE=192).
- gdn / mlp sem graphs: every edge rate-symmetric with the activation
  rates threaded in, and the strategy exposes the expected tile_rate
  on x_norm, o_norm, mlp_h, mlp_gate_out.
- Default path (wire_act_rates=False): existing wire_rates=True
  Phase 5-shape tile_rates unchanged (no x_norm/o_norm leakage).
"""

import os
import re
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import MeshSpec, WeightRingSpec
from tt_pk.qwen36 import qwen36_27b_problem, qwen36_weight_rings
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (TILE, gdn_resident_states, gdn_topology,
                                   handoff_states, mlp_topology,
                                   qwen36_decode_topology)
from tt_pk.strategy import compute_strategy


# Match a `for (uint32_t k = 0; k < N; k++)` header followed anywhere in
# its body by the next matmul_tiles call. Phase 6d splits burst-split
# activations into a top per-k wait and a nested matmul, so the matmul
# no longer sits on the line right after the k-loop open brace.
_K_LOOP_RE = re.compile(
    r"for \(uint32_t k = 0; k < (\d+); k\+\+\) \{[\s\S]*?"
    r"matmul_tiles\(cb_(\w+), cb_(\w+),")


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


def _act_cb_overrides(config):
    # Keep activation CBs small (2 tiles) so L1 stays in budget when the
    # per-iter burst grows to hidden/TILE, intermediate/TILE, or
    # NV*DV/TILE. The matmul k-loop size in the emitted body comes from
    # the edge tile_rate, not the CB depth; this override is purely a
    # strategy budget concession. The agent swaps in burst splitting /
    # narrower dtypes when the scaffold moves to real device runs.
    _ = config
    return (
        ("x_norm", 2),
        ("mlp_h", 2),
        ("mlp_h_gate", 2),
        ("mlp_h_up", 2),
        ("mlp_gate_out", 2),
        ("mlp_up_out", 2),
        ("o_norm", 2),
        ("mlp_out", 2),
        ("gdn_out", 2),
    )


def _generate_decode(config, outdir_prefix):
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4,
        name="qwen36.phase6c_mixed", config=config,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True, wire_act_rates=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4),
        emit_compute_bodies=True,
        cb_sizes=_act_cb_overrides(config))
    rings = qwen36_weight_rings(config)
    prob = replace(qwen36_27b_problem(config), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(config)
                                  + gdn_resident_states(config)))
    out = tempfile.mkdtemp(prefix=outdir_prefix)
    res = generate(prob, topo, params, out)
    verify_structure(res)
    return res


def _first_matmul_k(body: str, act_stream: str, wt_stream: str) -> int:
    for m in _K_LOOP_RE.finditer(body):
        k_val, act, wt = m.group(1), m.group(2), m.group(3)
        if act == act_stream and wt == wt_stream:
            return int(k_val)
    raise AssertionError(
        f"no matmul_tiles({act_stream}, {wt_stream}) k-loop in body; "
        f"body head:\n{body[:400]}")


def _assert_k(res, node, act, wt, expected):
    by_node = _compute_paths_by_node(res)
    body = _read_body(by_node[node])
    k = _first_matmul_k(body, act, wt)
    assert k == expected, (
        f"{node}: matmul_tiles({act}, {wt}) k-loop = {k}, "
        f"expected {expected}")


def test_27b_matmul_k_loops_match_projection_widths():
    cfg = QWEN36_27B
    res = _generate_decode(cfg, "gen_phase6c_27b_")
    h_rate = cfg.hidden // TILE
    i_rate = cfg.intermediate // TILE
    o_norm_rate = cfg.gdn_num_v_heads * cfg.gdn_head_dim_v // TILE
    assert h_rate == 160, h_rate
    assert i_rate == 544, i_rate
    assert o_norm_rate == 192, o_norm_rate
    _assert_k(res, "qkvzba_proj", "x_norm", "w_qkvzba", h_rate)
    _assert_k(res, "mlp_gate", "mlp_h_gate", "w_mlp_gate", h_rate)
    _assert_k(res, "mlp_up", "mlp_h_up", "w_mlp_up", h_rate)
    _assert_k(res, "mlp_down", "mlp_gate_out", "w_mlp_down", i_rate)
    _assert_k(res, "o_proj", "o_norm", "w_o", o_norm_rate)
    print("[PASS] 27B: qkvzba_proj/mlp_gate/mlp_up k=160, mlp_down k=544, "
          "o_proj k=192")


def test_toy_matmul_k_loops_match_config_widths():
    cfg = QWEN36_TOY
    res = _generate_decode(cfg, "gen_phase6c_toy_")
    h_rate = cfg.hidden // TILE
    i_rate = cfg.intermediate // TILE
    o_norm_rate = cfg.gdn_num_v_heads * cfg.gdn_head_dim_v // TILE
    _assert_k(res, "qkvzba_proj", "x_norm", "w_qkvzba", h_rate)
    _assert_k(res, "mlp_gate", "mlp_h_gate", "w_mlp_gate", h_rate)
    _assert_k(res, "mlp_down", "mlp_gate_out", "w_mlp_down", i_rate)
    _assert_k(res, "o_proj", "o_norm", "w_o", o_norm_rate)
    print(f"[PASS] TOY: qkvzba_proj/mlp_gate k={h_rate}, mlp_down k={i_rate}, "
          f"o_proj k={o_norm_rate}")


def test_gdn_sem_graph_rate_parity_with_activation_rates():
    gdn_only_rings = tuple(
        w for w in qwen36_weight_rings(QWEN36_27B)
        if not w.name.startswith("attn_") and not w.name.startswith("w_mlp"))
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=gdn_only_rings,
                   state_buffers=gdn_resident_states(QWEN36_27B))
    topo = gdn_topology(
        config=QWEN36_27B, include_weight_readers=True,
        wire_rates=True, wire_act_rates=True)
    strat = compute_strategy(
        prob, topo,
        StrategyParams(
            roles=RoleCount(streamer=8, worker=36, tail=1),
            cb_sizes=_act_cb_overrides(QWEN36_27B)))
    for e in strat.sem_graph:
        assert e.tile_rate_in == e.tile_rate_out, (
            e.stream, e.src, e.dst, e.tile_rate_in, e.tile_rate_out)
    by_stream = {e.stream: e for e in strat.sem_graph}
    assert by_stream["x_norm"].tile_rate_in == QWEN36_27B.hidden // TILE
    assert by_stream["o_norm"].tile_rate_in == (
        QWEN36_27B.gdn_num_v_heads * QWEN36_27B.gdn_head_dim_v // TILE)
    print("[PASS] gdn wire_act_rates sem graph: all edges rate-symmetric, "
          "x_norm=160, o_norm=192 on the 27B config")


def test_mlp_sem_graph_rate_parity_with_activation_rates():
    topo = mlp_topology(config=QWEN36_27B, wire_act_rates=True)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=(
                       WeightRingSpec("w_mlp_gate", stages=3,
                                      tile_count=16, nodes=("mlp_gate",)),
                       WeightRingSpec("w_mlp_up", stages=3,
                                      tile_count=16, nodes=("mlp_up",)),
                       WeightRingSpec("w_mlp_down", stages=3,
                                      tile_count=16, nodes=("mlp_down",))),
                   state_buffers=())
    strat = compute_strategy(
        prob, topo,
        StrategyParams(
            roles=RoleCount(streamer=4, worker=4, hub=1, tail=1),
            cb_sizes=_act_cb_overrides(QWEN36_27B)))
    for e in strat.sem_graph:
        assert e.tile_rate_in == e.tile_rate_out, (
            e.stream, e.src, e.dst, e.tile_rate_in, e.tile_rate_out)
    by_stream = {e.stream: e for e in strat.sem_graph}
    h = QWEN36_27B.hidden // TILE
    i = QWEN36_27B.intermediate // TILE
    assert by_stream["mlp_h"].tile_rate_in == h
    assert by_stream["mlp_h_gate"].tile_rate_in == h
    assert by_stream["mlp_h_up"].tile_rate_in == h
    assert by_stream["mlp_gate_out"].tile_rate_in == i
    assert by_stream["mlp_up_out"].tile_rate_in == i
    print(f"[PASS] mlp wire_act_rates sem graph: mlp_h={h}, "
          f"mlp_gate_out={i}, all edges rate-symmetric")


def test_default_wire_rates_keeps_act_rates_off():
    # wire_rates=True on its own must not leak activation rates into
    # qkvzba_proj / rms_norm_gated / o_proj / mlp nodes. Keeps the
    # Phase 3-6 scaffold's L1 fit and tile_rate expectations unchanged.
    gdn = gdn_topology(config=QWEN36_27B, wire_rates=True)
    by_name = {n.name: n for n in gdn.nodes}
    assert "x_norm" not in dict(by_name["qkvzba_proj"].tile_rates)
    dv = QWEN36_27B.gdn_head_dim_v // TILE
    assert dict(by_name["rms_norm_gated"].tile_rates)["o_norm"] == dv
    assert dict(by_name["o_proj"].tile_rates)["o_norm"] == dv
    mlp = mlp_topology(config=QWEN36_27B)
    for node in mlp.nodes:
        assert node.tile_rates == (), (node.name, node.tile_rates)
    print("[PASS] wire_act_rates=False default leaves wire_rates "
          "head-only and mlp rates empty")


def main():
    test_27b_matmul_k_loops_match_projection_widths()
    test_toy_matmul_k_loops_match_config_widths()
    test_gdn_sem_graph_rate_parity_with_activation_rates()
    test_mlp_sem_graph_rate_parity_with_activation_rates()
    test_default_wire_rates_keeps_act_rates_off()
    print("[ALL PASS] Phase 6c activation-side rate wiring OK")


if __name__ == "__main__":
    main()
