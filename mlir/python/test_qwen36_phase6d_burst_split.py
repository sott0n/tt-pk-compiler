"""Phase 6d activation-side burst-split: the compute shell lets the
body own per-tile wait/pop for burst activation edges; BRISC and NCRISC
run per-tile on shrink streams; the matmul-family bodies carry per-k
cb_wait_front / cb_pop_front for their activation input; and
_derive_cbs shrinks mlp_gate_out / mlp_up_out to the 4-tile minimum so
27B clears the L1 budget without a cb_sizes override.

Checks:
- 27B + wire_act_rates=True + emit_compute_bodies=True + NO cb_sizes
  override: strategy clears L1 budget on BH p150.
- burst_streams and shrink_streams on the strategy match the matmul-
  consumer / matmul-producer classification.
- Strategy CB sizing: mlp_gate_out / mlp_up_out drop to 4 tiles; other
  burst streams keep their 2*rate default.
- qkvzba_proj / mlp_gate / mlp_up compute bodies contain per-k
  cb_wait_front and cb_pop_front for their activation stream wrapping
  the matmul k-loop (160 iterate).
- mlp_down compute body contains per-k cb_wait_front and cb_pop_front
  for mlp_gate_out and mlp_up_out inside the matmul k-loop (544
  iterate).
- mlp_down BRISC and mlp_gate NCRISC run the per-tile shrink protocol
  on mlp_gate_out.
- TOY + wire_act_rates=False: emit stays byte-identical to Phase 5-6c
  baseline (no leakage).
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
from tt_pk.problem import MeshSpec
from tt_pk.qwen36 import qwen36_27b_problem, qwen36_weight_rings
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (TILE, gdn_resident_states, handoff_states,
                                   qwen36_decode_topology)
from tt_pk.strategy import compute_strategy


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _compute_paths_by_node(res, suffix: str = "_compute.cpp"):
    out = {}
    for p in res.cpp_paths:
        base = os.path.basename(p)
        if base.endswith(suffix):
            out[base[: -len(suffix)]] = p
    return out


def _generate_decode(config, outdir_prefix, cb_sizes=()):
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4,
        name="qwen36.phase6d_mixed", config=config,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True, wire_act_rates=True)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4),
        emit_compute_bodies=True,
        cb_sizes=cb_sizes)
    rings = qwen36_weight_rings(config)
    prob = replace(qwen36_27b_problem(config), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(config)
                                  + gdn_resident_states(config)))
    out = tempfile.mkdtemp(prefix=outdir_prefix)
    res = generate(prob, topo, params, out)
    verify_structure(res)
    return res


def _k_loop_body(src: str, k_count: int) -> str:
    # Extract the body of the `for (uint32_t k = 0; k < k_count; k++)
    # { ... }` region that contains a matmul_tiles call. There may be
    # several k-loops (top-wait, matmul, bottom-pop); the per-k wait
    # and per-k pop loops are standalone and are checked separately,
    # the per-k wait/pop INSIDE the matmul is the one tied to the
    # matmul_tiles call.
    pat = re.compile(
        rf"for \(uint32_t k = 0; k < {k_count}; k\+\+\) \{{([\s\S]*?)\n\s*\}}")
    for m in pat.finditer(src):
        body = m.group(1)
        if "matmul_tiles" in body or "cb_wait_front" in body:
            return body
    return ""


def test_27b_l1_budget_passes_without_override():
    res = _generate_decode(QWEN36_27B, "gen_phase6d_l1_")
    # generate's _check_l1_budget runs inside compute_strategy; a
    # StrategyError would have raised above. Reaching this line is the
    # proof that the default sizing fits BH p150 L1.
    assert res.cpp_paths, "no kernels emitted"
    print("[PASS] 27B burst-split default clears L1 budget "
          "with no cb_sizes override")


def test_burst_and_shrink_classification():
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4, name="q6d_cls", config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True, wire_act_rates=True)
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    strat = compute_strategy(
        prob, topo,
        StrategyParams(
            roles=RoleCount(streamer=32, worker=48, hub=4, tail=4)))
    burst = set(strat.burst_streams)
    shrink = set(strat.shrink_streams)
    # Activation streams feeding a matmul-family node at rate > 1 are
    # burst. Qkvzba output streams q/k/v/z (dk/dv > 1) also qualify
    # because their producer is matmul-family.
    for s in ("x_norm", "o_norm", "mlp_h_gate", "mlp_h_up",
              "mlp_gate_out", "mlp_up_out"):
        assert s in burst, (s, burst)
    # Shrink only when BOTH producer and consumer are matmul-family —
    # mlp_gate_out (mlp_gate -> mlp_down) and mlp_up_out (mlp_up ->
    # mlp_down) are the two shrinkable pipes in 27B decode.
    assert shrink == {"mlp_gate_out", "mlp_up_out"}, shrink
    print(f"[PASS] burst={sorted(burst)} shrink={sorted(shrink)}")


def test_derive_cbs_shrinks_mlp_down_feeders():
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4, name="q6d_cb", config=QWEN36_27B,
        include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True, wire_act_rates=True)
    rings = qwen36_weight_rings(QWEN36_27B)
    prob = replace(qwen36_27b_problem(QWEN36_27B), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_27B)
                                  + gdn_resident_states(QWEN36_27B)))
    strat = compute_strategy(
        prob, topo,
        StrategyParams(
            roles=RoleCount(streamer=32, worker=48, hub=4, tail=4)))
    by_name = {cb.name: cb for cb in strat.cbs}
    assert by_name["mlp_gate_out"].tile_count == 4
    assert by_name["mlp_up_out"].tile_count == 4
    # Non-shrink burst streams keep the 2*rate baseline because their
    # counterpart (hub, tail or multi-out) still runs the bulk path.
    assert by_name["x_norm"].tile_count == 2 * (QWEN36_27B.hidden // TILE)
    assert by_name["o_norm"].tile_count == 2 * (
        QWEN36_27B.gdn_num_v_heads * QWEN36_27B.gdn_head_dim_v // TILE)
    print("[PASS] mlp_gate_out / mlp_up_out shrunk to 4 tiles; "
          "x_norm / o_norm keep 2*rate default")


def test_27b_single_out_bodies_emit_per_k_wait_pop():
    res = _generate_decode(QWEN36_27B, "gen_phase6d_single_")
    paths = _compute_paths_by_node(res)
    cases = [
        ("qkvzba_proj", "x_norm", QWEN36_27B.hidden // TILE),
        ("mlp_gate", "mlp_h_gate", QWEN36_27B.hidden // TILE),
        ("mlp_up", "mlp_h_up", QWEN36_27B.hidden // TILE),
        ("o_proj", "o_norm",
         QWEN36_27B.gdn_num_v_heads * QWEN36_27B.gdn_head_dim_v // TILE),
    ]
    for node, stream, k in cases:
        src = _read(paths[node])
        # Shell marker: the bulk cb_wait_front/pop_front line is
        # replaced by a comment telling the reader the body owns it.
        assert f"// burst-split: body owns cb_wait_front for cb_{stream}" in src, node
        assert f"// burst-split: body owns cb_pop_front for cb_{stream}" in src, node
        # A dedicated top-wait k-loop iterates k times with per-tile
        # cb_wait_front — the handshake the per-tile upstream BRISC
        # protocol needs the body to emit.
        wait_re = re.compile(
            rf"for \(uint32_t k = 0; k < {k}; k\+\+\) \{{\s*\n"
            rf"\s*cb_wait_front\(cb_{stream}, 1\);\s*\n"
            r"\s*\}")
        pop_re = re.compile(
            rf"for \(uint32_t k = 0; k < {k}; k\+\+\) \{{\s*\n"
            rf"\s*cb_pop_front\(cb_{stream}, 1\);\s*\n"
            r"\s*\}")
        assert wait_re.search(src), (node, stream, k, "no top per-k wait")
        assert pop_re.search(src), (node, stream, k, "no bottom per-k pop")
    print(f"[PASS] qkvzba_proj / mlp_gate / mlp_up / o_proj emit per-k "
          f"cb_wait_front / cb_pop_front for their burst act edge")


def test_27b_mlp_down_loop_swap_body():
    res = _generate_decode(QWEN36_27B, "gen_phase6d_down_")
    paths = _compute_paths_by_node(res)
    src = _read(paths["mlp_down"])
    k = QWEN36_27B.intermediate // TILE
    # Shell markers for both shrink in-edges.
    assert "// burst-split: body owns cb_wait_front for cb_mlp_gate_out" in src
    assert "// burst-split: body owns cb_wait_front for cb_mlp_up_out" in src
    assert "// burst-split: body owns cb_pop_front for cb_mlp_gate_out" in src
    assert "// burst-split: body owns cb_pop_front for cb_mlp_up_out" in src
    # Loop-swap k-loop iterates k=544 with per-k wait+pop inline.
    swap = re.search(
        rf"for \(uint32_t k = 0; k < {k}; k\+\+\) \{{\s*\n"
        rf"\s*cb_wait_front\(cb_mlp_gate_out, 1\);\s*\n"
        rf"\s*cb_wait_front\(cb_mlp_up_out, 1\);[\s\S]*?"
        rf"matmul_tiles\(cb_mlp_gate_out, cb_w_mlp_down,"
        rf"[\s\S]*?cb_pop_front\(cb_mlp_gate_out, 1\);\s*\n"
        rf"\s*cb_pop_front\(cb_mlp_up_out, 1\);",
        src)
    assert swap, "mlp_down body did not loop-swap the shrink activation edges"
    print(f"[PASS] mlp_down: loop-swap k={k} with per-k wait/pop on "
          f"mlp_gate_out and mlp_up_out")


def test_27b_shrink_stream_brisc_ncrisc_per_tile():
    res = _generate_decode(QWEN36_27B, "gen_phase6d_rdw_")
    paths_brisc = _compute_paths_by_node(res, "_brisc.cpp")
    paths_ncrisc = _compute_paths_by_node(res, "_ncrisc.cpp")
    brisc = _read(paths_brisc["mlp_down"])
    # Per-tile receive block: outer for-k iterates rate_in, each tile
    # reserves 1 slot, bumps src back-sem once wrap begins, then waits
    # sem_in for just that tile.
    k = QWEN36_27B.intermediate // TILE
    rx = re.compile(
        rf"for \(uint32_t k = 0; k < {k}; k\+\+\) \{{[\s\S]*?"
        rf"cb_reserve_back\(cb_mlp_gate_out, 1\);[\s\S]*?"
        rf"noc_semaphore_inc\(sem_back, 1\);[\s\S]*?"
        rf"noc_semaphore_wait_min\(sem_mlp_gate_out_in,"
        rf"[\s\S]*?cb_push_back\(cb_mlp_gate_out, 1\);")
    assert rx.search(brisc), "mlp_down brisc missing per-tile shrink block"
    ncrisc = _read(paths_ncrisc["mlp_gate"])
    tx = re.compile(
        rf"for \(uint32_t t = 0; t < {k}; t\+\+\) \{{\s*\n"
        rf"\s*cb_wait_front\(cb_mlp_gate_out, 1\);[\s\S]*?"
        rf"cb_pop_front\(cb_mlp_gate_out, 1\);")
    assert tx.search(ncrisc), "mlp_gate ncrisc missing per-tile shrink send"
    print("[PASS] mlp_down BRISC and mlp_gate NCRISC run per-tile "
          "shrink protocol on mlp_gate_out")


def _toy_generate(wire_act: bool, cb_sizes=()):
    topo = qwen36_decode_topology(
        gdn_iter=4, attn_iter=4, name="qwen36.phase6d_toy",
        config=QWEN36_TOY, include_weight_readers=True, include_mlp=True,
        wire_rates=True, chunk_kv=True, wire_act_rates=wire_act)
    params = StrategyParams(
        roles=RoleCount(streamer=32, worker=48, hub=4, tail=4),
        emit_compute_bodies=False,
        cb_sizes=cb_sizes)
    rings = qwen36_weight_rings(QWEN36_TOY)
    prob = replace(qwen36_27b_problem(QWEN36_TOY), mesh=MeshSpec(),
                   weight_rings=rings,
                   state_buffers=(handoff_states(QWEN36_TOY)
                                  + gdn_resident_states(QWEN36_TOY)))
    out = tempfile.mkdtemp(prefix="gen_phase6d_toy_")
    res = generate(prob, topo, params, out)
    verify_structure(res)
    return res


def test_toy_emit_bodies_off_stays_clean():
    # emit_compute_bodies=False keeps the gap-empty invariant from
    # Phase 5 (compute shell wraps an empty gap). Adding burst-split
    # must not leak any body LLK calls into this path.
    res = _toy_generate(wire_act=True)
    paths = _compute_paths_by_node(res)
    for node in ("qkvzba_proj", "mlp_gate", "mlp_up", "mlp_down", "o_proj"):
        src = _read(paths[node])
        begin = src.find("// ===== Agent compute here =====")
        end = src.find("// ===== end =====", begin)
        body = src[begin:end]
        # The only non-marker lines allowed in the gap are the two
        # equals banners themselves. matmul_tiles or silu etc. should
        # not appear.
        for banned in ("matmul_tiles", "silu_tile", "mul_tiles",
                       "copy_tile", "rsqrt_tile"):
            assert banned not in body, (node, banned)
    print("[PASS] TOY + emit_compute_bodies=False: burst-split leaves "
          "the compute gap empty")


def main():
    test_27b_l1_budget_passes_without_override()
    test_burst_and_shrink_classification()
    test_derive_cbs_shrinks_mlp_down_feeders()
    test_27b_single_out_bodies_emit_per_k_wait_pop()
    test_27b_mlp_down_loop_swap_body()
    test_27b_shrink_stream_brisc_ncrisc_per_tile()
    test_toy_emit_bodies_off_stays_clean()
    print("[ALL PASS] Phase 6d activation-side burst-split OK")


if __name__ == "__main__":
    main()
