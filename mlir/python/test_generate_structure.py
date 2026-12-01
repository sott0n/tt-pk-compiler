"""E2E structure verify for v2 pipeline.

Runs generate() on Qwen3.6 decoder_layer and attention topologies,
then verify_structure() on each result. Host-only, no device.
"""

import os
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate, verify_shared_state, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import MeshSpec, StateBufferSpec, WeightRingSpec
from tt_pk.qwen36 import qwen36_27b_problem
from tt_pk.qwen36_topology import (Topology, TopologyNode,
                                   attention_topology,
                                   decoder_layer_topology, gdn_topology,
                                   qwen36_decode_topology,
                                   qwen36_handoff,
                                   qwen36_prefill_topology,
                                   stacked_topology)
from tt_pk.strategy import StrategyError, compute_strategy


def _run(name, topology, params, mesh=MeshSpec(),
         weight_rings=None, state_buffers=None,
         expected_iter_count=None, expected_cpp_count=None):
    prob = qwen36_27b_problem()
    if weight_rings is None:
        weight_rings = (WeightRingSpec("w", stages=3, tile_count=16),)
    if state_buffers is None:
        state_buffers = (StateBufferSpec("kv", tile_count=4),)
    prob = replace(prob, mesh=mesh, weight_rings=weight_rings,
                   state_buffers=state_buffers)
    out = tempfile.mkdtemp(prefix=f"gen_{name}_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    if expected_iter_count is not None:
        if res.strategy.iter_count != expected_iter_count:
            raise AssertionError(
                f"{name}: strategy iter_count {res.strategy.iter_count} "
                f"!= {expected_iter_count}")
        with open(res.mlir_path) as f:
            mlir = f.read()
        needle = f"tt_pk.iter_count = {expected_iter_count}"
        if needle not in mlir:
            raise AssertionError(f"{name}: mlir missing {needle!r}")
    if expected_cpp_count is not None:
        if len(res.cpp_paths) != expected_cpp_count:
            raise AssertionError(
                f"{name}: cpp count {len(res.cpp_paths)} "
                f"!= {expected_cpp_count}")
    print(f"[PASS] {name}: {len(res.cpp_paths)} cpp, "
          f"iter_count={res.strategy.iter_count}, "
          f"out_dir={res.out_dir}")


def _gdn_rings():
    # Weight rings for the full gated_deltanet_forward. The qkvzba
    # projection is fused on one worker node, so W_qkvzba is one large
    # ring. W_log is the A_log parameter the delta rule looks up to form
    # the decay gate; conv rings carry weight and bias together.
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


def _gdn_states():
    return (
        StateBufferSpec("s_recurrent", tile_count=8,
                        nodes=("delta_rule",)),
        StateBufferSpec("conv_state_q", tile_count=2, nodes=("q_conv",)),
        StateBufferSpec("conv_state_k", tile_count=2, nodes=("k_conv",)),
        StateBufferSpec("conv_state_v", tile_count=2, nodes=("v_conv",)),
    )


_GDN_NODE_NAMES = (
    "x_norm_reader", "qkvzba_proj", "q_conv", "k_conv", "v_conv",
    "l2norm_q", "l2norm_k", "delta_rule", "rms_norm_gated", "o_proj",
    "gdn_writer")
_ATTN_NODE_NAMES = (
    "reader_q", "reader_k", "reader_v", "qk", "softmax", "pv",
    "concat_heads", "writer")


def _run_mixed(name, gdn_iter, attn_iter,
               expected_gdn_cpp, expected_attn_cpp):
    topology = qwen36_decode_topology(gdn_iter=gdn_iter,
                                      attn_iter=attn_iter,
                                      name=f"qwen36.{name}")
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                   weight_rings=_gdn_rings(),
                   state_buffers=_gdn_states())
    out = tempfile.mkdtemp(prefix=f"gen_{name}_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    expected = expected_gdn_cpp + expected_attn_cpp
    if len(res.cpp_paths) != expected:
        raise AssertionError(
            f"{name}: cpp count {len(res.cpp_paths)} != {expected} "
            f"(gdn {expected_gdn_cpp} + attn {expected_attn_cpp})")
    by_node = dict(res.strategy.iter_count_by_node)
    for n in _GDN_NODE_NAMES:
        if by_node.get(n) != gdn_iter:
            raise AssertionError(
                f"{name}: node {n!r} iter_count {by_node.get(n)} "
                f"!= {gdn_iter}")
    for n in _ATTN_NODE_NAMES:
        if by_node.get(n) != attn_iter:
            raise AssertionError(
                f"{name}: node {n!r} iter_count {by_node.get(n)} "
                f"!= {attn_iter}")
    with open(res.mlir_path) as f:
        mlir = f.read()
    for n in _GDN_NODE_NAMES:
        needle = f'node = "{n}", iter_count = {gdn_iter}'
        if needle not in mlir:
            raise AssertionError(f"{name}: mlir missing {needle!r}")
    for n in _ATTN_NODE_NAMES:
        needle = f'node = "{n}", iter_count = {attn_iter}'
        if needle not in mlir:
            raise AssertionError(f"{name}: mlir missing {needle!r}")
    ct_decl = "constexpr uint32_t iters = get_compile_time_arg_val(0);"
    for p in res.cpp_paths:
        with open(p) as f:
            src = f.read()
        if ct_decl not in src:
            raise AssertionError(
                f"{name}: {p} missing CT arg[0] = iters declaration")
    attn_edges = [e for e in res.strategy.sem_graph
                  if e.src in _ATTN_NODE_NAMES
                  or e.dst in _ATTN_NODE_NAMES]
    for e in attn_edges:
        if e.tile_rate_in != e.tile_rate_out:
            raise AssertionError(
                f"{name}: attn edge {e.stream!r} "
                f"{e.src}->{e.dst} rate_in={e.tile_rate_in} "
                f"!= rate_out={e.tile_rate_out}")
    print(f"[PASS] {name}: {len(res.cpp_paths)} cpp "
          f"(gdn {expected_gdn_cpp} iter={gdn_iter} + "
          f"attn {expected_attn_cpp} iter={attn_iter}), "
          f"attn edges rate-parity OK ({len(attn_edges)}), "
          f"out_dir={res.out_dir}")


def _run_prefill(name, seq_len, expected_gdn_cpp, expected_attn_cpp):
    topology = qwen36_prefill_topology(seq_len=seq_len,
                                       name=f"qwen36.{name}")
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                   weight_rings=_gdn_rings(),
                   state_buffers=_gdn_states())
    out = tempfile.mkdtemp(prefix=f"gen_{name}_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    expected = expected_gdn_cpp + expected_attn_cpp
    if len(res.cpp_paths) != expected:
        raise AssertionError(
            f"{name}: cpp count {len(res.cpp_paths)} != {expected} "
            f"(gdn {expected_gdn_cpp} + attn {expected_attn_cpp})")
    by_node = dict(res.strategy.iter_count_by_node)
    for n in _GDN_NODE_NAMES + _ATTN_NODE_NAMES:
        if by_node.get(n) != seq_len:
            raise AssertionError(
                f"{name}: node {n!r} iter_count {by_node.get(n)} "
                f"!= seq_len={seq_len}")
    with open(res.mlir_path) as f:
        mlir = f.read()
    for n in _GDN_NODE_NAMES + _ATTN_NODE_NAMES:
        needle = f'node = "{n}", iter_count = {seq_len}'
        if needle not in mlir:
            raise AssertionError(f"{name}: mlir missing {needle!r}")
    ct_decl = "constexpr uint32_t iters = get_compile_time_arg_val(0);"
    for p in res.cpp_paths:
        with open(p) as f:
            src = f.read()
        if ct_decl not in src:
            raise AssertionError(
                f"{name}: {p} missing CT arg[0] = iters declaration")
    print(f"[PASS] {name}: {len(res.cpp_paths)} cpp "
          f"(gdn {expected_gdn_cpp} + attn {expected_attn_cpp}), "
          f"seq_len={seq_len}, out_dir={res.out_dir}")


def _run_handoff_scaffold(seq_len, gdn_iter, attn_iter):
    pair = qwen36_handoff(seq_len=seq_len, gdn_iter=gdn_iter,
                          attn_iter=attn_iter)
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    prob = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                   weight_rings=_gdn_rings(),
                   state_buffers=pair.shared_states + _gdn_states())
    out_pre = tempfile.mkdtemp(prefix="gen_handoff_pre_")
    out_dec = tempfile.mkdtemp(prefix="gen_handoff_dec_")
    pre_res = generate(prob, pair.prefill, params, out_pre)
    verify_structure(pre_res)
    dec_res = generate(prob, pair.decode, params, out_dec)
    verify_structure(dec_res)
    verify_shared_state(pre_res, dec_res)
    expected_ids = {"qwen36.kv_cache", "qwen36.recurrent_s"}
    for res in (pre_res, dec_res):
        with open(res.mlir_path) as f:
            mlir = f.read()
        for key in expected_ids:
            needle = f'shared_identity = "{key}"'
            if needle not in mlir:
                raise AssertionError(
                    f"handoff_scaffold: {res.mlir_path} missing {needle!r}")
    print(f"[PASS] handoff_scaffold: seq_len={seq_len} gdn_iter={gdn_iter} "
          f"attn_iter={attn_iter}, identities={sorted(expected_ids)}, "
          f"pre={pre_res.out_dir} dec={dec_res.out_dir}")


def _run_handoff_identity_mismatch():
    # Drop one shared identity on the decode side and confirm
    # verify_shared_state() rejects the pair. Guards against a silent
    # regression where the handshake check devolves into a no-op.
    pair = qwen36_handoff(seq_len=128, gdn_iter=48, attn_iter=16)
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    prob_pre = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                       weight_rings=_gdn_rings(),
                       state_buffers=pair.shared_states + _gdn_states())
    partial = tuple(s for s in pair.shared_states
                    if s.shared_identity != "qwen36.kv_cache")
    prob_dec = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                       weight_rings=_gdn_rings(),
                       state_buffers=partial + _gdn_states())
    pre_res = generate(prob_pre, pair.prefill, params,
                       tempfile.mkdtemp(prefix="gen_handoff_pre_mm_"))
    dec_res = generate(prob_dec, pair.decode, params,
                       tempfile.mkdtemp(prefix="gen_handoff_dec_mm_"))
    from tt_pk.generate import VerifyError
    try:
        verify_shared_state(pre_res, dec_res)
    except VerifyError as e:
        if "qwen36.kv_cache" not in str(e):
            raise AssertionError(
                f"identity_mismatch: unexpected VerifyError: {e}")
        print("[PASS] handoff_identity_mismatch: "
              "VerifyError raised for dropped kv_cache identity")
        return
    raise AssertionError(
        "handoff_identity_mismatch: expected VerifyError, got none")


def _run_rate_mismatch():
    # Producer declares rate_out=2, consumer declares rate_in=4 on the
    # same stream. compute_strategy must reject before any cpp is emitted;
    # guards the attn deadlock discovered on BH where reader_q pushed 1
    # tile/iter against qk's rate_in=4.
    bad = Topology(
        name="qwen36.rate_mismatch_fixture",
        nodes=(
            TopologyNode("src", "streamer", (), ("x",),
                         tile_rates=(("x", 2),)),
            TopologyNode("dst", "tail", ("x",), (),
                         tile_rates=(("x", 4),)),
        ),
        input_consumer="src",
        output_producer="src",
    )
    params = StrategyParams(roles=RoleCount(streamer=1, tail=1))
    prob = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                   weight_rings=(), state_buffers=())
    try:
        compute_strategy(prob, bad, params)
    except StrategyError as e:
        msg = str(e)
        for needle in ("rate_out=2", "rate_in=4", "'x'",
                       "'src'", "'dst'"):
            if needle not in msg:
                raise AssertionError(
                    f"rate_mismatch: StrategyError missing {needle!r}: "
                    f"{e}")
        print("[PASS] rate_mismatch: StrategyError raised "
              "(rate_in=4 vs rate_out=2 on stream 'x')")
        return
    raise AssertionError(
        "rate_mismatch: expected StrategyError, got none")


def _run_l1_overflow():
    # A 384-tile ring at bf16 (810 KiB) plus the default qkvzba 32-tile
    # and the CBs lands past the 1.5 MiB budget on qkvzba_proj; max_iter
    # must not enter the sum. _check_l1_budget raises StrategyError on
    # first overflow.
    topology = qwen36_decode_topology(gdn_iter=48, attn_iter=16,
                                      name="qwen36.l1_overflow")
    params = StrategyParams(
        roles=RoleCount(streamer=4, worker=36, hub=4, tail=4))
    big = WeightRingSpec("w_qkvzba_big", stages=3, tile_count=800,
                         nodes=("qkvzba_proj",))
    prob = replace(qwen36_27b_problem(), mesh=MeshSpec(),
                   weight_rings=(big,) + _gdn_rings()[1:],
                   state_buffers=_gdn_states())
    try:
        compute_strategy(prob, topology, params)
    except StrategyError as e:
        if "L1 over budget" not in str(e):
            raise AssertionError(
                f"l1_overflow: unexpected StrategyError: {e}")
        if "max_iter=48" not in str(e):
            raise AssertionError(
                f"l1_overflow: StrategyError missing max_iter context: {e}")
        print("[PASS] l1_overflow: StrategyError raised with max_iter=48")
        return
    raise AssertionError("l1_overflow: expected StrategyError, got none")


def main():
    _run("decoder_tp1", decoder_layer_topology(),
         StrategyParams(roles=RoleCount(worker=36)))
    attn_cpp_single = None
    gdn_cpp_single = None
    _run("attention_tp1", attention_topology(),
         StrategyParams(roles=RoleCount(streamer=4, worker=24, hub=4,
                                       tail=4)),
         expected_iter_count=1)
    _run("attention_tp4", attention_topology(),
         StrategyParams(roles=RoleCount(streamer=16, worker=96, hub=4,
                                       tail=16)),
         mesh=MeshSpec(tp_axis=4),
         expected_iter_count=1)
    _run("gdn_tp1", gdn_topology(),
         StrategyParams(roles=RoleCount(streamer=1, worker=36, tail=1)),
         weight_rings=_gdn_rings(), state_buffers=_gdn_states(),
         expected_iter_count=1)
    # Record the per-topology cpp count from the single-layer runs to
    # compare against the iter-count stacked variants below. One layer's
    # kernel set must not grow when iter_count rises.
    _gdn_single = generate(
        replace(qwen36_27b_problem(), mesh=MeshSpec(),
                weight_rings=_gdn_rings(),
                state_buffers=_gdn_states()),
        gdn_topology(),
        StrategyParams(roles=RoleCount(streamer=1, worker=36, tail=1)),
        tempfile.mkdtemp(prefix="gen_gdn_single_"))
    gdn_cpp_single = len(_gdn_single.cpp_paths)
    _attn_single = generate(
        replace(qwen36_27b_problem(), mesh=MeshSpec(),
                weight_rings=(WeightRingSpec("w", stages=3, tile_count=16),),
                state_buffers=(StateBufferSpec("kv", tile_count=4),)),
        attention_topology(),
        StrategyParams(roles=RoleCount(streamer=4, worker=24, hub=4,
                                       tail=4)),
        tempfile.mkdtemp(prefix="gen_attn_single_"))
    attn_cpp_single = len(_attn_single.cpp_paths)

    _run("gdn_iter48",
         stacked_topology(gdn_topology(), 48,
                          name="qwen36.gdn_iter48"),
         StrategyParams(roles=RoleCount(streamer=1, worker=36, tail=1)),
         weight_rings=_gdn_rings(), state_buffers=_gdn_states(),
         expected_iter_count=48, expected_cpp_count=gdn_cpp_single)
    _run("attn_iter16",
         stacked_topology(attention_topology(), 16,
                          name="qwen36.attn_iter16"),
         StrategyParams(roles=RoleCount(streamer=4, worker=24, hub=4,
                                       tail=4)),
         expected_iter_count=16, expected_cpp_count=attn_cpp_single)
    _run_mixed("qwen36_decode_48_16", gdn_iter=48, attn_iter=16,
               expected_gdn_cpp=gdn_cpp_single,
               expected_attn_cpp=attn_cpp_single)
    _run_prefill("qwen36_prefill_scaffold", seq_len=128,
                 expected_gdn_cpp=gdn_cpp_single,
                 expected_attn_cpp=attn_cpp_single)
    _run_handoff_scaffold(seq_len=128, gdn_iter=48, attn_iter=16)
    _run_handoff_identity_mismatch()
    _run_rate_mismatch()
    _run_l1_overflow()
    print("OK")


if __name__ == "__main__":
    main()
