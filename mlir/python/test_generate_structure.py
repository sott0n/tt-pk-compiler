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

from tt_pk.generate import generate, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import MeshSpec, StateBufferSpec, WeightRingSpec
from tt_pk.qwen36 import qwen36_27b_problem
from tt_pk.qwen36_topology import (attention_topology,
                                   decoder_layer_topology, gdn_topology,
                                   stacked_topology)


def _run(name, topology, params, mesh=MeshSpec(),
         weight_rings=None, state_buffers=None):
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
    print(f"[PASS] {name}: {len(res.cpp_paths)} cpp, "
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


def _stacked_gdn_rings(n_layers):
    out = []
    for i in range(n_layers):
        p = f"L{i}_"
        for r in _gdn_rings():
            out.append(WeightRingSpec(
                name=p + r.name, stages=r.stages,
                tile_count=r.tile_count, dtype=r.dtype,
                nodes=tuple(p + x for x in r.nodes)))
    return tuple(out)


def _stacked_gdn_states(n_layers):
    out = []
    for i in range(n_layers):
        p = f"L{i}_"
        for s in _gdn_states():
            out.append(StateBufferSpec(
                name=p + s.name, tile_count=s.tile_count,
                dtype=s.dtype,
                nodes=tuple(p + x for x in s.nodes)))
    return tuple(out)


def _check_stack2_bridge(prob_name, topology, params, weight_rings,
                         state_buffers):
    prob = qwen36_27b_problem()
    prob = replace(prob, mesh=MeshSpec(), weight_rings=weight_rings,
                   state_buffers=state_buffers)
    out = tempfile.mkdtemp(prefix=f"gen_{prob_name}_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    bridge = "hidden_L0_L1"
    sem_edges = [e for e in res.strategy.sem_graph if e.stream == bridge]
    if not sem_edges:
        raise AssertionError(f"{prob_name}: no sem edge for {bridge!r}")
    e = sem_edges[0]
    if (e.src, e.dst) != ("L0_o_proj", "L1_qkvzba_proj"):
        raise AssertionError(
            f"{prob_name}: bridge endpoints {(e.src, e.dst)} unexpected")
    cbs = [c for c in res.strategy.cbs if c.name == bridge]
    if not cbs:
        raise AssertionError(f"{prob_name}: no CB for {bridge!r}")
    by_path = {os.path.basename(p): p for p in res.cpp_paths}
    prod = by_path["L0_o_proj_ncrisc.cpp"]
    cons = by_path["L1_qkvzba_proj_brisc.cpp"]
    with open(prod) as f:
        prod_src = f.read()
    with open(cons) as f:
        cons_src = f.read()
    for needle in (f"cb_{bridge}", f"noc_inline_dw_write({bridge}_sem",
                   f"sem_{bridge}_back"):
        if needle not in prod_src:
            raise AssertionError(
                f"{prob_name}: producer {prod} missing {needle!r}")
    for needle in (f"cb_{bridge}", f"sem_{bridge}_in",
                   f"noc_semaphore_wait_min(sem_{bridge}_in",
                   f"cb_push_back(cb_{bridge}"):
        if needle not in cons_src:
            raise AssertionError(
                f"{prob_name}: consumer {cons} missing {needle!r}")
    print(f"[PASS] {prob_name}: bridge {bridge} at "
          f"{e.src}->{e.dst}, sem_id={e.sem_id}, "
          f"sem_back_id={e.sem_back_id}, ring_depth={e.ring_depth}")


def main():
    _run("decoder_tp1", decoder_layer_topology(),
         StrategyParams(roles=RoleCount(worker=36)))
    _run("attention_tp1", attention_topology(),
         StrategyParams(roles=RoleCount(streamer=4, worker=24, hub=4,
                                       tail=4)))
    _run("attention_tp4", attention_topology(),
         StrategyParams(roles=RoleCount(streamer=16, worker=96, hub=4,
                                       tail=16)),
         mesh=MeshSpec(tp_axis=4))
    _run("gdn_tp1", gdn_topology(),
         StrategyParams(roles=RoleCount(streamer=1, worker=36, tail=1)),
         weight_rings=_gdn_rings(), state_buffers=_gdn_states())
    _run("gdn_stack2",
         stacked_topology((gdn_topology(), gdn_topology()),
                          name="qwen36.gdn_stack2"),
         StrategyParams(roles=RoleCount(streamer=2, worker=72, tail=2)),
         weight_rings=_stacked_gdn_rings(2),
         state_buffers=_stacked_gdn_states(2))
    _check_stack2_bridge(
        "gdn_stack2_bridge",
        stacked_topology((gdn_topology(), gdn_topology()),
                         name="qwen36.gdn_stack2_bridge"),
        StrategyParams(roles=RoleCount(streamer=2, worker=72, tail=2)),
        weight_rings=_stacked_gdn_rings(2),
        state_buffers=_stacked_gdn_states(2))
    print("OK")


if __name__ == "__main__":
    main()
