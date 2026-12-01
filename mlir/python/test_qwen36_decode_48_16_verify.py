"""qwen36_decode_topology(48, 16) on BH p150, with per-iter numerical check.

Launches the 45 compiler-emitted cpp (29 GDN iter=48 + 16 attn iter=16)
in one ttnn.generic_op. GDN half reuses the M3 compute patches; attn
half uses tile-copy passthrough so the sem pipeline completes a token's
forward pass end to end.

Reference:
- GDN: all-ones qkvzba const-init collapses each iter to the M3 v2
  closed form ref_val = HIDDEN * silu(sum_x_iter) at row i*32. Tolerance
  reuses M3 v2's BF16-grounded floor (~5e-2); a tighter bar is not
  physically reachable with the 11-hop BF16 pipeline.
- Attn: concat_heads emits iter i's tile 0 of ATTN_OUT, which (through
  the per-stage copy_tile src_tile = t % src_rate selection) is Q tile 0
  of iter i. Every pack stage is a BF16 roundtrip through DST float32,
  which is lossless, so the compare is bit-exact up to fp32 cast noise.
"""

import os
import sys
import tempfile
from dataclasses import replace

# tt-metal does NOT clear L1 across close+open cycles, so a prior python
# process's final L1 state (last iter's CB buffer contents, scratch slots,
# stale SRCA/SRCB ping-pong memory, LLK state in reserved L1 bands) is
# visible to our kernels on first launch after this process opens the
# device. The compiler-emitted compute kernels assume cb_wait_front gates
# visibility, which it does for the producer-written tile, but SRCA/SRCB
# unpacker ping-pong buffers and the pack-side tiles have adjacent L1
# regions that LLK init writes only once per kernel-launch -- their
# residual bytes from the prior process bleed into iter-0's first matmul
# result. Reset-to-clean L1 restores iter-0 to a deterministic PASS
# regardless of what the previous launch left behind. The alternative
# (tt-metal patch to zero L1 unconditionally on open_device) is out of
# this repo's scope; TT_METAL_CLEAR_L1=1 is the documented knob that
# flips that default on, and tt-metal already does the clear inside
# RiscFirmwareInitializer::initialize_and_launch_firmware when the flag
# is set. Setting it at module import ensures every open_device inside
# this test (and any helper script that imports this module) inherits
# the clean-L1 policy. Cost is one multicast L1 zero per open, which is
# milliseconds and negligible against the ~3s wall this test already
# spends on kernel compile/launch.
os.environ.setdefault("TT_METAL_CLEAR_L1", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate
from tt_pk.params import MeshParams, RoleCount, StrategyParams
from tt_pk.problem import (AnalysisProblem, MeshSpec, StateBufferSpec,
                           WeightRingSpec)
from tt_pk.qwen36 import bh_p150_hardware, qwen36_27b_layer
from tt_pk.qwen36_topology import qwen36_decode_topology

import test_gdn_m3_v2_verify as m3


TILE_BYTES = 2112

GDN_ITER = 48
ATTN_ITER = 16

HD_TILES = 4
L = 2
Q_TILES_PER_ITER = HD_TILES
K_TILES_PER_ITER = HD_TILES * L
V_TILES_PER_ITER = HD_TILES * L
S_TILES_PER_ITER = L
P_TILES_PER_ITER = L
O_TILES_PER_ITER = HD_TILES
ATTN_OUT_TILES_PER_ITER = 1

K_CYCLE = 8
V_CYCLE = 8

BI_ATTN_Q = 15
BI_ATTN_K = 16
BI_ATTN_V = 17
BI_ATTN_S = 18
BI_ATTN_P = 19
BI_ATTN_O = 20
BI_ATTN_ATTN = 21


# Keep attn cores off the GDN (1,y)/(2,y) block picked by M3 so NOC
# edges and per-core sem namespaces do not collide.
ATTN_NODES = (
    ("reader_q", "streamer", (3, 1)),
    ("reader_k", "streamer", (3, 2)),
    ("reader_v", "streamer", (3, 3)),
    ("qk", "worker", (3, 4)),
    ("softmax", "worker", (3, 5)),
    ("pv", "worker", (3, 6)),
    ("concat_heads", "hub", (3, 7)),
    ("writer", "tail", (3, 8)),
)


ATTN_CB_TILES = {
    "attn_q": 8,
    "attn_k": 16,
    "attn_v": 16,
    "attn_s": 4,
    "attn_p": 4,
    "attn_o": 8,
    "attn_attn": 2,
}


ATTN_STREAM_BI = {
    "attn_q": BI_ATTN_Q,
    "attn_k": BI_ATTN_K,
    "attn_v": BI_ATTN_V,
    "attn_s": BI_ATTN_S,
    "attn_p": BI_ATTN_P,
    "attn_o": BI_ATTN_O,
    "attn_attn": BI_ATTN_ATTN,
}


# CBs on each attn node: producer AND consumer side both allocate the
# stream's CB. tt-metal distinguishes them by (core, buffer_index).
ATTN_NODE_CBS = {
    "reader_q":     [(BI_ATTN_Q, ATTN_CB_TILES["attn_q"], "attn_q")],
    "reader_k":     [(BI_ATTN_K, ATTN_CB_TILES["attn_k"], "attn_k")],
    "reader_v":     [(BI_ATTN_V, ATTN_CB_TILES["attn_v"], "attn_v")],
    "qk":           [(BI_ATTN_Q, ATTN_CB_TILES["attn_q"], "attn_q"),
                     (BI_ATTN_K, ATTN_CB_TILES["attn_k"], "attn_k"),
                     (BI_ATTN_S, ATTN_CB_TILES["attn_s"], "attn_s")],
    "softmax":      [(BI_ATTN_S, ATTN_CB_TILES["attn_s"], "attn_s"),
                     (BI_ATTN_P, ATTN_CB_TILES["attn_p"], "attn_p")],
    "pv":           [(BI_ATTN_P, ATTN_CB_TILES["attn_p"], "attn_p"),
                     (BI_ATTN_V, ATTN_CB_TILES["attn_v"], "attn_v"),
                     (BI_ATTN_O, ATTN_CB_TILES["attn_o"], "attn_o")],
    "concat_heads": [(BI_ATTN_O, ATTN_CB_TILES["attn_o"], "attn_o"),
                     (BI_ATTN_ATTN, ATTN_CB_TILES["attn_attn"],
                      "attn_attn")],
    "writer":       [(BI_ATTN_ATTN, ATTN_CB_TILES["attn_attn"],
                      "attn_attn")],
}


# Local sem ids per owner core. Each core's sems number from 0 and must
# stay unique. Forward sem owner = consumer; back sem owner = producer.
SEM_ATTN_Q = 0            # on qk
SEM_ATTN_K = 1            # on qk
SEM_ATTN_S_BACK = 2       # on qk (producer-side of attn_s)
SEM_ATTN_S = 0            # on softmax
SEM_ATTN_P_BACK = 1       # on softmax
SEM_ATTN_P = 0            # on pv
SEM_ATTN_V = 1            # on pv
SEM_ATTN_O_BACK = 2       # on pv
SEM_ATTN_O = 0            # on concat_heads
SEM_ATTN_ATTN_BACK = 1    # on concat_heads
SEM_ATTN_ATTN = 0         # on writer
SEM_ATTN_Q_BACK = 0       # on reader_q
SEM_ATTN_K_BACK = 0       # on reader_k
SEM_ATTN_V_BACK = 0       # on reader_v


ATTN_NODE_INPUT_EDGES = {
    "qk":           [("attn_q", "reader_q", SEM_ATTN_Q, SEM_ATTN_Q_BACK),
                     ("attn_k", "reader_k", SEM_ATTN_K, SEM_ATTN_K_BACK)],
    "softmax":      [("attn_s", "qk",
                      SEM_ATTN_S, SEM_ATTN_S_BACK)],
    "pv":           [("attn_p", "softmax",
                      SEM_ATTN_P, SEM_ATTN_P_BACK),
                     ("attn_v", "reader_v",
                      SEM_ATTN_V, SEM_ATTN_V_BACK)],
    "concat_heads": [("attn_o", "pv",
                      SEM_ATTN_O, SEM_ATTN_O_BACK)],
    "writer":       [("attn_attn", "concat_heads",
                      SEM_ATTN_ATTN, SEM_ATTN_ATTN_BACK)],
}


ATTN_NODE_OUTPUT_EDGES = {
    "reader_q":     [("attn_q", "qk",
                      SEM_ATTN_Q, SEM_ATTN_Q_BACK)],
    "reader_k":     [("attn_k", "qk",
                      SEM_ATTN_K, SEM_ATTN_K_BACK)],
    "reader_v":     [("attn_v", "pv",
                      SEM_ATTN_V, SEM_ATTN_V_BACK)],
    "qk":           [("attn_s", "softmax",
                      SEM_ATTN_S, SEM_ATTN_S_BACK)],
    "softmax":      [("attn_p", "pv",
                      SEM_ATTN_P, SEM_ATTN_P_BACK)],
    "pv":           [("attn_o", "concat_heads",
                      SEM_ATTN_O, SEM_ATTN_O_BACK)],
    "concat_heads": [("attn_attn", "writer",
                      SEM_ATTN_ATTN, SEM_ATTN_ATTN_BACK)],
}


ATTN_SEM_OWNER = {
    (SEM_ATTN_Q, "qk"): "qk",
    (SEM_ATTN_K, "qk"): "qk",
    (SEM_ATTN_S_BACK, "qk"): "qk",
    (SEM_ATTN_S, "softmax"): "softmax",
    (SEM_ATTN_P_BACK, "softmax"): "softmax",
    (SEM_ATTN_P, "pv"): "pv",
    (SEM_ATTN_V, "pv"): "pv",
    (SEM_ATTN_O_BACK, "pv"): "pv",
    (SEM_ATTN_O, "concat_heads"): "concat_heads",
    (SEM_ATTN_ATTN_BACK, "concat_heads"): "concat_heads",
    (SEM_ATTN_ATTN, "writer"): "writer",
    (SEM_ATTN_Q_BACK, "reader_q"): "reader_q",
    (SEM_ATTN_K_BACK, "reader_k"): "reader_k",
    (SEM_ATTN_V_BACK, "reader_v"): "reader_v",
}


# Each entry lists (sem_id, owner_node) so SemaphoreDescriptors pair the
# right id to the right core without relying on a flat sem_id namespace.
def _attn_sems_by_owner():
    by_owner = {}
    for (sid, _owner_check), owner in ATTN_SEM_OWNER.items():
        by_owner.setdefault(owner, set()).add(sid)
    return by_owner


def _attn_node_coord(name):
    for n, _r, c in ATTN_NODES:
        if n == name:
            return c
    raise KeyError(name)


def _attn_cb_offset(node, buffer_index):
    off = 0
    for bi, tiles, _nm in sorted(ATTN_NODE_CBS[node], key=lambda t: t[0]):
        if bi == buffer_index:
            return off
        off += tiles * TILE_BYTES
    raise KeyError(f"cb {buffer_index} not on attn node {node}")


_ATTN_INCLUDES = (
    '#include "api/compute/tile_move_copy.h"\n'
    '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
)


# One acquire/pack cycle per emitted tile keeps each copy_tile against a
# fresh DST register. src_tile[t] stays within cb_wait_front(src, rate_in)
# so no OOB reads. Reuse mod src_rate to let out_rate exceed in_rate
# (pv produces 4 O tiles from 2 P tiles per iter).
def _attn_copy_body(src_cb, dst_cb, src_rate, dst_rate):
    out = []
    for t in range(dst_rate):
        src_tile = t % src_rate
        out.append(
            f"        tile_regs_acquire();\n"
            f"        reconfig_data_format_srca({src_cb});\n"
            f"        copy_init({src_cb});\n"
            f"        copy_tile({src_cb}, {src_tile}, 0);\n"
            "        tile_regs_commit();\n"
            "        tile_regs_wait();\n"
            f"        pack_tile(0, {dst_cb});\n"
            "        tile_regs_release();\n")
    return "".join(out)


def _patch_attn(out_dir):
    for node, src_cb, dst_cb, src_rate, dst_rate in (
        ("qk",           "cb_attn_q", "cb_attn_s",
         Q_TILES_PER_ITER, S_TILES_PER_ITER),
        ("softmax",      "cb_attn_s", "cb_attn_p",
         S_TILES_PER_ITER, P_TILES_PER_ITER),
        ("pv",           "cb_attn_p", "cb_attn_o",
         P_TILES_PER_ITER, O_TILES_PER_ITER),
        ("concat_heads", "cb_attn_o", "cb_attn_attn",
         O_TILES_PER_ITER, ATTN_OUT_TILES_PER_ITER),
    ):
        pre_loop = f"    compute_kernel_hw_startup({src_cb}, {dst_cb});\n"
        m3._patch_body(
            os.path.join(out_dir, f"{node}_compute.cpp"),
            extra_includes=_ATTN_INCLUDES,
            pre_loop=pre_loop,
            body=_attn_copy_body(src_cb, dst_cb, src_rate, dst_rate),
        )


def _emit_skeletons(out_dir):
    topology = qwen36_decode_topology(gdn_iter=GDN_ITER,
                                      attn_iter=ATTN_ITER)
    # Reuse the M3 scaled-down rings and states so GDN bodies land the
    # same bf16 tiles M3's patches were tuned against.
    rings = (
        WeightRingSpec("w_qkvzba", stages=3,
                       tile_count=m3._qkvzba_tile_count(),
                       nodes=("qkvzba_proj",)),
        WeightRingSpec("w_conv_q", stages=3, tile_count=m3.CONV_K,
                       nodes=("q_conv",)),
        WeightRingSpec("w_conv_k", stages=3, tile_count=m3.CONV_K,
                       nodes=("k_conv",)),
        WeightRingSpec("w_conv_v", stages=3, tile_count=m3.CONV_K,
                       nodes=("v_conv",)),
        WeightRingSpec("w_log", stages=3, tile_count=2,
                       nodes=("delta_rule",)),
        WeightRingSpec("w_rms", stages=3, tile_count=m3.HV_TILES,
                       nodes=("rms_norm_gated",)),
        WeightRingSpec("w_o", stages=3,
                       tile_count=m3.HIDDEN_TILES * m3.HIDDEN_TILES,
                       nodes=("o_proj",)),
    )
    states = (
        StateBufferSpec("s_recurrent",
                        tile_count=m3.HK_TILES * m3.HV_TILES,
                        nodes=("delta_rule",)),
        StateBufferSpec("conv_state_q", tile_count=m3.CONV_K - 1,
                        nodes=("q_conv",)),
        StateBufferSpec("conv_state_k", tile_count=m3.CONV_K - 1,
                        nodes=("k_conv",)),
        StateBufferSpec("conv_state_v", tile_count=m3.CONV_K - 1,
                        nodes=("v_conv",)),
    )
    prob = AnalysisProblem(
        model_name="qwen36_27b",
        layer=qwen36_27b_layer(),
        hardware=bh_p150_hardware(),
        mesh=MeshSpec(tp_axis=1),
        weight_rings=rings,
        state_buffers=states,
    )
    # One role count per node pinned to a single core lets the host wire
    # CB offsets, sems, and NOC coords deterministically for first-light.
    params = StrategyParams(
        workers=1, fanin=1,
        roles=RoleCount(streamer=4, worker=12, hub=1, tail=2),
        mesh=MeshParams(tp_axis=1),
    )
    return generate(prob, topology, params, out_dir)


def _make_cbs(ttnn_mod, L1_BASE):
    cbs = []
    for node, bi_list in list(m3.NODE_CBS.items()) + list(ATTN_NODE_CBS.items()):
        crs = _core_set(ttnn_mod, node)
        off = 0
        for bi, tiles, _nm in sorted(bi_list, key=lambda t: t[0]):
            fmt = ttnn_mod.CBFormatDescriptor(
                buffer_index=bi, data_format=ttnn_mod.bfloat16,
                page_size=TILE_BYTES)
            cb = ttnn_mod.CBDescriptor(
                total_size=tiles * TILE_BYTES,
                core_ranges=crs,
                format_descriptors=[fmt],
            )
            cb.address_offset = L1_BASE + off
            cbs.append(cb)
            off += tiles * TILE_BYTES
    return cbs


def _core_set(ttnn_mod, node):
    try:
        x, y = m3._node_coord(node)
    except KeyError:
        x, y = _attn_node_coord(node)
    return ttnn_mod.CoreRangeSet([
        ttnn_mod.CoreRange(
            ttnn_mod.CoreCoord(x, y), ttnn_mod.CoreCoord(x, y))])


def _node_coord(node):
    try:
        return m3._node_coord(node)
    except KeyError:
        return _attn_node_coord(node)


def _make_sems(ttnn_mod):
    sems = []
    gdn_by_owner = {}
    for sid, owner in m3.SEM_OWNER.items():
        gdn_by_owner.setdefault(owner, set()).add(sid)
    for owner, ids in gdn_by_owner.items():
        crs = _core_set(ttnn_mod, owner)
        for lid in sorted(ids):
            sems.append(ttnn_mod.SemaphoreDescriptor(
                id=lid, core_type=ttnn_mod.CoreType.WORKER,
                core_ranges=crs, initial_value=0))
    for owner, ids in _attn_sems_by_owner().items():
        crs = _core_set(ttnn_mod, owner)
        for lid in sorted(ids):
            sems.append(ttnn_mod.SemaphoreDescriptor(
                id=lid, core_type=ttnn_mod.CoreType.WORKER,
                core_ranges=crs, initial_value=0))
    return sems


def _noc(device, ttnn_mod, node):
    x, y = _node_coord(node)
    return device.worker_core_from_logical_core(ttnn_mod.CoreCoord(x, y))


def _cb_offset(node, bi):
    if node in m3.NODE_CBS:
        return m3._cb_offset(node, bi)
    return _attn_cb_offset(node, bi)


def _stream_bi(stream):
    if stream in ATTN_STREAM_BI:
        return ATTN_STREAM_BI[stream]
    return m3._stream_buffer_index(stream)


def _gdn_iter_for(node):
    return GDN_ITER


def _attn_iter_for(node):
    return ATTN_ITER


def _add_gdn_kernels(ttnn_mod, device, out_dir, L1_BASE,
                     x_norm_tt, gdn_out_tt, kernels):
    def kpath(name):
        return os.path.join(out_dir, name)

    x_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(x_norm_tt).get_compile_time_args())
    out_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(gdn_out_tt).get_compile_time_args())

    streamer_crs = _core_set(ttnn_mod, "x_norm_reader")
    qkvzba_noc = _noc(device, ttnn_mod, "qkvzba_proj")
    streamer_rt = ttnn_mod.RuntimeArgs()
    sx, sy = _node_coord("x_norm_reader")
    streamer_rt[sx][sy] = [
        x_norm_tt.buffer_address(),
        qkvzba_noc.x, qkvzba_noc.y,
        L1_BASE + _cb_offset("qkvzba_proj", m3.BI_X_NORM),
        m3.SEM_X_NORM,
        0,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("x_norm_reader_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=streamer_crs,
        compile_time_args=[GDN_ITER, m3.BI_X_NORM, m3.SEM_X_NORM_BACK,
                           *x_accessor_ct],
        runtime_args=streamer_rt,
        config=ttnn_mod.ReaderConfigDescriptor(),
    ))

    for node in ("qkvzba_proj", "q_conv", "k_conv", "v_conv",
                 "l2norm_q", "l2norm_k", "delta_rule",
                 "rms_norm_gated", "o_proj"):
        _add_worker_triple(
            ttnn_mod, device, kpath, node, kernels,
            iter_count=GDN_ITER,
            input_edges=m3.NODE_INPUT_EDGES[node],
            output_edges=m3.NODE_OUTPUT_EDGES[node],
            compute_extra=m3.NODE_COMPUTE_EXTRA_CT.get(node, []),
            brisc_extra=m3.NODE_BRISC_EXTRA_CT.get(node, []),
            L1_BASE=L1_BASE,
        )

    writer_crs = _core_set(ttnn_mod, "gdn_writer")
    writer_src_noc = _noc(device, ttnn_mod, "o_proj")
    writer_rt = ttnn_mod.RuntimeArgs()
    wx, wy = _node_coord("gdn_writer")
    writer_rt[wx][wy] = [
        gdn_out_tt.buffer_address(),
        0,
        writer_src_noc.x, writer_src_noc.y,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("gdn_writer_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=writer_crs,
        compile_time_args=[GDN_ITER, m3.BI_GDN_OUT, m3.SEM_GDN_OUT,
                           m3.SEM_GDN_OUT_BACK, *out_accessor_ct],
        runtime_args=writer_rt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))


def _add_attn_kernels(ttnn_mod, device, out_dir, L1_BASE,
                      attn_q_tt, attn_k_tt, attn_v_tt, attn_out_tt,
                      kernels):
    def kpath(name):
        return os.path.join(out_dir, name)

    for src_tt, node, stream, bi, sem_fwd, sem_back, rate_out in (
        (attn_q_tt, "reader_q", "attn_q", BI_ATTN_Q,
         SEM_ATTN_Q, SEM_ATTN_Q_BACK, Q_TILES_PER_ITER),
        (attn_k_tt, "reader_k", "attn_k", BI_ATTN_K,
         SEM_ATTN_K, SEM_ATTN_K_BACK, K_TILES_PER_ITER),
        (attn_v_tt, "reader_v", "attn_v", BI_ATTN_V,
         SEM_ATTN_V, SEM_ATTN_V_BACK, V_TILES_PER_ITER),
    ):
        accessor_ct = list(
            ttnn_mod.TensorAccessorArgs(src_tt).get_compile_time_args())
        crs = _core_set(ttnn_mod, node)
        dst_node = ATTN_NODE_OUTPUT_EDGES[node][0][1]
        dst_noc = _noc(device, ttnn_mod, dst_node)
        rt = ttnn_mod.RuntimeArgs()
        nx, ny = _node_coord(node)
        rt[nx][ny] = [
            src_tt.buffer_address(),
            dst_noc.x, dst_noc.y,
            L1_BASE + _cb_offset(dst_node, bi),
            sem_fwd,
            0,
        ]
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_brisc.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[ATTN_ITER, bi, sem_back, *accessor_ct],
            runtime_args=rt,
            config=ttnn_mod.ReaderConfigDescriptor(),
        ))

    for node in ("qk", "softmax", "pv", "concat_heads"):
        _add_worker_triple(
            ttnn_mod, device, kpath, node, kernels,
            iter_count=ATTN_ITER,
            input_edges=ATTN_NODE_INPUT_EDGES[node],
            output_edges=ATTN_NODE_OUTPUT_EDGES[node],
            compute_extra=[],
            brisc_extra=[],
            L1_BASE=L1_BASE,
        )

    writer_crs = _core_set(ttnn_mod, "writer")
    src_noc = _noc(device, ttnn_mod, "concat_heads")
    out_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(attn_out_tt).get_compile_time_args())
    writer_rt = ttnn_mod.RuntimeArgs()
    wx, wy = _node_coord("writer")
    writer_rt[wx][wy] = [
        attn_out_tt.buffer_address(),
        0,
        src_noc.x, src_noc.y,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("writer_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=writer_crs,
        compile_time_args=[ATTN_ITER, BI_ATTN_ATTN,
                           SEM_ATTN_ATTN, SEM_ATTN_ATTN_BACK,
                           *out_accessor_ct],
        runtime_args=writer_rt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))


def _add_worker_triple(ttnn_mod, device, kpath, node, kernels,
                        iter_count, input_edges, output_edges,
                        compute_extra, brisc_extra, L1_BASE):
    crs = _core_set(ttnn_mod, node)
    nx, ny = _node_coord(node)

    ct = [iter_count]
    for sname, _src, fwd, back in input_edges:
        ct.extend([_stream_bi(sname), fwd, back])
    ct.extend(brisc_extra)
    rt_args = []
    for sname, src, _fwd, _back in input_edges:
        src_noc = _noc(device, ttnn_mod, src)
        rt_args.extend([src_noc.x, src_noc.y])
    rt = ttnn_mod.RuntimeArgs()
    rt[nx][ny] = rt_args
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath(f"{node}_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn_mod.ReaderConfigDescriptor(),
    ))

    ct = [iter_count]
    for sname, _dst, _fwd, back in output_edges:
        ct.extend([_stream_bi(sname), back])
    rt_args = []
    for sname, dst, fwd, _back in output_edges:
        dst_noc = _noc(device, ttnn_mod, dst)
        rt_args.extend([
            dst_noc.x, dst_noc.y,
            L1_BASE + _cb_offset(dst, _stream_bi(sname)),
            fwd,
        ])
    rt = ttnn_mod.RuntimeArgs()
    rt[nx][ny] = rt_args
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath(f"{node}_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))

    ct = [iter_count]
    for sname, _src, _fwd, _back in input_edges:
        ct.append(_stream_bi(sname))
    for sname, _dst, _fwd, _back in output_edges:
        ct.append(_stream_bi(sname))
    ct.extend(compute_extra)
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath(f"{node}_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=ttnn_mod.RuntimeArgs(),
        config=ttnn_mod.ComputeConfigDescriptor(),
    ))


def _run(ttnn_mod, torch, device, out_dir):
    torch.manual_seed(0)

    x_cpu = torch.zeros(GDN_ITER * 32, m3.HIDDEN, dtype=torch.bfloat16)
    for i in range(GDN_ITER):
        x_cpu[i * 32] = (torch.rand(
            m3.HIDDEN, dtype=torch.float32) * 0.2 - 0.1).to(torch.bfloat16)
    x_tt = ttnn_mod.from_torch(
        x_cpu, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG)
    gdn_out_tt = ttnn_mod.allocate_tensor_on_device(
        ttnn_mod.Shape([GDN_ITER * 32, m3.HIDDEN]), ttnn_mod.bfloat16,
        ttnn_mod.TILE_LAYOUT, device, ttnn_mod.DRAM_MEMORY_CONFIG)

    attn_q_cpu = (torch.rand(
        ATTN_ITER * Q_TILES_PER_ITER * 32, 32, dtype=torch.float32)
        * 0.2 - 0.1).to(torch.bfloat16)
    attn_q_tt = ttnn_mod.from_torch(
        attn_q_cpu, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG)

    attn_k_cpu = (torch.rand(
        K_CYCLE * 32, 32, dtype=torch.float32)
        * 0.2 - 0.1).to(torch.bfloat16)
    attn_k_tt = ttnn_mod.from_torch(
        attn_k_cpu, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG)

    attn_v_cpu = (torch.rand(
        V_CYCLE * 32, 32, dtype=torch.float32)
        * 0.2 - 0.1).to(torch.bfloat16)
    attn_v_tt = ttnn_mod.from_torch(
        attn_v_cpu, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG)

    attn_out_tt = ttnn_mod.allocate_tensor_on_device(
        ttnn_mod.Shape([ATTN_ITER * 32, 32]), ttnn_mod.bfloat16,
        ttnn_mod.TILE_LAYOUT, device, ttnn_mod.DRAM_MEMORY_CONFIG)

    L1_BASE = ttnn_mod.get_allocator_base_address(
        device, ttnn_mod.BufferType.L1)
    print(f"[host] L1_BASE=0x{L1_BASE:x}", flush=True)

    cbs = _make_cbs(ttnn_mod, L1_BASE)
    sems = _make_sems(ttnn_mod)
    kernels = []
    _add_gdn_kernels(ttnn_mod, device, out_dir, L1_BASE,
                     x_tt, gdn_out_tt, kernels)
    _add_attn_kernels(ttnn_mod, device, out_dir, L1_BASE,
                      attn_q_tt, attn_k_tt, attn_v_tt, attn_out_tt,
                      kernels)
    print(f"[host] {len(cbs)} CBs, {len(sems)} sems, "
          f"{len(kernels)} kernels", flush=True)

    pd = ttnn_mod.ProgramDescriptor(
        kernels=kernels, semaphores=sems, cbs=cbs)
    print("[host] launching generic_op", flush=True)
    import time
    t0 = time.monotonic()
    ttnn_mod.generic_op(
        [x_tt, attn_q_tt, attn_k_tt, attn_v_tt, gdn_out_tt, attn_out_tt], pd)
    ttnn_mod.synchronize_device(device)
    wall = time.monotonic() - t0
    print(f"[host] generic_op + sync returned in {wall:.3f}s", flush=True)

    gdn_out = ttnn_mod.to_torch(gdn_out_tt).float()
    attn_out = ttnn_mod.to_torch(attn_out_tt).float()
    print(f"[collect] gdn_out shape={tuple(gdn_out.shape)} "
          f"first_row[:4]={gdn_out[0, :4].tolist()} "
          f"abs_max={gdn_out.abs().max().item():.3e} "
          f"abs_mean={gdn_out.abs().mean().item():.3e}", flush=True)
    print(f"[collect] attn_out shape={tuple(attn_out.shape)} "
          f"first_row[:4]={attn_out[0, :4].tolist()} "
          f"abs_max={attn_out.abs().max().item():.3e} "
          f"abs_mean={attn_out.abs().mean().item():.3e}", flush=True)
    gdn_ok, gdn_max_abs, gdn_pcc, gdn_tol, gdn_fail_iter = _verify_gdn(
        torch, x_cpu, gdn_out)
    attn_ok, attn_max_abs, attn_pcc, attn_tol = _verify_attn(
        torch, attn_q_cpu, attn_out)
    print(f"[verify] gdn {'PASS' if gdn_ok else 'FAIL'} "
          f"max_abs={gdn_max_abs:.3e} tol={gdn_tol:.3e} "
          f"min_pcc={gdn_pcc:.6f}"
          + ("" if gdn_ok else f" fail_iter={gdn_fail_iter}"),
          flush=True)
    print(f"[verify] attn {'PASS' if attn_ok else 'FAIL'} "
          f"max_abs={attn_max_abs:.3e} tol={attn_tol:.3e} "
          f"pcc={attn_pcc:.6f}", flush=True)
    overall = gdn_ok and attn_ok
    print(f"[verify] overall={'PASS' if overall else 'FAIL'}", flush=True)
    return wall, len(kernels), overall


def _verify_gdn(torch, x_cpu, got):
    # M3 v2 closed form: qkvzba all-ones + conv/l2norm/rms chain collapses
    # each iter's output row to HIDDEN * silu(sum_x_iter). Tolerance mirrors
    # M3 v2's measured BF16 pipeline noise floor; a 1e-3 bar is not
    # reachable with 11 BF16 pack stages and must not be forced.
    xf = x_cpu.float()
    worst_max_abs = 0.0
    worst_tol = 0.0
    worst_pcc = 1.0
    fail_iter = -1
    pass_count = 0
    converge_iter = -1
    per_iter = []
    for i in range(GDN_ITER):
        row = i * 32
        sum_x = xf[row].sum()
        silu_sum = sum_x * torch.sigmoid(sum_x)
        ref_val = m3.HIDDEN * silu_sum
        ref = torch.full((m3.HIDDEN,), ref_val.item(),
                         dtype=torch.float32)
        g = got[row]
        max_abs = (g - ref).abs().max().item()
        pcc = (g @ ref / (g.norm() * ref.norm() + 1e-12)).item()
        ref_scale = max(abs(ref_val.item()), 1.0)
        tol = max(5e-2, 1.8e-2 * ref_scale)
        iter_ok = max_abs < tol and pcc > 0.999
        per_iter.append((iter_ok, max_abs, tol, pcc))
        if max_abs > worst_max_abs:
            worst_max_abs = max_abs
        if tol > worst_tol:
            worst_tol = tol
        if pcc < worst_pcc:
            worst_pcc = pcc
        if iter_ok:
            pass_count += 1
        elif fail_iter < 0:
            fail_iter = i
    # Tail convergence: first iter after which all remaining iters PASS.
    # Uninitialized s_recurrent L1 corrupts the recurrence until the
    # decay driven h-write settles, so this makes that boundary visible.
    for i in range(GDN_ITER):
        if all(per_iter[k][0] for k in range(i, GDN_ITER)):
            converge_iter = i
            break
    print(f"[verify] gdn per-iter pass={pass_count}/{GDN_ITER} "
          f"converge_iter={converge_iter}", flush=True)
    ok = fail_iter < 0
    return ok, worst_max_abs, worst_pcc, worst_tol, fail_iter


def _verify_attn(torch, attn_q_cpu, got):
    # Passthrough selection: qk picks src 0..1 from Q, softmax 0..1 from S,
    # pv t%2 from P, concat_heads t=0 only. Final tile 0 per iter is Q
    # tile 0, so attn_out row block i == attn_q_cpu rows [i*Q_rate*32:
    # i*Q_rate*32 + 32] of iter i.
    ref = torch.empty(ATTN_ITER * 32, 32, dtype=torch.float32)
    for i in range(ATTN_ITER):
        base = i * Q_TILES_PER_ITER * 32
        ref[i * 32:(i + 1) * 32] = attn_q_cpu[base:base + 32].float()
    diff = (got - ref).abs()
    max_abs = diff.max().item()
    numer = (got * ref).sum().item()
    denom = (got.norm() * ref.norm() + 1e-12).item()
    pcc = numer / denom
    # DST register retains BF16 values exactly, so pack cycles are lossless.
    tol = 1e-6
    ok = max_abs < tol and pcc > 0.9999
    return ok, max_abs, pcc, tol


def main():
    import ttnn
    import torch

    out_dir = os.environ.get("VERIFY_OUT_DIR") or tempfile.mkdtemp(
        prefix="m4_hw_1_")
    os.makedirs(out_dir, exist_ok=True)
    result = _emit_skeletons(out_dir)
    print(f"[gen] strategy + {len(result.cpp_paths)} cpp at {out_dir}",
          flush=True)
    m3._patch_passthrough(out_dir)
    m3._patch_qkvzba(out_dir)
    m3._patch_conv(out_dir)
    m3._patch_l2norm(out_dir)
    m3._patch_rms_norm_gated(out_dir)
    m3._patch_o_proj(out_dir)
    _patch_attn(out_dir)
    print("[gen] patched GDN (M3) + attn passthrough bodies",
          flush=True)

    device = ttnn.open_device(device_id=0)
    try:
        wall, n_kernels, overall = _run(ttnn, torch, device, out_dir)
    finally:
        ttnn.close_device(device)
    print(f"[done] launched {n_kernels} kernels, wall={wall:.3f}s "
          f"(gdn_iter={GDN_ITER} attn_iter={ATTN_ITER}) "
          f"verify={'PASS' if overall else 'FAIL'}", flush=True)
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
