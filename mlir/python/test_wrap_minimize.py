"""Parametric wrap-bug minimizer.

Builds a straight-line chain: reader -> w0 -> w1 -> ... -> w(N-1) -> writer
on cores (1,1), (1,2), ... (1,N+2). Every compute kernel is pure
passthrough. Vary chain length N and iteration count ITERS; the writer
places tile i at output row i*32, so any wrap reorders or drops tiles
visibly.

Env:
    WRAP_N      number of intermediate worker nodes (default 1)
    WRAP_ITERS  iteration count            (default 8)

Writes PASS/FAIL per iter and a single all_iters_pass line.
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate
from tt_pk.params import MeshParams, RoleCount, StrategyParams
from tt_pk.problem import (AnalysisProblem, MeshSpec, WeightRingSpec)
from tt_pk.qwen36 import bh_p150_hardware, qwen36_27b_layer
from tt_pk.qwen36_topology import Topology, TopologyNode


N = int(os.environ.get("WRAP_N", "1"))
ITERS = int(os.environ.get("WRAP_ITERS", "8"))
TILE_BYTES = 2112
HIDDEN = 32  # one tile wide
BI_STREAM_BASE = 0  # consecutive stream ids
SEM_FWD = 0
SEM_BACK = 1


def _node_names():
    worker_names = [f"w{i}" for i in range(N)]
    return ["reader"] + worker_names + ["writer"]


def _stream_names():
    # N+1 streams between N+2 nodes.
    return [f"s{i}" for i in range(N + 1)]


def _build_topology():
    nodes = []
    streams = _stream_names()
    nodes.append(TopologyNode("reader", "streamer", (), (streams[0],)))
    for i in range(N):
        nodes.append(TopologyNode(
            f"w{i}", "worker", (streams[i],), (streams[i + 1],)))
    nodes.append(TopologyNode(
        "writer", "tail", (streams[N],), ()))
    return Topology(name="wrap_min", nodes=tuple(nodes))


def _node_coord(name):
    names = _node_names()
    idx = names.index(name)
    return (1, 1 + idx)  # (x=1, y=1..N+2)


def _emit_skeletons(out_dir):
    prob = AnalysisProblem(
        model_name="wrap_min",
        layer=qwen36_27b_layer(),
        hardware=bh_p150_hardware(),
        mesh=MeshSpec(tp_axis=1),
        weight_rings=(),
        state_buffers=(),
    )
    params = StrategyParams(
        workers=1, fanin=1,
        roles=RoleCount(streamer=1, worker=N, tail=1),
        mesh=MeshParams(tp_axis=1),
    )
    return generate(prob, _build_topology(), params, out_dir)


_GAP_MARK = "        // ===== Agent compute here =====\n        // ===== end =====\n"

_PASSTHROUGH_INCLUDES = (
    '#include "api/compute/tile_move_copy.h"\n'
    '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
)


def _patch_passthrough(out_dir):
    streams = _stream_names()
    for i in range(N):
        in_cb = f"cb_{streams[i]}"
        out_cb = f"cb_{streams[i + 1]}"
        body = (
            "        tile_regs_acquire();\n"
            f"        reconfig_data_format_srca({in_cb});\n"
            f"        copy_init({in_cb});\n"
            f"        copy_tile({in_cb}, 0, 0);\n"
            "        tile_regs_commit();\n"
            "        tile_regs_wait();\n"
            f"        pack_tile(0, {out_cb});\n"
            "        tile_regs_release();\n"
        )
        pre_loop = f"    compute_kernel_hw_startup({in_cb}, {out_cb});\n"
        path = os.path.join(out_dir, f"w{i}_compute.cpp")
        src = open(path).read()
        assert _GAP_MARK in src, f"compute gap not found in {path}"
        src = src.replace(
            '#include "api/compute/eltwise_unary/eltwise_unary.h"\n',
            '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
            + _PASSTHROUGH_INCLUDES + "\n",
        )
        src = src.replace(
            "    for (uint32_t i = 0; i < iters; i++) {\n",
            pre_loop + "    for (uint32_t i = 0; i < iters; i++) {\n",
        )
        src = src.replace(_GAP_MARK, body)
        with open(path, "w") as f:
            f.write(src)


def _make_core_set(ttnn_mod, name):
    x, y = _node_coord(name)
    return ttnn_mod.CoreRangeSet([
        ttnn_mod.CoreRange(
            ttnn_mod.CoreCoord(x, y), ttnn_mod.CoreCoord(x, y))])


def _make_cbs(ttnn_mod, L1_BASE):
    streams = _stream_names()
    cbs = []
    # reader has out stream s0
    # w_i has in s_i, out s_{i+1}
    # writer has in s_N
    # cb_offset per node tracked separately
    for node in _node_names():
        crs = _make_core_set(ttnn_mod, node)
        local_streams = []
        if node == "reader":
            local_streams = [streams[0]]
        elif node == "writer":
            local_streams = [streams[N]]
        else:
            i = int(node[1:])
            local_streams = [streams[i], streams[i + 1]]
        local_streams = sorted(set(local_streams),
                               key=lambda s: int(s[1:]))
        off = 0
        for sname in local_streams:
            bi = BI_STREAM_BASE + int(sname[1:])
            fmt = ttnn_mod.CBFormatDescriptor(
                buffer_index=bi, data_format=ttnn_mod.bfloat16,
                page_size=TILE_BYTES)
            cb = ttnn_mod.CBDescriptor(
                total_size=2 * TILE_BYTES,
                core_ranges=crs,
                format_descriptors=[fmt],
            )
            cb.address_offset = L1_BASE + off
            cbs.append(cb)
            off += 2 * TILE_BYTES
    return cbs


def _cb_offset_on(node, stream_name):
    streams = _stream_names()
    if node == "reader":
        local = [streams[0]]
    elif node == "writer":
        local = [streams[N]]
    else:
        i = int(node[1:])
        local = [streams[i], streams[i + 1]]
    local = sorted(set(local), key=lambda s: int(s[1:]))
    off = 0
    for s in local:
        if s == stream_name:
            return off
        off += 2 * TILE_BYTES
    raise KeyError(stream_name)


def _make_sems(ttnn_mod):
    """Each hop has SEM_FWD on dst-side, SEM_BACK on src-side."""
    streams = _stream_names()
    sems = []
    # fwd: at destination (w0, w1, ..., writer)
    for i, s in enumerate(streams):
        if i < N:
            dst = f"w{i}"
        else:
            dst = "writer"
        crs = _make_core_set(ttnn_mod, dst)
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=SEM_FWD, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    # back: at source (reader, w0, w1, ..., w{N-1})
    for i, s in enumerate(streams):
        if i == 0:
            src = "reader"
        else:
            src = f"w{i - 1}"
        crs = _make_core_set(ttnn_mod, src)
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=SEM_BACK, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    return sems


def _producer_noc(device, ttnn_mod, name):
    x, y = _node_coord(name)
    return device.worker_core_from_logical_core(ttnn_mod.CoreCoord(x, y))


def _consumer_noc(device, ttnn_mod, name):
    return _producer_noc(device, ttnn_mod, name)


def _make_kernels(ttnn_mod, device, out_dir, L1_BASE, in_tt, out_tt):
    streams = _stream_names()

    def kpath(name):
        return os.path.join(out_dir, name)

    kernels = []

    # reader (streamer): produces streams[0] to w0
    in_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(in_tt).get_compile_time_args())
    reader_crs = _make_core_set(ttnn_mod, "reader")
    dst = "w0" if N > 0 else "writer"
    dst_noc = _consumer_noc(device, ttnn_mod, dst)
    reader_rt = ttnn_mod.RuntimeArgs()
    rx, ry = _node_coord("reader")
    reader_rt[rx][ry] = [
        in_tt.buffer_address(),
        dst_noc.x, dst_noc.y,
        L1_BASE + _cb_offset_on(dst, streams[0]),
        SEM_FWD,
        0,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("reader_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=reader_crs,
        compile_time_args=[ITERS, BI_STREAM_BASE + 0, SEM_BACK,
                           *in_accessor_ct],
        runtime_args=reader_rt,
        config=ttnn_mod.ReaderConfigDescriptor(),
    ))

    # workers w0..w{N-1}: brisc, ncrisc, compute
    for i in range(N):
        node = f"w{i}"
        in_stream = streams[i]
        out_stream = streams[i + 1]
        src = "reader" if i == 0 else f"w{i - 1}"
        dst = f"w{i + 1}" if i < N - 1 else "writer"
        crs = _make_core_set(ttnn_mod, node)
        nx, ny = _node_coord(node)

        # BRISC
        src_noc = _producer_noc(device, ttnn_mod, src)
        brisc_rt = ttnn_mod.RuntimeArgs()
        brisc_rt[nx][ny] = [src_noc.x, src_noc.y]
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_brisc.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[ITERS, BI_STREAM_BASE + i, SEM_FWD, SEM_BACK],
            runtime_args=brisc_rt,
            config=ttnn_mod.ReaderConfigDescriptor(),
        ))
        # NCRISC
        dst_noc = _consumer_noc(device, ttnn_mod, dst)
        ncrisc_rt = ttnn_mod.RuntimeArgs()
        ncrisc_rt[nx][ny] = [
            dst_noc.x, dst_noc.y,
            L1_BASE + _cb_offset_on(dst, out_stream),
            SEM_FWD,
        ]
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_ncrisc.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[ITERS, BI_STREAM_BASE + i + 1, SEM_BACK],
            runtime_args=ncrisc_rt,
            config=ttnn_mod.WriterConfigDescriptor(),
        ))
        # COMPUTE
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_compute.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=[
                ITERS, BI_STREAM_BASE + i, BI_STREAM_BASE + i + 1],
            runtime_args=ttnn_mod.RuntimeArgs(),
            config=ttnn_mod.ComputeConfigDescriptor(),
        ))

    # writer (tail): consumes streams[N] from w{N-1}
    out_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(out_tt).get_compile_time_args())
    writer_crs = _make_core_set(ttnn_mod, "writer")
    src = f"w{N - 1}" if N > 0 else "reader"
    src_noc = _producer_noc(device, ttnn_mod, src)
    writer_rt = ttnn_mod.RuntimeArgs()
    wx, wy = _node_coord("writer")
    writer_rt[wx][wy] = [
        out_tt.buffer_address(),
        0,
        src_noc.x, src_noc.y,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("writer_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=writer_crs,
        compile_time_args=[ITERS, BI_STREAM_BASE + N, SEM_FWD, SEM_BACK,
                           *out_accessor_ct],
        runtime_args=writer_rt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))
    return kernels


def _run(ttnn_mod, torch, device, out_dir):
    torch.manual_seed(0)
    x_cpu = torch.zeros(ITERS * 32, HIDDEN, dtype=torch.bfloat16)
    for i in range(ITERS):
        # Row i*32: constant unique per iter (e.g. iter 0 => +1.0, etc.)
        x_cpu[i * 32] = torch.full(
            (HIDDEN,), float(i + 1), dtype=torch.bfloat16)
    in_tt = ttnn_mod.from_torch(
        x_cpu, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG)
    out_tt = ttnn_mod.allocate_tensor_on_device(
        ttnn_mod.Shape([ITERS * 32, HIDDEN]), ttnn_mod.bfloat16,
        ttnn_mod.TILE_LAYOUT, device, ttnn_mod.DRAM_MEMORY_CONFIG)

    L1_BASE = ttnn_mod.get_allocator_base_address(
        device, ttnn_mod.BufferType.L1)
    cbs = _make_cbs(ttnn_mod, L1_BASE)
    sems = _make_sems(ttnn_mod)
    kernels = _make_kernels(
        ttnn_mod, device, out_dir, L1_BASE, in_tt, out_tt)
    print(f"[host] N={N} ITERS={ITERS} cbs={len(cbs)} sems={len(sems)} "
          f"kernels={len(kernels)}", flush=True)

    pd = ttnn_mod.ProgramDescriptor(
        kernels=kernels, semaphores=sems, cbs=cbs)
    ttnn_mod.generic_op([in_tt, out_tt], pd)
    ttnn_mod.synchronize_device(device)

    got = ttnn_mod.to_torch(out_tt).float()
    all_pass = True
    for i in range(ITERS):
        row = i * 32
        val = got[row, 0].item()
        expected = float(i + 1)
        ok = abs(val - expected) < 1e-3
        mark = "PASS" if ok else "FAIL"
        print(f"[verify] iter={i} expected={expected} got={val:.4f} {mark}")
        if not ok:
            all_pass = False
    print(f"[verify] N={N} ITERS={ITERS} all_iters_pass={all_pass}")


def main():
    import ttnn
    import torch

    out_dir = os.environ.get("VERIFY_OUT_DIR") or tempfile.mkdtemp(
        prefix="wrap_min_")
    os.makedirs(out_dir, exist_ok=True)
    result = _emit_skeletons(out_dir)
    print(f"[gen] {len(result.cpp_paths)} cpp at {out_dir}", flush=True)
    _patch_passthrough(out_dir)
    device = ttnn.open_device(device_id=0)
    try:
        _run(ttnn, torch, device, out_dir)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
