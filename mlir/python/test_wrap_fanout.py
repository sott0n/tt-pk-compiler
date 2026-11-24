"""Parametric wrap-bug minimizer: fan-out axis.

Topology: reader -> producer -> F consumers -> writer.
Producer fans out to F downstream workers (identical passthrough),
each writes its own stream to the writer. Writer concatenates them row
by row (iter i writes F rows: rows i*F..i*F+F-1).

Env:
    WRAP_FANOUT F     fan-out at producer   (default 2)
    WRAP_ITERS  I     iteration count        (default 8)

Each consumer is a straight passthrough on its own stream. The producer
packs the same source tile into F destination CBs with F sem_inc calls.
A single writer concatenates by reading F sems in order per iter.

Grid: reader (1,1), producer (1,2), consumers (1,3..1,3+F-1),
      writer (2,1).
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate
from tt_pk.params import MeshParams, RoleCount, StrategyParams
from tt_pk.problem import (AnalysisProblem, MeshSpec)
from tt_pk.qwen36 import bh_p150_hardware, qwen36_27b_layer
from tt_pk.qwen36_topology import Topology, TopologyNode


F = int(os.environ.get("WRAP_FANOUT", "2"))
ITERS = int(os.environ.get("WRAP_ITERS", "8"))
TILE_BYTES = 2112
HIDDEN = 32
SEM_FWD = 0


def _consumer_names():
    return [f"c{i}" for i in range(F)]


def _producer_stream():
    return "x"


def _fanout_streams():
    return [f"f{i}" for i in range(F)]


def _final_streams():
    return [f"o{i}" for i in range(F)]


def _node_coord(name):
    if name == "reader":
        return (1, 1)
    if name == "producer":
        return (1, 2)
    if name.startswith("c"):
        idx = int(name[1:])
        return (1, 3 + idx)
    if name == "merge":
        return (2, 1)
    if name == "writer":
        return (2, 2)
    raise KeyError(name)


def _build_topology():
    nodes = []
    nodes.append(TopologyNode("reader", "streamer", (), ("x",)))
    nodes.append(TopologyNode(
        "producer", "worker", ("x",),
        tuple(f"f{i}" for i in range(F))))
    for i in range(F):
        nodes.append(TopologyNode(
            f"c{i}", "worker", (f"f{i}",), (f"o{i}",)))
    # Writer (tail) in this compiler model only has one input stream.
    # Give it one stream by adding a merger worker that collapses F -> 1.
    nodes.append(TopologyNode(
        "merge", "worker",
        tuple(f"o{i}" for i in range(F)), ("final",)))
    nodes.append(TopologyNode("writer", "tail", ("final",), ()))
    return Topology(name="wrap_fanout", nodes=tuple(nodes))


def _stream_bi(name):
    table = {}
    table["x"] = 0
    for i in range(F):
        table[f"f{i}"] = 1 + i
    for i in range(F):
        table[f"o{i}"] = 1 + F + i
    table["final"] = 1 + 2 * F
    return table[name]


def _emit_skeletons(out_dir):
    prob = AnalysisProblem(
        model_name="wrap_fanout",
        layer=qwen36_27b_layer(),
        hardware=bh_p150_hardware(),
        mesh=MeshSpec(tp_axis=1),
        weight_rings=(),
        state_buffers=(),
    )
    params = StrategyParams(
        workers=1, fanin=1,
        roles=RoleCount(streamer=1, worker=F + 2, tail=1),
        mesh=MeshParams(tp_axis=1),
    )
    return generate(prob, _build_topology(), params, out_dir)


_GAP_MARK = "        // ===== Agent compute here =====\n        // ===== end =====\n"

_PASSTHROUGH_INCLUDES = (
    '#include "api/compute/tile_move_copy.h"\n'
    '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
)


def _patch_body(path, extra_includes, pre_loop, body):
    src = open(path).read()
    assert _GAP_MARK in src, f"compute gap not found in {path}"
    src = src.replace(
        '#include "api/compute/eltwise_unary/eltwise_unary.h"\n',
        '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
        + extra_includes + "\n",
    )
    src = src.replace(
        "    for (uint32_t i = 0; i < iters; i++) {\n",
        pre_loop + "    for (uint32_t i = 0; i < iters; i++) {\n",
    )
    src = src.replace(_GAP_MARK, body)
    with open(path, "w") as f:
        f.write(src)


def _patch_producer(out_dir):
    # producer: F packs of same tile into F out CBs
    out_cbs = [f"cb_f{i}" for i in range(F)]
    body_parts = []
    for ocb in out_cbs:
        body_parts.extend([
            "        tile_regs_acquire();\n",
            "        reconfig_data_format_srca(cb_x);\n",
            "        copy_init(cb_x);\n",
            "        copy_tile(cb_x, 0, 0);\n",
            "        tile_regs_commit();\n",
            "        tile_regs_wait();\n",
            f"        pack_tile(0, {ocb});\n",
            "        tile_regs_release();\n",
        ])
    body = "".join(body_parts)
    pre_loop = (
        f"    compute_kernel_hw_startup(cb_x, cb_x, {out_cbs[0]});\n"
    )
    _patch_body(
        os.path.join(out_dir, "producer_compute.cpp"),
        extra_includes=_PASSTHROUGH_INCLUDES,
        pre_loop=pre_loop, body=body)


def _patch_consumer(out_dir, i):
    in_cb = f"cb_f{i}"
    out_cb = f"cb_o{i}"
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
    _patch_body(
        os.path.join(out_dir, f"c{i}_compute.cpp"),
        extra_includes=_PASSTHROUGH_INCLUDES,
        pre_loop=pre_loop, body=body)


def _patch_merge(out_dir):
    # merge: pack cb_o0 to cb_final (first input only; ignore rest)
    # This exercises the fan-in sem receive path for F inputs.
    body = (
        "        tile_regs_acquire();\n"
        "        reconfig_data_format_srca(cb_o0);\n"
        "        copy_init(cb_o0);\n"
        "        copy_tile(cb_o0, 0, 0);\n"
        "        tile_regs_commit();\n"
        "        tile_regs_wait();\n"
        "        pack_tile(0, cb_final);\n"
        "        tile_regs_release();\n"
    )
    pre_loop = "    compute_kernel_hw_startup(cb_o0, cb_final);\n"
    _patch_body(
        os.path.join(out_dir, "merge_compute.cpp"),
        extra_includes=_PASSTHROUGH_INCLUDES,
        pre_loop=pre_loop, body=body)


def _patch_all(out_dir):
    _patch_producer(out_dir)
    for i in range(F):
        _patch_consumer(out_dir, i)
    _patch_merge(out_dir)


def _make_core_set(ttnn_mod, name):
    x, y = _node_coord(name)
    return ttnn_mod.CoreRangeSet([
        ttnn_mod.CoreRange(
            ttnn_mod.CoreCoord(x, y), ttnn_mod.CoreCoord(x, y))])


# Per-node CB layout maps.
def _node_streams(node):
    if node == "reader":
        return ["x"]
    if node == "producer":
        return ["x"] + [f"f{i}" for i in range(F)]
    if node.startswith("c"):
        i = int(node[1:])
        return [f"f{i}", f"o{i}"]
    if node == "merge":
        return [f"o{i}" for i in range(F)] + ["final"]
    if node == "writer":
        return ["final"]
    raise KeyError(node)


def _cb_offset_on(node, stream):
    locals_ = sorted(_node_streams(node), key=_stream_bi)
    off = 0
    for s in locals_:
        if s == stream:
            return off
        off += 2 * TILE_BYTES
    raise KeyError(stream)


def _make_cbs(ttnn_mod, L1_BASE):
    cbs = []
    for node in ["reader", "producer"] + _consumer_names() + ["merge", "writer"]:
        crs = _make_core_set(ttnn_mod, node)
        off = 0
        for s in sorted(_node_streams(node), key=_stream_bi):
            bi = _stream_bi(s)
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


def _make_sems(ttnn_mod):
    # Owner map: SEM_FWD on each destination for each hop.
    # Separate id per owner. Use one id per owner (local id 0).
    SEM_BACK = 1
    sems = []
    # Hop reader -> producer: fwd on producer, back on reader
    for owner in ["producer", "reader"]:
        crs = _make_core_set(ttnn_mod, owner)
        sid = SEM_FWD if owner == "producer" else SEM_BACK
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=sid, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    # Hops producer -> each c{i}: fwd on c{i}, back on producer
    for i in range(F):
        crs = _make_core_set(ttnn_mod, f"c{i}")
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=SEM_FWD, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    # Producer back-sems: one per fan-out (ids 1..F)
    crs = _make_core_set(ttnn_mod, "producer")
    for i in range(F):
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=SEM_BACK + i, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    # Hops c{i} -> merge: fwd on merge (ids 0..F-1), back on c{i}
    for i in range(F):
        crs = _make_core_set(ttnn_mod, "merge")
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=i, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    for i in range(F):
        crs = _make_core_set(ttnn_mod, f"c{i}")
        sems.append(ttnn_mod.SemaphoreDescriptor(
            id=SEM_BACK, core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs, initial_value=0))
    # Hop merge -> writer: fwd on writer, back on merge
    crs = _make_core_set(ttnn_mod, "writer")
    sems.append(ttnn_mod.SemaphoreDescriptor(
        id=SEM_FWD, core_type=ttnn_mod.CoreType.WORKER,
        core_ranges=crs, initial_value=0))
    crs = _make_core_set(ttnn_mod, "merge")
    sems.append(ttnn_mod.SemaphoreDescriptor(
        id=F, core_type=ttnn_mod.CoreType.WORKER,
        core_ranges=crs, initial_value=0))
    return sems


def _noc(device, ttnn_mod, name):
    x, y = _node_coord(name)
    return device.worker_core_from_logical_core(ttnn_mod.CoreCoord(x, y))


def _make_kernels(ttnn_mod, device, out_dir, L1_BASE, in_tt, out_tt):
    def kpath(name):
        return os.path.join(out_dir, name)

    kernels = []
    SEM_BACK = 1

    # reader (streamer): produces x to producer
    in_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(in_tt).get_compile_time_args())
    rcrs = _make_core_set(ttnn_mod, "reader")
    pnoc = _noc(device, ttnn_mod, "producer")
    rrt = ttnn_mod.RuntimeArgs()
    rx, ry = _node_coord("reader")
    rrt[rx][ry] = [
        in_tt.buffer_address(), pnoc.x, pnoc.y,
        L1_BASE + _cb_offset_on("producer", "x"),
        SEM_FWD, 0,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("reader_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=rcrs,
        compile_time_args=[ITERS, _stream_bi("x"), SEM_BACK,
                           *in_accessor_ct],
        runtime_args=rrt,
        config=ttnn_mod.ReaderConfigDescriptor(),
    ))

    # producer: BRISC (receives x from reader), NCRISC (sends f{i} to c{i}), COMPUTE
    pcrs = _make_core_set(ttnn_mod, "producer")
    px, py = _node_coord("producer")
    # BRISC: expects [iters, cb_x, SEM_FWD, SEM_BACK_at_reader_owner=SEM_BACK]
    rnoc = _noc(device, ttnn_mod, "reader")
    brt = ttnn_mod.RuntimeArgs()
    brt[px][py] = [rnoc.x, rnoc.y]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("producer_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=pcrs,
        compile_time_args=[ITERS, _stream_bi("x"), SEM_FWD, SEM_BACK],
        runtime_args=brt,
        config=ttnn_mod.ReaderConfigDescriptor(),
    ))
    # NCRISC: sends f0..f{F-1} to c0..c{F-1}
    # CT: iters, (cb_fi, sem_back_i)*F
    ct = [ITERS]
    for i in range(F):
        ct.extend([_stream_bi(f"f{i}"), SEM_BACK + i])
    # RT: (dest_x, dest_y, dest_cb_addr, dest_sem_id)*F
    nrt = ttnn_mod.RuntimeArgs()
    rt_vals = []
    for i in range(F):
        cnoc = _noc(device, ttnn_mod, f"c{i}")
        rt_vals.extend([
            cnoc.x, cnoc.y,
            L1_BASE + _cb_offset_on(f"c{i}", f"f{i}"),
            SEM_FWD,
        ])
    nrt[px][py] = rt_vals
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("producer_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=pcrs,
        compile_time_args=ct,
        runtime_args=nrt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))
    # COMPUTE: in cb_x, out cb_f0..cb_f{F-1}
    cct = [ITERS, _stream_bi("x")]
    for i in range(F):
        cct.append(_stream_bi(f"f{i}"))
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("producer_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=pcrs,
        compile_time_args=cct,
        runtime_args=ttnn_mod.RuntimeArgs(),
        config=ttnn_mod.ComputeConfigDescriptor(),
    ))

    # consumers c{i}: BRISC, NCRISC, COMPUTE
    for i in range(F):
        node = f"c{i}"
        ccrs = _make_core_set(ttnn_mod, node)
        cx, cy = _node_coord(node)
        # BRISC: receives f{i} from producer
        src_noc = _noc(device, ttnn_mod, "producer")
        brt = ttnn_mod.RuntimeArgs()
        brt[cx][cy] = [src_noc.x, src_noc.y]
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_brisc.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ccrs,
            compile_time_args=[ITERS, _stream_bi(f"f{i}"), SEM_FWD,
                               SEM_BACK + i],
            runtime_args=brt,
            config=ttnn_mod.ReaderConfigDescriptor(),
        ))
        # NCRISC: sends o{i} to merge (merge's fwd sem id = i)
        mnoc = _noc(device, ttnn_mod, "merge")
        nrt = ttnn_mod.RuntimeArgs()
        nrt[cx][cy] = [
            mnoc.x, mnoc.y,
            L1_BASE + _cb_offset_on("merge", f"o{i}"),
            i,
        ]
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_ncrisc.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ccrs,
            compile_time_args=[ITERS, _stream_bi(f"o{i}"), SEM_BACK],
            runtime_args=nrt,
            config=ttnn_mod.WriterConfigDescriptor(),
        ))
        # COMPUTE
        kernels.append(ttnn_mod.KernelDescriptor(
            kernel_source=kpath(f"{node}_compute.cpp"),
            source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ccrs,
            compile_time_args=[ITERS, _stream_bi(f"f{i}"),
                               _stream_bi(f"o{i}")],
            runtime_args=ttnn_mod.RuntimeArgs(),
            config=ttnn_mod.ComputeConfigDescriptor(),
        ))

    # merge: BRISC (receives F o{i}), NCRISC (sends final to writer),
    # COMPUTE (packs cb_o0 to cb_final)
    mcrs = _make_core_set(ttnn_mod, "merge")
    mx, my = _node_coord("merge")
    bct = [ITERS]
    for i in range(F):
        bct.extend([_stream_bi(f"o{i}"), i, SEM_BACK])
    brt = ttnn_mod.RuntimeArgs()
    rt_vals = []
    for i in range(F):
        src_noc = _noc(device, ttnn_mod, f"c{i}")
        rt_vals.extend([src_noc.x, src_noc.y])
    brt[mx][my] = rt_vals
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("merge_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=mcrs,
        compile_time_args=bct,
        runtime_args=brt,
        config=ttnn_mod.ReaderConfigDescriptor(),
    ))
    wnoc = _noc(device, ttnn_mod, "writer")
    nrt = ttnn_mod.RuntimeArgs()
    nrt[mx][my] = [
        wnoc.x, wnoc.y,
        L1_BASE + _cb_offset_on("writer", "final"),
        SEM_FWD,
    ]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("merge_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=mcrs,
        compile_time_args=[ITERS, _stream_bi("final"), F],
        runtime_args=nrt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))
    cct = [ITERS]
    for i in range(F):
        cct.append(_stream_bi(f"o{i}"))
    cct.append(_stream_bi("final"))
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("merge_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=mcrs,
        compile_time_args=cct,
        runtime_args=ttnn_mod.RuntimeArgs(),
        config=ttnn_mod.ComputeConfigDescriptor(),
    ))

    # writer (tail): consumes final from merge
    out_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(out_tt).get_compile_time_args())
    wcrs = _make_core_set(ttnn_mod, "writer")
    src_noc = _noc(device, ttnn_mod, "merge")
    wrt = ttnn_mod.RuntimeArgs()
    wx, wy = _node_coord("writer")
    wrt[wx][wy] = [out_tt.buffer_address(), 0, src_noc.x, src_noc.y]
    kernels.append(ttnn_mod.KernelDescriptor(
        kernel_source=kpath("writer_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=wcrs,
        compile_time_args=[ITERS, _stream_bi("final"), SEM_FWD, F,
                           *out_accessor_ct],
        runtime_args=wrt,
        config=ttnn_mod.WriterConfigDescriptor(),
    ))

    return kernels


def _run(ttnn_mod, torch, device, out_dir):
    torch.manual_seed(0)
    x_cpu = torch.zeros(ITERS * 32, HIDDEN, dtype=torch.bfloat16)
    for i in range(ITERS):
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
    print(f"[host] F={F} ITERS={ITERS} cbs={len(cbs)} sems={len(sems)} "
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
    print(f"[verify] F={F} ITERS={ITERS} all_iters_pass={all_pass}")


def main():
    import ttnn
    import torch
    out_dir = os.environ.get("VERIFY_OUT_DIR") or tempfile.mkdtemp(
        prefix="wrap_fanout_")
    os.makedirs(out_dir, exist_ok=True)
    result = _emit_skeletons(out_dir)
    print(f"[gen] {len(result.cpp_paths)} cpp at {out_dir}", flush=True)
    _patch_all(out_dir)
    device = ttnn.open_device(device_id=0)
    try:
        _run(ttnn, torch, device, out_dir)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
