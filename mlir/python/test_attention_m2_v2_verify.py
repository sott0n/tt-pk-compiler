"""M2 agent-side via v2 compiler on a 1x4 BH p150 mesh.

Same topology as M1 but each die owns 8 heads / 2 kv_heads (1/4 of the
layer). Q/K/V are sharded across dies on the heads axis via
ttnn.shard_tensor_to_mesh_mapper; per-die outputs are gathered with
ttnn.concat_mesh_to_tensor.

Scale 1/sqrt(HD) folded into Q host-side (tt-qwen-resident convention).
"""

import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate
from tt_pk.params import MeshParams, RoleCount, StrategyParams
from tt_pk.problem import AnalysisProblem, MeshSpec
from tt_pk.qwen36 import bh_p150_hardware, qwen36_27b_layer
from tt_pk.qwen36_topology import attention_topology


HEAD_DIM = 128
NUM_HEADS_TOTAL = 32
NUM_KV_HEADS_TOTAL = 8
GQA_RATIO = NUM_HEADS_TOTAL // NUM_KV_HEADS_TOTAL
HIDDEN_TOTAL = NUM_HEADS_TOTAL * HEAD_DIM
KV_DIM_TOTAL = NUM_KV_HEADS_TOTAL * HEAD_DIM
HD_TILES = HEAD_DIM // 32
L = 2
SEQ_Q = 32
SEQ_K = L * 32

MESH_SHAPE = (1, 4)
NUM_DIES = MESH_SHAPE[0] * MESH_SHAPE[1]

# Each die owns 1/NUM_DIES of the heads. Same 8 cores per role as M1, so
# HEADS_PER_CORE collapses to 1 (each worker core processes one head).
NUM_HEADS = NUM_HEADS_TOTAL // NUM_DIES
NUM_KV_HEADS = NUM_KV_HEADS_TOTAL // NUM_DIES
HIDDEN = NUM_HEADS * HEAD_DIM
KV_DIM = NUM_KV_HEADS * HEAD_DIM

NUM_CORES_PER_ROLE = 8
HEADS_PER_CORE = NUM_HEADS // NUM_CORES_PER_ROLE


# Each worker core owns HEADS_PER_CORE heads. One compute iter = one head:
# qk emits L S tiles, softmax produces L P tiles from them, pv emits
# HD_TILES O tiles. matmul tile indices below assume the reader pushes
# tiles in the per-head layout (Q head-major, K/V as
# [kv_heads, seq_k, head_dim] flattened).
_QK_COMPUTE_BODY = r"""
        matmul_init(cb_q, cb_k, 1);
        tile_regs_acquire();
        for (uint32_t nt = 0; nt < 2; ++nt) {
            for (uint32_t kt = 0; kt < 4; ++kt) {
                matmul_tiles(cb_q, cb_k, kt, nt * 4 + kt, nt);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s);
        pack_tile(1, cb_s);
        tile_regs_release();
"""


_SOFTMAX_COMPUTE_BODY = r"""
        tile_regs_acquire();
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, cb_max);
        for (uint32_t i = 0; i < 2; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, i, 0, 0);
        }
        reduce_uninit();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_max);
        tile_regs_release();
        cb_push_back(cb_max, 1);
        cb_wait_front(cb_max, 1);

        for (uint32_t i = 0; i < 2; ++i) {
            tile_regs_acquire();
            sub_bcast_cols_init(cb_s, cb_max);
            sub_tiles_bcast<BroadcastType::COL>(cb_s, cb_max, i, 0, 0);
            exp_tile_init<false>();
            exp_tile<false>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_exps);
            tile_regs_release();
            cb_push_back(cb_exps, 1);
        }
        cb_wait_front(cb_exps, 2);

        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exps, cb_scaler, cb_sum);
        for (uint32_t i = 0; i < 2; ++i) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exps, cb_scaler, i, 0, 0);
        }
        reduce_uninit();
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sum);
        tile_regs_release();
        cb_push_back(cb_sum, 1);
        cb_wait_front(cb_sum, 1);

        for (uint32_t i = 0; i < 2; ++i) {
            tile_regs_acquire();
            mul_bcast_cols_init(cb_exps, cb_sum);
            mul_tiles_bcast<BroadcastType::COL>(cb_exps, cb_sum, i, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p);
            tile_regs_release();
        }

        cb_pop_front(cb_max, 1);
        cb_pop_front(cb_exps, 2);
        cb_pop_front(cb_sum, 1);
"""


_PV_COMPUTE_BODY = r"""
        matmul_init(cb_p, cb_v);
        tile_regs_acquire();
        for (uint32_t nt = 0; nt < 4; ++nt) {
            for (uint32_t kt = 0; kt < 2; ++kt) {
                matmul_tiles(cb_p, cb_v, kt, kt * 4 + nt, nt);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_o);
        pack_tile(1, cb_o);
        pack_tile(2, cb_o);
        pack_tile(3, cb_o);
        tile_regs_release();
"""


_CONCAT_COMPUTE_BODY = r"""
        tile_regs_acquire();
        copy_tile_init(cb_o);
        copy_tile(cb_o, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_attn);
        tile_regs_release();
"""


_GAP_MARK = (
    "        // ===== Agent compute here =====\n"
    "        // ===== end =====\n"
)


_SOFTMAX_INCLUDES = r"""
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
"""


_MATMUL_INCLUDES = r"""
#include "api/compute/matmul.h"
"""


_SCALER_INIT = r"""
    cb_reserve_back(cb_scaler, 1);
    {
        uint32_t addr = get_write_ptr(cb_scaler);
        volatile tt_l1_ptr uint16_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
        for (uint32_t i = 0; i < 1024; ++i) p[i] = 0;
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t base = k << 8;
            for (uint32_t j = 0; j < 16; ++j) p[base + j] = 0x3F80;
        }
    }
    cb_push_back(cb_scaler, 1);
    cb_wait_front(cb_scaler, 1);
"""


def _patch_cpp(path, extra_includes, extra_ct_args, pre_loop, body):
    """Insert extra includes, CT args, pre-loop init and compute body."""
    src = open(path).read()
    assert _GAP_MARK in src, f"compute gap not found in {path}"
    if extra_includes:
        src = src.replace(
            '#include "api/compute/eltwise_unary/eltwise_unary.h"\n',
            '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
            + extra_includes.strip() + "\n",
        )
    if extra_ct_args:
        src = src.replace(
            "    for (uint32_t i = 0; i < iters; i++) {\n",
            extra_ct_args + "\n"
            + pre_loop
            + "    for (uint32_t i = 0; i < iters; i++) {\n",
        )
    elif pre_loop:
        src = src.replace(
            "    for (uint32_t i = 0; i < iters; i++) {\n",
            pre_loop
            + "    for (uint32_t i = 0; i < iters; i++) {\n",
        )
    src = src.replace(_GAP_MARK, body)
    with open(path, "w") as f:
        f.write(src)


def _emit_skeletons(out_dir):
    prob = AnalysisProblem(
        model_name="qwen36_27b",
        layer=qwen36_27b_layer(),
        hardware=bh_p150_hardware(),
        mesh=MeshSpec(tp_axis=NUM_DIES),
    )
    # Per-die budgets (streamer=24, worker=24, hub=8, tail=8) matched M1;
    # scale by NUM_DIES so the compiler's per-die split hits the same
    # 8-core-per-role layout on each die.
    params = StrategyParams(
        workers=24 * NUM_DIES, fanin=1,
        roles=RoleCount(
            streamer=24 * NUM_DIES, worker=24 * NUM_DIES,
            hub=8 * NUM_DIES, tail=8 * NUM_DIES),
        mesh=MeshParams(tp_axis=NUM_DIES),
    )
    result = generate(prob, attention_topology(), params, out_dir)
    return result


def _patch_skeletons(out_dir):
    _patch_cpp(
        os.path.join(out_dir, "qk_compute.cpp"),
        extra_includes=_MATMUL_INCLUDES,
        extra_ct_args=None,
        pre_loop=(
            "    ckernel::compute_kernel_hw_startup"
            "<ckernel::SrcOrder::Reverse>(cb_q, cb_k, cb_s);\n"
        ),
        body=_QK_COMPUTE_BODY,
    )
    _patch_cpp(
        os.path.join(out_dir, "softmax_compute.cpp"),
        extra_includes=_SOFTMAX_INCLUDES,
        extra_ct_args=(
            "    constexpr uint32_t cb_scaler = get_compile_time_arg_val(3);\n"
            "    constexpr uint32_t cb_max = get_compile_time_arg_val(4);\n"
            "    constexpr uint32_t cb_exps = get_compile_time_arg_val(5);\n"
            "    constexpr uint32_t cb_sum = get_compile_time_arg_val(6);\n"
        ),
        pre_loop=(
            "    ckernel::compute_kernel_hw_startup(cb_s, cb_scaler, cb_p);\n"
            "    cb_wait_front(cb_scaler, 1);\n"
        ),
        body=_SOFTMAX_COMPUTE_BODY,
    )
    _patch_softmax_brisc(os.path.join(out_dir, "softmax_brisc.cpp"))
    _patch_cpp(
        os.path.join(out_dir, "pv_compute.cpp"),
        extra_includes=_MATMUL_INCLUDES,
        extra_ct_args=None,
        pre_loop=(
            "    ckernel::compute_kernel_hw_startup"
            "<ckernel::SrcOrder::Reverse>(cb_p, cb_v, cb_o);\n"
        ),
        body=_PV_COMPUTE_BODY,
    )
    _patch_cpp(
        os.path.join(out_dir, "concat_heads_compute.cpp"),
        extra_includes="",
        extra_ct_args=None,
        pre_loop=(
            "    ckernel::compute_kernel_hw_startup(cb_o, cb_attn);\n"
        ),
        body=_CONCAT_COMPUTE_BODY,
    )


def _patch_softmax_brisc(path):
    src = open(path).read()
    extra = (
        "    constexpr uint32_t cb_scaler = get_compile_time_arg_val(4);\n"
    )
    src = src.replace(
        "    for (uint32_t i = 0; i < iters; i++) {\n",
        extra + "\n" + _SCALER_INIT
        + "    for (uint32_t i = 0; i < iters; i++) {\n",
    )
    with open(path, "w") as f:
        f.write(src)


def _torch_ref(q_raw, k, v):
    import torch

    def bf(t): return t.to(torch.bfloat16)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    q = bf(q_raw * scale)
    q_h = q.float().reshape(SEQ_Q, NUM_HEADS_TOTAL, HEAD_DIM).permute(1, 0, 2)
    k_h = k.float().reshape(SEQ_K, NUM_KV_HEADS_TOTAL, HEAD_DIM).permute(1, 0, 2)
    v_h = v.float().reshape(SEQ_K, NUM_KV_HEADS_TOTAL, HEAD_DIM).permute(1, 0, 2)
    k_e = k_h.repeat_interleave(GQA_RATIO, dim=0)
    v_e = v_h.repeat_interleave(GQA_RATIO, dim=0)
    s_val = bf(q_h @ k_e.transpose(-1, -2))
    p = bf(s_val.float().softmax(dim=-1))
    o_h = bf(p.float() @ v_e.float())
    o = o_h.permute(1, 0, 2).reshape(SEQ_Q, HIDDEN_TOTAL)
    return q, o


TILE_BYTES = 2048
# L1_BASE is queried at runtime via ttnn.get_allocator_base_address()
# because metal's allocator places each role's first CB at its worker-L1
# unreserved base, and senders must target that same address.

# Buffer-index assignments shared across all kernel slots; each CB lives
# only on the cores that need it, but the index is globally reserved so a
# producer's ct_args and its downstream consumer's ct_args agree.
BI_Q = 0
BI_K = 1
BI_V = 2
BI_S = 3
BI_P = 4
BI_O = 5
BI_ATTN = 6
BI_SCALER = 7
BI_MAX = 8
BI_EXPS = 9
BI_SUM = 10


# Forward sems 0-6 match the compiler's sem_graph for the attention
# topology. Back sems 7-13 pair with them (producer-side allocated); the
# compiler's new backpressure channel waits on these from the producer
# kernels after ring_depth tiles are in flight.
SEM_Q = 0
SEM_K = 1
SEM_S = 2
SEM_P = 3
SEM_V = 4
SEM_O = 5
SEM_ATTN = 6
SEM_Q_BACK = 7
SEM_K_BACK = 8
SEM_S_BACK = 9
SEM_P_BACK = 10
SEM_V_BACK = 11
SEM_O_BACK = 12
SEM_ATTN_BACK = 13


# Iters per core = heads per core (one compute iter = one head). Reader
# iters cover every downstream tile the paired worker consumes.
ITERS_READER_Q = HEADS_PER_CORE * HD_TILES
ITERS_READER_K = HEADS_PER_CORE * L * HD_TILES
ITERS_READER_V = HEADS_PER_CORE * L * HD_TILES
ITERS_WORKER = HEADS_PER_CORE
ITERS_CONCAT = HEADS_PER_CORE * HD_TILES
ITERS_WRITER = HEADS_PER_CORE * HD_TILES


def _core_row(ttnn_mod, y):
    """CoreRangeSet of the 8 cores at (1..8, y)."""
    return ttnn_mod.CoreRangeSet([
        ttnn_mod.CoreRange(
            ttnn_mod.CoreCoord(1, y), ttnn_mod.CoreCoord(8, y))])


def main():
    import ttnn
    import torch

    out_dir = os.environ.get("VERIFY_OUT_DIR") or tempfile.mkdtemp(
        prefix="m1_v2_attn_")
    os.makedirs(out_dir, exist_ok=True)
    result = _emit_skeletons(out_dir)
    _patch_skeletons(out_dir)
    print(f"[gen] strategy + 16 cpp skeletons at {out_dir}", flush=True)

    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE))
    try:
        _run(ttnn, torch, mesh_device, out_dir)
    finally:
        ttnn.close_mesh_device(mesh_device)


def _cb(ttnn_mod, bi, total_tiles, core_ranges, address_offset):
    fmt = ttnn_mod.CBFormatDescriptor(
        buffer_index=bi, data_format=ttnn_mod.bfloat16,
        page_size=TILE_BYTES)
    cb = ttnn_mod.CBDescriptor(
        total_size=total_tiles * TILE_BYTES,
        core_ranges=core_ranges,
        format_descriptors=[fmt],
    )
    cb.address_offset = address_offset
    return cb


# CB tile counts on worker cores must equal the ring_depth the compiler
# hardcoded into each producer template; the ring wraps writes with
# tile_idx % ring_depth and the back-sem releases slots after that many
# in flight.
CB_Q_RING = 8
CB_K_RING = 16
CB_V_RING = 16
CB_S_RING = 4
CB_P_RING = 4
CB_O_RING = 8
CB_ATTN_RING = 2


def _make_cbs(ttnn_mod, roles, L1_BASE):
    cbs = []
    cbs.append(_cb(ttnn_mod, BI_Q, 2, roles["reader_q"], L1_BASE))
    cbs.append(_cb(ttnn_mod, BI_K, 2, roles["reader_k"], L1_BASE))
    cbs.append(_cb(ttnn_mod, BI_V, 2, roles["reader_v"], L1_BASE))

    cbs.append(_cb(ttnn_mod, BI_Q, CB_Q_RING, roles["qk"], L1_BASE))
    qk_k_off = L1_BASE + CB_Q_RING * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_K, CB_K_RING, roles["qk"], qk_k_off))
    qk_s_off = qk_k_off + CB_K_RING * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_S, CB_S_RING, roles["qk"], qk_s_off))

    cbs.append(_cb(ttnn_mod, BI_S, CB_S_RING, roles["softmax"], L1_BASE))
    softmax_p_off = L1_BASE + CB_S_RING * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_P, CB_P_RING, roles["softmax"],
                   softmax_p_off))
    scaler_off = softmax_p_off + CB_P_RING * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_SCALER, 1, roles["softmax"], scaler_off))
    max_off = scaler_off + TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_MAX, 1, roles["softmax"], max_off))
    exps_off = max_off + TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_EXPS, 2, roles["softmax"], exps_off))
    sum_off = exps_off + 2 * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_SUM, 1, roles["softmax"], sum_off))

    cbs.append(_cb(ttnn_mod, BI_P, CB_P_RING, roles["pv"], L1_BASE))
    pv_v_off = L1_BASE + CB_P_RING * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_V, CB_V_RING, roles["pv"], pv_v_off))
    pv_o_off = pv_v_off + CB_V_RING * TILE_BYTES
    cbs.append(_cb(ttnn_mod, BI_O, CB_O_RING, roles["pv"], pv_o_off))

    cbs.append(_cb(ttnn_mod, BI_O, CB_O_RING, roles["concat_heads"],
                   L1_BASE))
    cbs.append(_cb(ttnn_mod, BI_ATTN, CB_ATTN_RING, roles["concat_heads"],
                   L1_BASE + CB_O_RING * TILE_BYTES))

    cbs.append(_cb(ttnn_mod, BI_ATTN, CB_ATTN_RING, roles["writer"],
                   L1_BASE))
    return cbs


def _run(ttnn_mod, torch, device, out_dir):
    torch.manual_seed(0)
    q_raw = torch.rand(SEQ_Q, HIDDEN_TOTAL, dtype=torch.float32) * 0.2 - 0.1
    k_raw = (torch.rand(SEQ_K, KV_DIM_TOTAL, dtype=torch.float32) * 0.2 - 0.1).to(
        torch.bfloat16)
    v_raw = (torch.rand(SEQ_K, KV_DIM_TOTAL, dtype=torch.float32) * 0.2 - 0.1).to(
        torch.bfloat16)
    q, ref = _torch_ref(q_raw, k_raw, v_raw)

    # Device wants K / V in [num_kv_heads, seq_k, head_dim] so each kv head's
    # tiles are contiguous. Rearrange on the full tensor so each die's shard
    # holds a contiguous slice of kv heads for reader_k/reader_v.
    k_dev = k_raw.reshape(SEQ_K, NUM_KV_HEADS_TOTAL, HEAD_DIM).permute(
        1, 0, 2).contiguous().reshape(
            NUM_KV_HEADS_TOTAL * SEQ_K, HEAD_DIM)
    v_dev = v_raw.reshape(SEQ_K, NUM_KV_HEADS_TOTAL, HEAD_DIM).permute(
        1, 0, 2).contiguous().reshape(
            NUM_KV_HEADS_TOTAL * SEQ_K, HEAD_DIM)

    q_shard = ttnn_mod.shard_tensor_to_mesh_mapper(device, dim=1)
    kv_shard = ttnn_mod.shard_tensor_to_mesh_mapper(device, dim=0)
    attn_concat = ttnn_mod.concat_mesh_to_tensor_composer(device, dim=1)

    q_tt = ttnn_mod.from_torch(
        q, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
        mesh_mapper=q_shard)
    k_tt = ttnn_mod.from_torch(
        k_dev, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
        mesh_mapper=kv_shard)
    v_tt = ttnn_mod.from_torch(
        v_dev, dtype=ttnn_mod.bfloat16, layout=ttnn_mod.TILE_LAYOUT,
        device=device, memory_config=ttnn_mod.DRAM_MEMORY_CONFIG,
        mesh_mapper=kv_shard)
    attn_tt = ttnn_mod.allocate_tensor_on_device(
        ttnn_mod.Shape([SEQ_Q, HIDDEN]), ttnn_mod.bfloat16,
        ttnn_mod.TILE_LAYOUT, device, ttnn_mod.DRAM_MEMORY_CONFIG)

    roles = {
        "reader_q": (_core_row(ttnn_mod, 1), 1),
        "reader_k": (_core_row(ttnn_mod, 2), 2),
        "reader_v": (_core_row(ttnn_mod, 3), 3),
        "qk": (_core_row(ttnn_mod, 4), 4),
        "softmax": (_core_row(ttnn_mod, 5), 5),
        "pv": (_core_row(ttnn_mod, 6), 6),
        "concat_heads": (_core_row(ttnn_mod, 7), 7),
        "writer": (_core_row(ttnn_mod, 8), 8),
    }
    role_sets = {k: v[0] for k, v in roles.items()}
    L1_BASE = ttnn_mod.get_allocator_base_address(device, ttnn_mod.BufferType.L1)
    print(f"[host] L1_BASE=0x{L1_BASE:x}", flush=True)
    cbs = _make_cbs(ttnn_mod, role_sets, L1_BASE)
    print(f"[host] roles mapped, {len(cbs)} CBs defined", flush=True)

    sems = _make_sems(ttnn_mod, role_sets)
    print(f"[host] {len(sems)} semaphores defined", flush=True)

    # Per-core noc coord of the paired consumer, by role.
    noc = _noc_pairs(ttnn_mod, device, roles)

    kernels = _make_kernels(
        ttnn_mod, out_dir, role_sets, noc,
        q_tt, k_tt, v_tt, attn_tt, L1_BASE)
    print(f"[host] {len(kernels)} kernels defined", flush=True)

    pd = ttnn_mod.ProgramDescriptor(
        kernels=kernels, semaphores=sems, cbs=cbs)
    print(f"[host] launching generic_op", flush=True)
    ttnn_mod.generic_op([q_tt, k_tt, v_tt, attn_tt], pd)
    print(f"[host] generic_op returned", flush=True)
    ttnn_mod.synchronize_device(device)
    print(f"[host] synchronize_device returned", flush=True)

    got = ttnn_mod.to_torch(attn_tt, mesh_composer=attn_concat)
    got_f, ref_f = got.float(), ref.float()
    max_abs = (got_f - ref_f).abs().max().item()
    g = got_f.reshape(-1)
    r = ref_f.reshape(-1)
    pcc = (g @ r / (g.norm() * r.norm())).item()
    print(f"[verify] max_abs={max_abs:.3e}  pcc={pcc:.6f}  shape={tuple(got.shape)}")
    print(f"[verify] ref[0,:4]={ref_f[0,:4].tolist()}")
    print(f"[verify] got[0,:4]={got_f[0,:4].tolist()}")
    if max_abs < 5e-3 and pcc > 0.999:
        print("[PASS] qwen3.6 attention M2 v2 1x4 mesh within +/-5e-3")
    else:
        print(f"[FAIL] max_abs={max_abs:.3e} pcc={pcc:.6f}")
        import sys as _sys
        _sys.exit(1)


def _make_sems(ttnn_mod, roles):
    def sem(sid, crs, iv=0):
        return ttnn_mod.SemaphoreDescriptor(
            id=sid,
            core_type=ttnn_mod.CoreType.WORKER,
            core_ranges=crs,
            initial_value=iv,
        )
    return [
        sem(SEM_Q, roles["qk"]),
        sem(SEM_K, roles["qk"]),
        sem(SEM_S, roles["softmax"]),
        sem(SEM_P, roles["pv"]),
        sem(SEM_V, roles["pv"]),
        sem(SEM_O, roles["concat_heads"]),
        sem(SEM_ATTN, roles["writer"]),
        # Back sems live on the producer core; consumer kernels inc them
        # via NOC once their ring slot frees.
        sem(SEM_Q_BACK, roles["reader_q"]),
        sem(SEM_K_BACK, roles["reader_k"]),
        sem(SEM_S_BACK, roles["qk"]),
        sem(SEM_P_BACK, roles["softmax"]),
        sem(SEM_V_BACK, roles["reader_v"]),
        sem(SEM_O_BACK, roles["pv"]),
        sem(SEM_ATTN_BACK, roles["concat_heads"]),
    ]


def _noc_pairs(ttnn_mod, device, roles):
    """Physical NOC coord of each role's row of 8 cores."""
    out = {}
    for role, (_crs, y) in roles.items():
        out[role] = _row_noc(device, y)
    return out


def _row_noc(device, y_logical):
    import ttnn
    return [device.worker_core_from_logical_core(ttnn.CoreCoord(c, y_logical))
            for c in range(1, 1 + NUM_CORES_PER_ROLE)]


def _make_kernels(ttnn_mod, out_dir, roles, noc, q_tt, k_tt, v_tt, attn_tt,
                  L1_BASE):
    def kpath(name):
        return os.path.join(out_dir, name)

    def rt_producer(role_cr_y, noc_list, dest_cb_addr, sem_id,
                    tile_starts, src_addr):
        rta = ttnn_mod.RuntimeArgs()
        for i, cc in enumerate(noc_list):
            x = i + 1
            rta[x][role_cr_y] = [
                src_addr,
                cc.x, cc.y,
                dest_cb_addr, sem_id,
                tile_starts[i],
            ]
        return rta

    def rt_compute_brisc(role_cr_y, src_noc_lists):
        rta = ttnn_mod.RuntimeArgs()
        for i in range(NUM_CORES_PER_ROLE):
            x = i + 1
            args = []
            for src_nocs in src_noc_lists:
                cc = src_nocs[i]
                args.extend([cc.x, cc.y])
            rta[x][role_cr_y] = args
        return rta

    def rt_ncrisc(role_cr_y, noc_list, dest_cb_addr, sem_id):
        rta = ttnn_mod.RuntimeArgs()
        for i, cc in enumerate(noc_list):
            x = i + 1
            rta[x][role_cr_y] = [cc.x, cc.y, dest_cb_addr, sem_id]
        return rta

    def rt_writer(role_cr_y, dst_addr, tile_starts, src_noc_list):
        rta = ttnn_mod.RuntimeArgs()
        for i in range(NUM_CORES_PER_ROLE):
            x = i + 1
            cc = src_noc_list[i]
            rta[x][role_cr_y] = [dst_addr, tile_starts[i], cc.x, cc.y]
        return rta

    q_addr = q_tt.buffer_address()
    k_addr = k_tt.buffer_address()
    v_addr = v_tt.buffer_address()
    attn_addr = attn_tt.buffer_address()

    q_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(q_tt).get_compile_time_args())
    k_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(k_tt).get_compile_time_args())
    v_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(v_tt).get_compile_time_args())
    attn_accessor_ct = list(
        ttnn_mod.TensorAccessorArgs(attn_tt).get_compile_time_args())

    q_tile_starts = [i * HEADS_PER_CORE * HD_TILES
                     for i in range(NUM_CORES_PER_ROLE)]
    # Core i owns Q head floor(i * HEADS_PER_CORE / 1); GQA shares one kv
    # head across GQA_RATIO consecutive Q heads, so its K/V slice lives at
    # kv_head floor(q_head / GQA_RATIO).
    k_tile_starts = [((i * HEADS_PER_CORE) // GQA_RATIO) * L * HD_TILES
                     for i in range(NUM_CORES_PER_ROLE)]
    v_tile_starts = k_tile_starts
    writer_tile_starts = [i * HEADS_PER_CORE * HD_TILES
                          for i in range(NUM_CORES_PER_ROLE)]

    reader_q = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("reader_q_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["reader_q"],
        compile_time_args=[
            ITERS_READER_Q, BI_Q, SEM_Q_BACK, *q_accessor_ct],
        runtime_args=rt_producer(
            1, noc["qk"], L1_BASE, SEM_Q,
            q_tile_starts, q_addr),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )
    qk_k_addr = L1_BASE + CB_Q_RING * TILE_BYTES
    reader_k = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("reader_k_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["reader_k"],
        compile_time_args=[
            ITERS_READER_K, BI_K, SEM_K_BACK, *k_accessor_ct],
        runtime_args=rt_producer(
            2, noc["qk"], qk_k_addr, SEM_K,
            k_tile_starts, k_addr),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )
    pv_v_addr = L1_BASE + CB_P_RING * TILE_BYTES
    reader_v = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("reader_v_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["reader_v"],
        compile_time_args=[
            ITERS_READER_V, BI_V, SEM_V_BACK, *v_accessor_ct],
        runtime_args=rt_producer(
            3, noc["pv"], pv_v_addr, SEM_V,
            v_tile_starts, v_addr),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )

    qk_brisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("qk_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["qk"],
        compile_time_args=[
            ITERS_WORKER,
            BI_Q, SEM_Q, SEM_Q_BACK,
            BI_K, SEM_K, SEM_K_BACK,
        ],
        runtime_args=rt_compute_brisc(
            4, [noc["reader_q"], noc["reader_k"]]),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )
    qk_compute = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("qk_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["qk"],
        compile_time_args=[ITERS_WORKER, BI_Q, BI_K, BI_S],
        runtime_args=[],
        config=ttnn_mod.ComputeConfigDescriptor(),
    )
    softmax_cb_s_addr = L1_BASE
    qk_ncrisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("qk_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["qk"],
        compile_time_args=[ITERS_WORKER, BI_S, SEM_S_BACK],
        runtime_args=rt_ncrisc(
            4, noc["softmax"], softmax_cb_s_addr, SEM_S),
        config=ttnn_mod.WriterConfigDescriptor(),
    )

    softmax_brisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("softmax_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["softmax"],
        compile_time_args=[
            ITERS_WORKER, BI_S, SEM_S, SEM_S_BACK, BI_SCALER],
        runtime_args=rt_compute_brisc(5, [noc["qk"]]),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )
    softmax_compute = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("softmax_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["softmax"],
        compile_time_args=[
            ITERS_WORKER, BI_S, BI_P,
            BI_SCALER, BI_MAX, BI_EXPS, BI_SUM,
        ],
        runtime_args=[],
        config=ttnn_mod.ComputeConfigDescriptor(),
    )
    pv_cb_p_addr = L1_BASE
    softmax_ncrisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("softmax_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["softmax"],
        compile_time_args=[ITERS_WORKER, BI_P, SEM_P_BACK],
        runtime_args=rt_ncrisc(
            5, noc["pv"], pv_cb_p_addr, SEM_P),
        config=ttnn_mod.WriterConfigDescriptor(),
    )

    pv_brisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("pv_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["pv"],
        compile_time_args=[
            ITERS_WORKER,
            BI_P, SEM_P, SEM_P_BACK,
            BI_V, SEM_V, SEM_V_BACK,
        ],
        runtime_args=rt_compute_brisc(
            6, [noc["softmax"], noc["reader_v"]]),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )
    pv_compute = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("pv_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["pv"],
        compile_time_args=[ITERS_WORKER, BI_P, BI_V, BI_O],
        runtime_args=[],
        config=ttnn_mod.ComputeConfigDescriptor(),
    )
    concat_cb_o_addr = L1_BASE
    pv_ncrisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("pv_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["pv"],
        compile_time_args=[ITERS_WORKER, BI_O, SEM_O_BACK],
        runtime_args=rt_ncrisc(
            6, noc["concat_heads"], concat_cb_o_addr, SEM_O),
        config=ttnn_mod.WriterConfigDescriptor(),
    )

    concat_brisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("concat_heads_brisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["concat_heads"],
        compile_time_args=[ITERS_CONCAT, BI_O, SEM_O, SEM_O_BACK],
        runtime_args=rt_compute_brisc(7, [noc["pv"]]),
        config=ttnn_mod.ReaderConfigDescriptor(),
    )
    concat_compute = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("concat_heads_compute.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["concat_heads"],
        compile_time_args=[ITERS_CONCAT, BI_O, BI_ATTN],
        runtime_args=[],
        config=ttnn_mod.ComputeConfigDescriptor(),
    )
    writer_cb_attn_addr = L1_BASE
    concat_ncrisc = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("concat_heads_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["concat_heads"],
        compile_time_args=[ITERS_CONCAT, BI_ATTN, SEM_ATTN_BACK],
        runtime_args=rt_ncrisc(
            7, noc["writer"], writer_cb_attn_addr, SEM_ATTN),
        config=ttnn_mod.WriterConfigDescriptor(),
    )

    writer_kernel = ttnn_mod.KernelDescriptor(
        kernel_source=kpath("writer_ncrisc.cpp"),
        source_type=ttnn_mod.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=roles["writer"],
        compile_time_args=[
            ITERS_WRITER, BI_ATTN, SEM_ATTN, SEM_ATTN_BACK,
            *attn_accessor_ct,
        ],
        runtime_args=rt_writer(
            8, attn_addr, writer_tile_starts, noc["concat_heads"]),
        config=ttnn_mod.WriterConfigDescriptor(),
    )

    return [
        reader_q, reader_k, reader_v,
        qk_brisc, qk_compute, qk_ncrisc,
        softmax_brisc, softmax_compute, softmax_ncrisc,
        pv_brisc, pv_compute, pv_ncrisc,
        concat_brisc, concat_compute, concat_ncrisc,
        writer_kernel,
    ]


if __name__ == "__main__":
    main()
