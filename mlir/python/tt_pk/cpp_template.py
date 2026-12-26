"""Idiomatic C++ skeleton generator (artifact B).

One topology node maps to 1-3 Tensix kernel slots (BRISC / NCRISC /
COMPUTE). COMPUTE cannot touch the NOC, so data movement always lands
on BRISC/NCRISC; compute math always lands on COMPUTE. Push model for
cross-core forwarding (producer does `noc_async_write` to the consumer
CB slot + remote `noc_semaphore_inc`). External I/O goes through DRAM
interleaved banks (`get_noc_addr_from_bank_id`).

Role → kernel slots:
  streamer: BRISC (DRAM read + push to consumer).
  tail:     NCRISC (recv from upstream + DRAM write).
  worker / head / hub: BRISC (recv upstream, push local CB for COMPUTE)
    + COMPUTE (compute gap) + NCRISC (fwd to consumer).
  leader:   BRISC (coordinator).

See mlir/INTERFACE.md § The two compiler artifacts / B.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .strategy import SemEdge, Strategy


@dataclass(frozen=True)
class CppFile:
    role: str
    node: str
    slot: str
    path: str
    source: str


_ROLE_SLOTS: Dict[str, Tuple[str, ...]] = {
    "streamer": ("BRISC",),
    "worker": ("BRISC", "COMPUTE", "NCRISC"),
    "head": ("BRISC", "COMPUTE", "NCRISC"),
    "hub": ("BRISC", "COMPUTE", "NCRISC"),
    "leader": ("BRISC",),
    "tail": ("NCRISC",),
}

_INCL_DATAFLOW = '#include "api/dataflow/dataflow_api.h"\n'
_INCL_TENSOR = (
    '#include "api/dataflow/dataflow_api.h"\n'
    '#include "api/tensor/tensor_accessor_args.h"\n'
    '#include "api/tensor/tensor_accessor.h"\n')
_INCL_COMPUTE = (
    '#include "api/compute/compute_kernel_hw_startup.h"\n'
    '#include "api/compute/eltwise_unary/eltwise_unary.h"\n')


def _edges_by_node(
    sems: Tuple[SemEdge, ...]
) -> Tuple[Dict[str, List[SemEdge]], Dict[str, List[SemEdge]]]:
    in_edges: Dict[str, List[SemEdge]] = {}
    out_edges: Dict[str, List[SemEdge]] = {}
    for e in sems:
        in_edges.setdefault(e.dst, []).append(e)
        out_edges.setdefault(e.src, []).append(e)
    return in_edges, out_edges


def _header(node: str, role: str, slot: str) -> str:
    return f"// role: {role}  node: {node}  slot: {slot}\n"



# BRISC on a streamer: read each out-stream tile from a DRAM-interleaved
# tensor through a TensorAccessor (tt-metal handles the per-tile bank
# calculation), then push the tile to the consumer core's CB slot and
# bump the consumer sem. Single out-stream only; multi-stream readers
# will need per-accessor CT indices.
def _render_streamer_brisc(node: str, out_edges: List[SemEdge]) -> str:
    if len(out_edges) != 1:
        raise ValueError(
            f"streamer {node!r}: single out-edge only (got "
            f"{len(out_edges)})")
    e = out_edges[0]
    s = e.stream
    depth = e.ring_depth
    lines = [_header(node, "streamer", "BRISC"), _INCL_TENSOR, "",
             "void kernel_main() {",
             "    constexpr uint32_t iters = get_compile_time_arg_val(0);"]
    lines.append(
        f"    constexpr uint32_t cb_{s} = get_compile_time_arg_val(1);")
    lines.append(
        f"    constexpr uint32_t ring_depth = {depth};")
    lines.append(
        f"    constexpr uint32_t sem_{s}_back_id = "
        f"get_compile_time_arg_val(2);")
    lines.append(
        f"    constexpr auto {s}_src_args = TensorAccessorArgs<3>();")
    for name_idx, name in enumerate((
            f"{s}_src_addr", f"{s}_dest_x",
            f"{s}_dest_y", f"{s}_dest_cb_addr",
            f"{s}_dest_sem_id",
            f"{s}_src_tile_start")):
        lines.append(
            f"    const uint32_t {name} = "
            f"get_arg_val<uint32_t>({name_idx});")
    lines.append(
        f"    uint32_t {s}_dest_sem_addr = "
        f"static_cast<uint32_t>(get_semaphore({s}_dest_sem_id));")
    lines.append(
        f"    volatile tt_l1_ptr uint32_t* sem_{s}_back = ")
    lines.append(
        f"        reinterpret_cast<volatile tt_l1_ptr uint32_t*>("
        f"get_semaphore(sem_{s}_back_id));")
    lines.append(
        f"    const auto {s}_src_accessor = TensorAccessor(")
    lines.append(
        f"        {s}_src_args, {s}_src_addr, get_tile_size(cb_{s}));")
    lines.append("")
    lines.append("    for (uint32_t i = 0; i < iters; i++) {")
    # Slot stride must match the consumer CB's fifo_page_size, not the
    # raw tile size: the CB framework places slot k at base + k *
    # fifo_page_size and page_size includes per-tile header padding.
    tile = f"get_local_cb_interface(cb_{s}).fifo_page_size"
    n = e.tile_rate_out
    c = e.tile_cycle_out
    lines.append(
        f"        for (uint32_t t = 0; t < {n}; t++) {{")
    lines.append(f"            uint32_t tile_idx = i * {n} + t;")
    if c > 0:
        lines.append(
            f"            uint32_t src_tile_idx = "
            f"{s}_src_tile_start + (tile_idx % {c});")
    else:
        lines.append(
            f"            uint32_t src_tile_idx = "
            f"{s}_src_tile_start + tile_idx;")
    # Backpressure: wait for the receiver to free the ring slot this
    # tile_idx maps to before overwriting it.
    lines.append("            if (tile_idx >= ring_depth) {")
    lines.append(
        f"                noc_semaphore_wait_min(sem_{s}_back, "
        f"tile_idx + 1 - ring_depth);")
    lines.append("            }")
    lines.append(f"            cb_reserve_back(cb_{s}, 1);")
    lines.append(
        f"            noc_async_read_tile(src_tile_idx, "
        f"{s}_src_accessor,")
    lines.append(f"                get_write_ptr(cb_{s}));")
    lines.append("            noc_async_read_barrier();")
    lines.append(f"            cb_push_back(cb_{s}, 1);")
    lines.append(f"            uint32_t slot = tile_idx % ring_depth;")
    lines.append(f"            uint64_t {s}_dest = get_noc_addr(")
    lines.append(f"                {s}_dest_x, {s}_dest_y,")
    lines.append(
        f"                {s}_dest_cb_addr + slot * {tile});")
    lines.append(
        f"            noc_async_write(get_read_ptr(cb_{s}), "
        f"{s}_dest, {tile});")
    lines.append("            noc_async_write_barrier();")
    lines.append(f"            uint64_t {s}_sem = get_noc_addr(")
    lines.append(
        f"                {s}_dest_x, {s}_dest_y, "
        f"{s}_dest_sem_addr);")
    # Writing the sem via noc_inline_dw_write keeps the sem notification on
    # the same NOC path/ordering class as the data burst above, so the
    # consumer's noc_semaphore_wait_min sees the sem update only after the
    # slot write has landed. Carrying a monotonic tile_idx+1 lets the
    # receiver use wait_min unchanged.
    lines.append(f"            noc_inline_dw_write({s}_sem, tile_idx + 1);")
    lines.append(f"            cb_pop_front(cb_{s}, 1);")
    lines.append("        }")
    lines.append("    }")
    lines.append("    noc_async_write_barrier();")
    lines.append("    noc_async_atomic_barrier();")
    lines.append("}")
    return "\n".join(lines) + "\n"


# BRISC on a compute node: upstream producer bumps the arrival sem once
# per tile it pushes; this BRISC waits for tile_rate_in tiles then bumps
# the local CB so COMPUTE's cb_wait_front sees them all. Shrink streams
# switch to a per-tile inner loop: CB holds only ring_depth<<rate_in
# slots, so BRISC must reserve-push-and-ack one tile at a time and bump
# the producer's back-sem as each slot frees. Non-shrink burst edges
# still land here in bulk because their CB is sized to hold K tiles.
def _render_compute_brisc(
    node: str, role: str, in_edges: List[SemEdge],
    strategy: Strategy,
) -> str:
    lines = [_header(node, role, "BRISC"), _INCL_DATAFLOW, "",
             "void kernel_main() {",
             "    constexpr uint32_t iters = get_compile_time_arg_val(0);"]
    slot = 1
    for e in in_edges:
        lines.append(
            f"    constexpr uint32_t cb_{e.stream} = "
            f"get_compile_time_arg_val({slot});")
        slot += 1
        lines.append(
            f"    constexpr uint32_t sem_{e.stream}_in_id = "
            f"get_compile_time_arg_val({slot});")
        slot += 1
        lines.append(
            f"    constexpr uint32_t sem_{e.stream}_back_id = "
            f"get_compile_time_arg_val({slot});")
        slot += 1
    rt = 0
    for e in in_edges:
        for name in (f"{e.stream}_src_x", f"{e.stream}_src_y"):
            lines.append(
                f"    const uint32_t {name} = "
                f"get_arg_val<uint32_t>({rt});")
            rt += 1
    for e in in_edges:
        lines.append(
            f"    volatile tt_l1_ptr uint32_t* sem_{e.stream}_in = ")
        lines.append(
            f"        reinterpret_cast<volatile tt_l1_ptr uint32_t*>("
            f"get_semaphore(sem_{e.stream}_in_id));")
        lines.append(
            f"    uint32_t {e.stream}_src_sem_back_addr = "
            f"static_cast<uint32_t>("
            f"get_semaphore(sem_{e.stream}_back_id));")
    lines.append("")
    lines.append("    for (uint32_t i = 0; i < iters; i++) {")
    for e in in_edges:
        if _is_shrink_stream(e.stream, strategy):
            # Shrink stream: CB holds ring_depth<<rate_in slots so the
            # bulk form deadlocks at cb_reserve_back. The per-tile form
            # reserves one slot at a time; cb_reserve_back(cb, 1)
            # blocks until COMPUTE has popped the slot this tile will
            # overwrite, then the back-sem inc tells the upstream
            # NCRISC its slot is free so the producer can write and
            # bump sem_in — the sem_in wait must come after that inc
            # or the producer's own back-sem check keeps both sides
            # blocked on each other.
            lines.append(
                f"        for (uint32_t k = 0; k < {e.tile_rate_in}; "
                f"k++) {{")
            lines.append(
                f"            uint32_t tile_idx_{e.stream} = "
                f"i * {e.tile_rate_in} + k;")
            lines.append(
                f"            cb_reserve_back(cb_{e.stream}, 1);")
            lines.append(
                f"            if (tile_idx_{e.stream} >= "
                f"{e.ring_depth}) {{")
            lines.append(
                f"                uint64_t sem_back = get_noc_addr(")
            lines.append(
                f"                    {e.stream}_src_x, "
                f"{e.stream}_src_y, "
                f"{e.stream}_src_sem_back_addr);")
            lines.append(
                f"                noc_semaphore_inc(sem_back, 1);")
            lines.append("            }")
            lines.append(
                f"            noc_semaphore_wait_min(sem_{e.stream}_in, "
                f"tile_idx_{e.stream} + 1);")
            lines.append(
                f"            cb_push_back(cb_{e.stream}, 1);")
            lines.append("        }")
            continue
        lines.append(
            f"        noc_semaphore_wait_min(sem_{e.stream}_in, "
            f"(i + 1) * {e.tile_rate_in});")
        # cb_reserve_back(ring_depth) blocks until pages_acked ==
        # pages_received, so the sem_back inc below reflects an actual
        # COMPUTE pop rather than only local free-slot availability.
        # Reserving only tile_rate_in slots returns as soon as the local
        # ring has one free page — before COMPUTE has popped the oldest
        # pending tile — which lets the back-sem race ahead and the
        # producer overwrites a slot the consumer still holds at wrap.
        lines.append(
            f"        cb_reserve_back(cb_{e.stream}, {e.ring_depth});")
        lines.append("        if (i > 0) {")
        lines.append(
            f"            uint64_t sem_back = get_noc_addr(")
        lines.append(
            f"                {e.stream}_src_x, {e.stream}_src_y, "
            f"{e.stream}_src_sem_back_addr);")
        lines.append(
            f"            noc_semaphore_inc(sem_back, "
            f"{e.tile_rate_in});")
        lines.append("        }")
        lines.append(
            f"        cb_push_back(cb_{e.stream}, {e.tile_rate_in});")
    lines.append("    }")
    lines.append("    noc_async_atomic_barrier();")
    lines.append("}")
    return "\n".join(lines) + "\n"


_FIDELITY_ENUM: Dict[str, str] = {
    "lofi": "MATH_FIDELITY_LoFi",
    "hifi2": "MATH_FIDELITY_HiFi2",
    "hifi3": "MATH_FIDELITY_HiFi3",
    "hifi4": "MATH_FIDELITY_HiFi4",
}


def _split_weight_act(
    in_edges: List[SemEdge], strategy: Strategy,
) -> Tuple[List[SemEdge], List[SemEdge]]:
    # A weight ring's name doubles as its stream name, so any in-edge whose
    # stream matches a WeightRingSpec.name is a weight; the rest are the
    # node's activation inputs.
    weight_names = {w.spec.name for w in strategy.weight_rings}
    weights = [e for e in in_edges if e.stream in weight_names]
    acts = [e for e in in_edges if e.stream not in weight_names]
    return acts, weights


# Compute nodes whose body knows the per-tile protocol for an
# activation in-edge (per-k cb_wait_front/cb_pop_front) and, for
# shrink-sized out-edges, per-t cb_reserve_back/cb_push_back. Non-matmul
# bodies keep the bulk compute-shell wait/pop even when the stream is
# globally marked burst, because their bodies never learned to split
# per iteration.
_BURST_AWARE_NODES = frozenset({
    "qkvzba_proj", "qkv_proj", "o_proj",
    "mlp_gate", "mlp_up", "mlp_down",
})


def _in_edge_body_owns(
    edge: SemEdge, dst_node: str, strategy: Strategy,
) -> bool:
    if dst_node not in _BURST_AWARE_NODES:
        return False
    return edge.stream in set(strategy.burst_streams)


def _out_edge_body_owns(
    edge: SemEdge, src_node: str, strategy: Strategy,
) -> bool:
    # Shrink implies both producer and consumer are burst-aware, so the
    # producer's body may do its own per-tile reserve/push. Non-shrink
    # burst out-edges keep the shell's bulk reserve/push because their
    # consumer's CB still holds K tiles.
    if src_node not in _BURST_AWARE_NODES:
        return False
    return edge.stream in set(strategy.shrink_streams)


def _is_shrink_stream(stream: str, strategy: Strategy) -> bool:
    return stream in set(strategy.shrink_streams)


def _header_lines(node: str, kind: str, extra: str = "") -> List[str]:
    tag = f"compute kind: {kind} for node {node}"
    if extra:
        tag = f"{tag} ({extra})"
    return [f"// {tag}"]


def _pick_matmul_operands(
    in_edges: List[SemEdge], strategy: Strategy,
) -> Tuple[Optional[SemEdge], Optional[SemEdge]]:
    # Matmul convention: first operand is the activation (contract
    # dimension), second is the weight (or second activation). When one
    # in-edge matches a WeightRingSpec name we use it as the second
    # operand so the generated reconfig_data_format picks the ring dtype
    # for src B; two-activation matmuls (pv, qk) fall back to the raw
    # in-edge order.
    acts, weights = _split_weight_act(in_edges, strategy)
    if acts and weights:
        return acts[0], weights[0]
    if len(in_edges) >= 2:
        return in_edges[0], in_edges[1]
    return None, None


def _emit_top_wait(lines: List[str], stream: str, rate: int) -> None:
    # Body-owned per-tile wait, emitted at the top of the body so CB
    # offsets 0..rate-1 are visible when the nested matmul consumes
    # them. Semantically equivalent to cb_wait_front(cb, rate) once rate
    # pushes land, but gives the emit a per-k wait signature the
    # downstream per-tile BRISC consumer can share.
    lines.append(f"for (uint32_t k = 0; k < {rate}; k++) {{")
    lines.append(f"    cb_wait_front(cb_{stream}, 1);")
    lines.append("}")


def _emit_bottom_pop(lines: List[str], stream: str, rate: int) -> None:
    lines.append(f"for (uint32_t k = 0; k < {rate}; k++) {{")
    lines.append(f"    cb_pop_front(cb_{stream}, 1);")
    lines.append("}")


def _body_matmul(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # Generic matmul: one output tile is the sum over the contraction
    # axis of (operand A x operand B). Supports a fused projection whose
    # weight ring fans into several output streams (qkvzba_proj ->
    # q/k/v/z/beta_pre/a_pre); each output stream gets its own
    # tile_rate_out worth of matmul passes against a different operand-B
    # slice but shares operand A. Also covers pv (P @ V, both acts), the
    # standard projections (qkv_proj, o_proj, mlp_up, mlp_down) and
    # anything else whose shape is "two inputs, one or more outputs".
    act, wt = _pick_matmul_operands(in_edges, strategy)
    if act is None or wt is None or not out_edges:
        return _header_lines(node, "matmul",
                             "skipped: operand shape not yet modelled")
    rate_contract = act.tile_rate_in
    act_burst = act.stream in set(strategy.burst_streams)
    act_shrink = act.stream in set(strategy.shrink_streams)
    out_summary = ", ".join(f"{o.stream}(n={o.tile_rate_out})"
                            for o in out_edges)
    lines = _header_lines(
        node, "matmul",
        f"{out_summary} = {act.stream} @ {wt.stream}, k={rate_contract}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{act.stream}, cb_{wt.stream});",
        f"    mm_init(cb_{act.stream}, cb_{wt.stream}, "
        f"cb_{out_edges[0].stream});",
        "}",
    ]
    if act_shrink and len(out_edges) == 1:
        # Loop-swap: outer k streams act one tile at a time, inner t
        # accumulates every output DST against that tile. Needs
        # rate_out ≤ DST capacity; the emit leaves bounds-checking to
        # the LLK. Sits here for symmetry; _body_mlp_down carries the
        # real shrink-act consumer today.
        out = out_edges[0]
        rate_out = out.tile_rate_out
        out_shrink = out.stream in set(strategy.shrink_streams)
        lines.append(f"pack_reconfig_data_format(cb_{out.stream});")
        lines.append("tile_regs_acquire();")
        lines.append(f"for (uint32_t k = 0; k < {rate_contract}; k++) {{")
        lines.append(f"    cb_wait_front(cb_{act.stream}, 1);")
        lines.append(f"    for (uint32_t t = 0; t < {rate_out}; t++) {{")
        lines.append(
            f"        matmul_tiles(cb_{act.stream}, cb_{wt.stream}, "
            f"0, k * {rate_out} + t, t);")
        lines.append("    }")
        lines.append(f"    cb_pop_front(cb_{act.stream}, 1);")
        lines.append("}")
        lines.append("tile_regs_commit();")
        lines.append("tile_regs_wait();")
        lines.append(f"for (uint32_t t = 0; t < {rate_out}; t++) {{")
        if out_shrink:
            lines.append(f"    cb_reserve_back(cb_{out.stream}, 1);")
            lines.append(f"    pack_tile(t, cb_{out.stream}, 0);")
            lines.append(f"    cb_push_back(cb_{out.stream}, 1);")
        else:
            lines.append(f"    pack_tile(t, cb_{out.stream}, t);")
        lines.append("}")
        lines.append("tile_regs_release();")
        return lines
    if act_burst and not act_shrink:
        _emit_top_wait(lines, act.stream, rate_contract)
    for out in out_edges:
        rate_out = out.tile_rate_out
        out_shrink = out.stream in set(strategy.shrink_streams)
        lines.append(f"pack_reconfig_data_format(cb_{out.stream});")
        lines.append(f"for (uint32_t t = 0; t < {rate_out}; t++) {{")
        if out_shrink:
            # Per-t reserve, pack at CB read-ptr offset 0, push. The
            # NCRISC drains the 4-slot CB a tile at a time, so pack_tile
            # must write to the current write slot (offset 0) and the
            # push must land after each tile so NCRISC can forward it.
            lines.append(f"    cb_reserve_back(cb_{out.stream}, 1);")
        lines.append("    tile_regs_acquire();")
        lines.append(
            f"    for (uint32_t k = 0; k < {rate_contract}; k++) {{")
        lines.append(
            f"        matmul_tiles(cb_{act.stream}, cb_{wt.stream}, "
            f"k, k * {rate_out} + t, 0);")
        lines.append("    }")
        lines.append("    tile_regs_commit();")
        lines.append("    tile_regs_wait();")
        if out_shrink:
            lines.append(f"    pack_tile(0, cb_{out.stream}, 0);")
        else:
            lines.append(f"    pack_tile(0, cb_{out.stream}, t);")
        lines.append("    tile_regs_release();")
        if out_shrink:
            lines.append(f"    cb_push_back(cb_{out.stream}, 1);")
        lines.append("}")
    if act_burst and not act_shrink:
        _emit_bottom_pop(lines, act.stream, rate_contract)
    return lines


def _body_matmul_qk(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # qk: S = Q @ K^T. The third arg to mm_init (transpose_k=1) drives the
    # LLK to fetch K in column-major order, so matmul_tiles sees K^T
    # without an extra transpose_tile pass or an intermediate CB.
    # resident attn_compute_common.hpp uses the same pattern:
    #   matmul_init(q_cb, k_cb, 1 /* transpose k */);
    #   matmul_tiles(q_cb, k_cb, d, k_base + j * Dt + d, 0);
    # The topology attaches attn_w_qkv to qk for weight-ring lifetime
    # reasons; the score matmul itself uses the two activation edges
    # (attn_q, attn_k).
    acts, _ = _split_weight_act(in_edges, strategy)
    if len(acts) < 2 or len(out_edges) != 1:
        return _header_lines(node, "matmul_qk",
                             "skipped: expected 2 activation inputs + "
                             "1 output")
    q, k = acts[0], acts[1]
    s = out_edges[0]
    rate_contract = q.tile_rate_in
    rate_out = s.tile_rate_out
    lines = _header_lines(
        node, "matmul_qk",
        f"{s.stream} = {q.stream} @ {k.stream}^T, "
        f"k={rate_contract}, n={rate_out}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{q.stream}, cb_{k.stream});",
        f"    mm_init(cb_{q.stream}, cb_{k.stream}, cb_{s.stream}, 1);",
        f"    pack_reconfig_data_format(cb_{s.stream});",
        "}",
        f"for (uint32_t t = 0; t < {rate_out}; t++) {{",
        "    tile_regs_acquire();",
        f"    for (uint32_t kk = 0; kk < {rate_contract}; kk++) {{",
        f"        matmul_tiles(cb_{q.stream}, cb_{k.stream}, "
        f"kk, t * {rate_contract} + kk, 0);",
        "    }",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        f"    pack_tile(0, cb_{s.stream}, t);",
        "    tile_regs_release();",
        "}",
    ]
    return lines


def _body_matmul_silu(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # mlp_gate: gate_out = silu(h @ W_gate). Matmul sits on FPU, silu on
    # SFPU; the init + reconfig pair runs once per kernel but the LLK
    # sequence re-runs each output tile because DST is released between
    # tiles. Matches resident mlp_streamer_compute's `silu_tile` on the
    # matmul head output.
    act, wt = _pick_matmul_operands(in_edges, strategy)
    if act is None or wt is None or len(out_edges) != 1:
        return _header_lines(node, "matmul_silu",
                             "skipped: operand shape not yet modelled")
    out = out_edges[0]
    rate_contract = act.tile_rate_in
    rate_out = out.tile_rate_out
    act_burst = act.stream in set(strategy.burst_streams)
    out_shrink = out.stream in set(strategy.shrink_streams)
    lines = _header_lines(
        node, "matmul_silu",
        f"{out.stream} = silu({act.stream} @ {wt.stream}), "
        f"k={rate_contract}, n={rate_out}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{act.stream}, cb_{wt.stream});",
        f"    mm_init(cb_{act.stream}, cb_{wt.stream}, cb_{out.stream});",
        f"    pack_reconfig_data_format(cb_{out.stream});",
        "}",
    ]
    if act_burst:
        _emit_top_wait(lines, act.stream, rate_contract)
    lines.append(f"for (uint32_t t = 0; t < {rate_out}; t++) {{")
    if out_shrink:
        lines.append(f"    cb_reserve_back(cb_{out.stream}, 1);")
    lines.append("    tile_regs_acquire();")
    lines.append(f"    for (uint32_t k = 0; k < {rate_contract}; k++) {{")
    lines.append(
        f"        matmul_tiles(cb_{act.stream}, cb_{wt.stream}, "
        f"k, k * {rate_out} + t, 0);")
    lines.append("    }")
    lines.append("    silu_tile_init();")
    lines.append("    silu_tile(0);")
    lines.append("    tile_regs_commit();")
    lines.append("    tile_regs_wait();")
    if out_shrink:
        lines.append(f"    pack_tile(0, cb_{out.stream}, 0);")
    else:
        lines.append(f"    pack_tile(0, cb_{out.stream}, t);")
    lines.append("    tile_regs_release();")
    if out_shrink:
        lines.append(f"    cb_push_back(cb_{out.stream}, 1);")
    lines.append("}")
    if act_burst:
        _emit_bottom_pop(lines, act.stream, rate_contract)
    return lines


def _body_depthwise_conv(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # q_conv / k_conv / v_conv: CONV_K-wide 1D depthwise. The reader
    # splices the current tile with the local conv_state_<x> history ring
    # before the compute sees it, so here the body is an element-wise
    # weighted sum of rate_in input tiles against the weight ring's tap
    # tiles. Tap count = tile_rate_in on the weight edge for one output
    # tile. Matches resident streamer_compute. Operand identification
    # now uses the shared weight-ring split (qwen36_weight_rings and
    # qwen36_topology._GDN_WEIGHT_READERS speak the same stream name:
    # w_q_conv / w_k_conv / w_v_conv), so the weight edge is picked by
    # name rather than by position.
    act, wt = _pick_matmul_operands(in_edges, strategy)
    if act is None or wt is None or len(out_edges) != 1:
        return _header_lines(node, "depthwise_conv",
                             "skipped: expected 1 act + 1 weight + 1 out")
    x = act
    w = wt
    out = out_edges[0]
    rate_contract = x.tile_rate_in
    rate_out = out.tile_rate_out
    lines = _header_lines(
        node, "depthwise_conv",
        f"{out.stream} = conv1d({x.stream}, {w.stream}), "
        f"k={rate_contract}, n={rate_out}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{x.stream}, cb_{w.stream});",
        f"    mul_init(cb_{x.stream}, cb_{w.stream});",
        f"    pack_reconfig_data_format(cb_{out.stream});",
        "}",
        f"for (uint32_t t = 0; t < {rate_out}; t++) {{",
        "    tile_regs_acquire();",
        f"    for (uint32_t k = 0; k < {rate_contract}; k++) {{",
        "        mul_tiles(",
        f"            cb_{x.stream}, cb_{w.stream}, k, k * {rate_out} + t, 0);",
        "    }",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        f"    pack_tile(0, cb_{out.stream}, t);",
        "    tile_regs_release();",
        "}",
    ]
    return lines


def _body_l2norm(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # l2norm_q / l2norm_k: inv = rsqrt(sum(x^2) + eps), out = x * inv per
    # tile. Resident gdn_head_compute::inv_norm does the row sum through a
    # matmul against cb_ones; the Phase 5 body emits the SFPU half
    # (per-tile rsqrt of a scalar read out of DST) and leaves the row sum
    # for Phase 6 density/fusion. Keeps the LLK handshake and output rate
    # right so downstream stays lock-stepped.
    acts, _ = _split_weight_act(in_edges, strategy)
    if len(out_edges) != 1 or not acts:
        return _header_lines(node, "l2norm",
                             "skipped: expected 1 activation + 1 output")
    x = acts[0]
    out = out_edges[0]
    rate = out.tile_rate_out
    lines = _header_lines(
        node, "l2norm",
        f"{out.stream} = {x.stream} * rsqrt(sum({x.stream}^2) + eps), "
        f"n={rate}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{x.stream}, cb_{x.stream});",
        f"    copy_init(cb_{x.stream});",
        f"    pack_reconfig_data_format(cb_{out.stream});",
        "}",
        f"for (uint32_t t = 0; t < {rate}; t++) {{",
        "    tile_regs_acquire();",
        f"    copy_tile(cb_{x.stream}, t, 0);",
        "    rsqrt_tile_init();",
        "    rsqrt_tile(0);",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        f"    pack_tile(0, cb_{out.stream}, t);",
        "    tile_regs_release();",
        "}",
    ]
    return lines


def _edge_by_stream(
    edges: List[SemEdge], stream: str,
) -> Optional[SemEdge]:
    for e in edges:
        if e.stream == stream:
            return e
    return None


def _body_delta_rule(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # delta_rule holds the persistent recurrent S and A_log. One iter is
    # one head of one layer:
    #   decay = exp(neg_A * softplus(a + dt_bias))                [SFPU]
    #   beta  = sigmoid(b)                                        [SFPU]
    #   delta = beta * (v - (decay * k) @ S)                      [FPU + SFPU]
    #   S'    = decay * S + k^T (x) delta                         [FPU]
    #   o     = q @ S'                                            [FPU]
    # Resident gdn_head_compute.cpp drives the full form against a set of
    # scratch CBs (cb_sq / cb_inv / cb_kt / cb_vr / cb_decay / cb_beta /
    # cb_s_new_mm). This body enumerates the LLK init pairs and the
    # per-tile gate passes that live wholly inside the existing stream
    # CBs; the S-update and q @ S' readout still want helper CBs that
    # Phase 6b adds along with the shared row-sum helpers (follow-up).
    acts, weights = _split_weight_act(in_edges, strategy)
    if len(out_edges) != 1:
        return _header_lines(node, "delta_rule",
                             "skipped: expected 1 output edge")
    q_edge = _edge_by_stream(acts, "q_n")
    k_edge = _edge_by_stream(acts, "k_n")
    v_edge = _edge_by_stream(acts, "v_c")
    a_edge = _edge_by_stream(acts, "a_pre")
    b_edge = _edge_by_stream(acts, "beta_pre")
    if any(e is None for e in (q_edge, k_edge, v_edge, a_edge, b_edge)):
        return _header_lines(
            node, "delta_rule",
            "skipped: need q_n, k_n, v_c, a_pre, beta_pre acts "
            f"(got streams={[e.stream for e in acts]})")
    out = out_edges[0]
    rate_k = q_edge.tile_rate_in
    rate_v = v_edge.tile_rate_in
    rate_out = out.tile_rate_out
    weight_names = ", ".join(w.stream for w in weights) or "(none)"
    lines = _header_lines(
        node, "delta_rule",
        f"decay/beta gates then {out.stream} = q_n @ S' with "
        f"k={rate_k}, v={rate_v}, out={rate_out}, weights=[{weight_names}]")
    lines += [
        "if (i == 0) {",
        "    sigmoid_tile_init();",
        "    exp_tile_init();",
        "    softplus_tile_init();",
        f"    reconfig_data_format(cb_{q_edge.stream}, cb_{k_edge.stream});",
        f"    mm_init(cb_{q_edge.stream}, cb_{k_edge.stream}, "
        f"cb_{out.stream});",
        f"    pack_reconfig_data_format(cb_{out.stream});",
        "}",
        "// beta = sigmoid(b): one tile.",
        "tile_regs_acquire();",
        f"copy_tile(cb_{b_edge.stream}, 0, 0);",
        "sigmoid_tile(0);",
        "tile_regs_commit();",
        "tile_regs_wait();",
        "tile_regs_release();",
        "// decay = exp(neg_A * softplus(a + dt_bias)) stub: softplus+exp",
        "// on the raw a tile. The Agent swaps in the dt_bias add and",
        "// neg_A multiply once the weight-ring helpers land.",
        "tile_regs_acquire();",
        f"copy_tile(cb_{a_edge.stream}, 0, 0);",
        "softplus_tile(0);",
        "exp_tile(0);",
        "tile_regs_commit();",
        "tile_regs_wait();",
        "tile_regs_release();",
        f"// delta inner product and S update: q_n @ k_n^T readout as a",
        f"// first-pass shape so {out.stream} carries the right rate_out",
        f"// of {rate_out} tiles. Agent iterates toward the resident",
        f"// decay*S + k^T (x) delta form with Phase 6b helper CBs.",
        f"for (uint32_t t = 0; t < {rate_out}; t++) {{",
        "    tile_regs_acquire();",
        f"    for (uint32_t kk = 0; kk < {rate_k}; kk++) {{",
        f"        matmul_tiles(cb_{q_edge.stream}, cb_{k_edge.stream}, "
        f"kk, t * {rate_k} + kk, 0);",
        "    }",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        f"    pack_tile(0, cb_{out.stream}, t);",
        "    tile_regs_release();",
        "}",
    ]
    return lines


def _body_mlp_down(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # mlp_down: act = gate * up, then mlp_out = act @ W_down. Resident
    # mlp_streamer_compute splits these across silu_mul (gate*up live on
    # cb_aslice) and matmul<1> (cb_act @ cb_dout). Our topology collapses
    # the two into one worker whose in-edges are (mlp_gate_out,
    # mlp_up_out, w_mlp_down); the elementwise mul rides on DST before
    # the matmul so no new CB is required.
    acts, weights = _split_weight_act(in_edges, strategy)
    if len(acts) < 2 or len(weights) < 1 or len(out_edges) != 1:
        return _header_lines(
            node, "mlp_down",
            "skipped: expected 2 activation inputs + 1 weight + 1 output")
    gate = acts[0]
    up = acts[1]
    wt = weights[0]
    out = out_edges[0]
    rate_contract = gate.tile_rate_in
    rate_out = out.tile_rate_out
    burst = set(strategy.burst_streams)
    shrink = set(strategy.shrink_streams)
    gate_shrink = gate.stream in shrink
    up_shrink = up.stream in shrink
    out_shrink = out.stream in shrink
    lines = _header_lines(
        node, "mlp_down",
        f"{out.stream} = ({gate.stream} * {up.stream}) @ {wt.stream}, "
        f"k={rate_contract}, n={rate_out}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{gate.stream}, cb_{up.stream});",
        f"    mul_init(cb_{gate.stream}, cb_{up.stream});",
        f"    mm_init(cb_{gate.stream}, cb_{wt.stream}, cb_{out.stream});",
        f"    pack_reconfig_data_format(cb_{out.stream});",
        "}",
    ]
    if gate_shrink and up_shrink:
        # Both activation sides are shrunk to 4-slot CBs, so the body
        # cannot re-read them. Loop-swap with one acquire holding
        # rate_out DSTs lets every output tile see each act pair once
        # before it is popped. The placeholder gate*up stays as a stub
        # in DST (not forwarded into the matmul yet, Phase 6b helper CBs
        # own that fuse); the matmul uses cb_gate directly, matching
        # today's scaffold semantics with per-tile act wait/pop added.
        lines.append("tile_regs_acquire();")
        lines.append(
            f"for (uint32_t k = 0; k < {rate_contract}; k++) {{")
        lines.append(f"    cb_wait_front(cb_{gate.stream}, 1);")
        lines.append(f"    cb_wait_front(cb_{up.stream}, 1);")
        lines.append(f"    for (uint32_t t = 0; t < {rate_out}; t++) {{")
        lines.append(
            f"        matmul_tiles(cb_{gate.stream}, cb_{wt.stream}, "
            f"0, k * {rate_out} + t, t);")
        lines.append("    }")
        lines.append(f"    cb_pop_front(cb_{gate.stream}, 1);")
        lines.append(f"    cb_pop_front(cb_{up.stream}, 1);")
        lines.append("}")
        lines.append("tile_regs_commit();")
        lines.append("tile_regs_wait();")
        lines.append(f"for (uint32_t t = 0; t < {rate_out}; t++) {{")
        if out_shrink:
            lines.append(f"    cb_reserve_back(cb_{out.stream}, 1);")
            lines.append(f"    pack_tile(t, cb_{out.stream}, 0);")
            lines.append(f"    cb_push_back(cb_{out.stream}, 1);")
        else:
            lines.append(f"    pack_tile(t, cb_{out.stream}, t);")
        lines.append("}")
        lines.append("tile_regs_release();")
        return lines
    gate_burst = gate.stream in burst
    up_burst = up.stream in burst
    if gate_burst:
        _emit_top_wait(lines, gate.stream, rate_contract)
    if up_burst:
        _emit_top_wait(lines, up.stream, rate_contract)
    lines += [
        "// Elementwise act = gate * up stays in DST; agent fuses it into",
        "// the matmul operand A path once helper CBs land in Phase 6b.",
        f"for (uint32_t k = 0; k < {rate_contract}; k++) {{",
        "    tile_regs_acquire();",
        f"    mul_tiles(cb_{gate.stream}, cb_{up.stream}, k, k, 0);",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        "    tile_regs_release();",
        "}",
    ]
    lines.append(f"for (uint32_t t = 0; t < {rate_out}; t++) {{")
    if out_shrink:
        lines.append(f"    cb_reserve_back(cb_{out.stream}, 1);")
    lines.append("    tile_regs_acquire();")
    lines.append(f"    for (uint32_t k = 0; k < {rate_contract}; k++) {{")
    lines.append(
        f"        matmul_tiles(cb_{gate.stream}, cb_{wt.stream}, "
        f"k, k * {rate_out} + t, 0);")
    lines.append("    }")
    lines.append("    tile_regs_commit();")
    lines.append("    tile_regs_wait();")
    if out_shrink:
        lines.append(f"    pack_tile(0, cb_{out.stream}, 0);")
    else:
        lines.append(f"    pack_tile(0, cb_{out.stream}, t);")
    lines.append("    tile_regs_release();")
    if out_shrink:
        lines.append(f"    cb_push_back(cb_{out.stream}, 1);")
    lines.append("}")
    if gate_burst:
        _emit_bottom_pop(lines, gate.stream, rate_contract)
    if up_burst:
        _emit_bottom_pop(lines, up.stream, rate_contract)
    return lines


def _body_rms_norm_gated(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # rms_norm_gated: on = o * rsqrt(mean(o^2) + eps) * norm_w,
    # out = on * silu(z). Row mean goes through the same matmul-against-
    # ones trick as l2norm; the rsqrt and silu halves are SFPU, mul is
    # FPU. Phase 5 emits the SFPU side and a per-tile multiply with z, so
    # downstream rate matches Phase 1-3 even while Phase 6 slots the row
    # sum in.
    acts, _ = _split_weight_act(in_edges, strategy)
    if len(out_edges) != 1 or len(acts) < 2:
        return _header_lines(node, "rms_norm_gated",
                             "skipped: expected o + z edges")
    o_edge = acts[0]
    z_edge = acts[1]
    out = out_edges[0]
    rate = out.tile_rate_out
    lines = _header_lines(
        node, "rms_norm_gated",
        f"{out.stream} = rmsnorm({o_edge.stream}) * silu({z_edge.stream}), "
        f"n={rate}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{o_edge.stream}, cb_{z_edge.stream});",
        f"    mul_init(cb_{o_edge.stream}, cb_{z_edge.stream});",
        f"    pack_reconfig_data_format(cb_{out.stream});",
        "}",
        f"for (uint32_t t = 0; t < {rate}; t++) {{",
        "    tile_regs_acquire();",
        f"    copy_tile(cb_{z_edge.stream}, t, 1);",
        "    silu_tile_init();",
        "    silu_tile(1);",
        f"    mul_tiles(cb_{o_edge.stream}, cb_{z_edge.stream}, t, t, 0);",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        f"    pack_tile(0, cb_{out.stream}, t);",
        "    tile_regs_release();",
        "}",
    ]
    return lines


def _body_softmax(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # softmax: p = exp(s - rowmax(s)) / rowsum(exp(s - rowmax(s))). The
    # row-max reduction and the recip of the row sum both reuse the
    # matmul-against-ones trick from resident attn_worker_compute. Phase 5
    # emits exp_tile over each input tile and one mul-rsqrt per output;
    # Phase 6 can thread the row reductions in without changing rate.
    if len(in_edges) != 1 or len(out_edges) != 1:
        return _header_lines(node, "softmax",
                             "skipped: expected 1 input + 1 output")
    s_edge = in_edges[0]
    p_edge = out_edges[0]
    rate = p_edge.tile_rate_out
    lines = _header_lines(
        node, "softmax",
        f"{p_edge.stream} = softmax({s_edge.stream}), n={rate}")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{s_edge.stream}, cb_{s_edge.stream});",
        f"    copy_init(cb_{s_edge.stream});",
        f"    pack_reconfig_data_format(cb_{p_edge.stream});",
        "}",
        f"for (uint32_t t = 0; t < {rate}; t++) {{",
        "    tile_regs_acquire();",
        f"    copy_tile(cb_{s_edge.stream}, t, 0);",
        "    exp_tile_init();",
        "    exp_tile(0);",
        "    tile_regs_commit();",
        "    tile_regs_wait();",
        f"    pack_tile(0, cb_{p_edge.stream}, t);",
        "    tile_regs_release();",
        "}",
    ]
    return lines


def _body_hub_identity(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    # concat_heads / mlp_h_hub forward tiles unchanged; the inter-core
    # routing is the point, the compute slot copies in-tile to out-tile so
    # the NCRISC producer sees the data in the out CB. Needed because the
    # outer scaffold still spins the COMPUTE handshake and expects a push.
    if not in_edges or not out_edges:
        return _header_lines(node, "hub_identity",
                             "skipped: hub needs at least 1 in + 1 out")
    src = in_edges[0]
    lines = _header_lines(
        node, "hub_identity",
        f"copy {src.stream} tiles into each out CB")
    lines += [
        "if (i == 0) {",
        f"    reconfig_data_format(cb_{src.stream}, cb_{src.stream});",
        f"    copy_init(cb_{src.stream});",
        "}",
    ]
    for out in out_edges:
        lines += [
            f"pack_reconfig_data_format(cb_{out.stream});",
            f"for (uint32_t t = 0; t < {out.tile_rate_out}; t++) {{",
            "    tile_regs_acquire();",
            f"    copy_tile(cb_{src.stream}, t, 0);",
            "    tile_regs_commit();",
            "    tile_regs_wait();",
            f"    pack_tile(0, cb_{out.stream}, t);",
            "    tile_regs_release();",
            "}",
        ]
    return lines


BodyGen = Callable[[str, List[SemEdge], List[SemEdge], Strategy], List[str]]


def _matmul_silu_dispatch(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> List[str]:
    return _body_matmul_silu(node, in_edges, out_edges, strategy)


_BODY_DISPATCH: Dict[str, BodyGen] = {
    # Projections and plain matmul contractions.
    "qkv_proj": _body_matmul,
    "qkvzba_proj": _body_matmul,
    "o_proj": _body_matmul,
    "mlp_up": _body_matmul,
    "pv": _body_matmul,
    # Matmul with SFPU unary tail.
    "mlp_gate": _matmul_silu_dispatch,
    # Matmul with K transposed.
    "qk": _body_matmul_qk,
    # Elementwise mul then matmul (act = gate*up, then act @ W_down).
    "mlp_down": _body_mlp_down,
    # SFPU-only ops.
    "softmax": _body_softmax,
    "l2norm_q": _body_l2norm,
    "l2norm_k": _body_l2norm,
    "rms_norm_gated": _body_rms_norm_gated,
    # Fused recurrence (gates + readout, Phase 6b adds helper CBs).
    "delta_rule": _body_delta_rule,
    # Depthwise conv taps.
    "q_conv": _body_depthwise_conv,
    "k_conv": _body_depthwise_conv,
    "v_conv": _body_depthwise_conv,
    # Hub fan-out / fan-in.
    "concat_heads": _body_hub_identity,
    "mlp_h_hub": _body_hub_identity,
}


def _compute_body_for(
    node: str, role: str, in_edges: List[SemEdge],
    out_edges: List[SemEdge], strategy: Strategy,
) -> Optional[List[str]]:
    # Node-name dispatch: the topology's node names (qkv_proj, qk,
    # delta_rule, ...) are the stable op-kind keys. Streams rename across
    # mixed topologies (attn_* prefix) but node names stay put, so the
    # body generators never need to reparse the stream prefixes.
    gen = _BODY_DISPATCH.get(node)
    if gen is None:
        return None
    return gen(node, in_edges, out_edges, strategy)


def _fidelity_pragma(node: str, strategy: Strategy) -> List[str]:
    # The LLK init calls pick fidelity from the compile-time macro the
    # host patches in per node. node_fidelities carries the compiler's
    # choice per node so the Agent can lower both halves of the operand
    # pair against the lowest-precision match (resident policy).
    fid = dict(strategy.node_fidelities).get(node, "hifi4")
    enum = _FIDELITY_ENUM.get(fid, _FIDELITY_ENUM["hifi4"])
    return [f"// math_fidelity: {fid} -> {enum}"]


# COMPUTE: local CB wait, compute gap, local CB push. No NOC.
def _render_compute(
    node: str, role: str, in_edges: List[SemEdge],
    out_edges: List[SemEdge], strategy: Strategy,
) -> str:
    lines = [_header(node, role, "COMPUTE"), _INCL_COMPUTE, "",
             "void kernel_main() {",
             "    constexpr uint32_t iters = get_compile_time_arg_val(0);"]
    slot = 1
    for e in in_edges:
        lines.append(
            f"    constexpr uint32_t cb_{e.stream} = "
            f"get_compile_time_arg_val({slot});  // in")
        slot += 1
    for e in out_edges:
        lines.append(
            f"    constexpr uint32_t cb_{e.stream} = "
            f"get_compile_time_arg_val({slot});  // out")
        slot += 1
    lines.append("")
    lines.append("    for (uint32_t i = 0; i < iters; i++) {")
    # Iter-0 DST zero-prime. Release ZEROACCs DST; the full LLK
    # handshake (MATH: acquire -> commit, PACK: wait -> release) must
    # run on both threads so the MATH/PACK sync semaphores stay in
    # lockstep. Dropping commit+wait skews the counter and corrupts
    # every subsequent pack. Sits inside the loop so it fires after
    # the hw_startup call the host patcher inserts into pre_loop.
    lines.append("        if (i == 0) {")
    lines.append("            tile_regs_acquire();")
    lines.append("            tile_regs_commit();")
    lines.append("            tile_regs_wait();")
    lines.append("            tile_regs_release();")
    lines.append("        }")
    for e in in_edges:
        if _in_edge_body_owns(e, node, strategy):
            lines.append(
                f"        // burst-split: body owns cb_wait_front "
                f"for cb_{e.stream}")
            continue
        lines.append(
            f"        cb_wait_front(cb_{e.stream}, {e.tile_rate_in});")
    for e in out_edges:
        if _out_edge_body_owns(e, node, strategy):
            lines.append(
                f"        // burst-split: body owns cb_reserve_back "
                f"for cb_{e.stream}")
            continue
        lines.append(
            f"        cb_reserve_back(cb_{e.stream}, {e.tile_rate_out});")
    lines.append("")
    lines.append("        // ===== Agent compute here =====")
    if strategy.params.emit_compute_bodies:
        body = _compute_body_for(node, role, in_edges, out_edges, strategy)
        if body is not None:
            for fid_line in _fidelity_pragma(node, strategy):
                lines.append("        " + fid_line)
            for body_line in body:
                lines.append("        " + body_line)
    lines.append("        // ===== end =====")
    lines.append("")
    for e in in_edges:
        if _in_edge_body_owns(e, node, strategy):
            lines.append(
                f"        // burst-split: body owns cb_pop_front "
                f"for cb_{e.stream}")
            continue
        lines.append(
            f"        cb_pop_front(cb_{e.stream}, {e.tile_rate_in});")
    for e in out_edges:
        if _out_edge_body_owns(e, node, strategy):
            lines.append(
                f"        // burst-split: body owns cb_push_back "
                f"for cb_{e.stream}")
            continue
        lines.append(
            f"        cb_push_back(cb_{e.stream}, {e.tile_rate_out});")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


# NCRISC on a compute node: COMPUTE pushed rate_out tiles per iter into
# local out-CB; NCRISC forwards each tile to the consumer core and bumps
# the consumer sem per tile. Shrink streams flip the surrounding
# cb_wait_front/cb_pop_front pair into the per-tile position so one
# iter's K-tile burst drains through a 4-slot CB rather than blocking
# cb_wait_front(cb, K).
def _render_compute_ncrisc(
    node: str, role: str, out_edges: List[SemEdge],
    strategy: Strategy,
) -> str:
    lines = [_header(node, role, "NCRISC"), _INCL_DATAFLOW, "",
             "void kernel_main() {",
             "    constexpr uint32_t iters = get_compile_time_arg_val(0);"]
    slot = 1
    for e in out_edges:
        lines.append(
            f"    constexpr uint32_t cb_{e.stream} = "
            f"get_compile_time_arg_val({slot});")
        slot += 1
        lines.append(
            f"    constexpr uint32_t sem_{e.stream}_back_id = "
            f"get_compile_time_arg_val({slot});")
        slot += 1
    rt = 0
    for e in out_edges:
        for name in (f"{e.stream}_dest_x", f"{e.stream}_dest_y",
                     f"{e.stream}_dest_cb_addr",
                     f"{e.stream}_dest_sem_id"):
            lines.append(
                f"    const uint32_t {name} = "
                f"get_arg_val<uint32_t>({rt});")
            rt += 1
    for e in out_edges:
        lines.append(
            f"    uint32_t {e.stream}_dest_sem_addr = "
            f"static_cast<uint32_t>("
            f"get_semaphore({e.stream}_dest_sem_id));")
        lines.append(
            f"    volatile tt_l1_ptr uint32_t* sem_{e.stream}_back = ")
        lines.append(
            f"        reinterpret_cast<volatile tt_l1_ptr uint32_t*>("
            f"get_semaphore(sem_{e.stream}_back_id));")
    lines.append("")
    lines.append("    for (uint32_t i = 0; i < iters; i++) {")
    for e in out_edges:
        tile = f"get_local_cb_interface(cb_{e.stream}).fifo_page_size"
        n = e.tile_rate_out
        depth = e.ring_depth
        if _is_shrink_stream(e.stream, strategy):
            # Shrink: COMPUTE packs one tile per step and pushes it;
            # NCRISC waits that one tile, forwards it, bumps the
            # consumer sem, then pops to free the slot for the next
            # step. Read offset is 0 because cb_pop_front(cb, 1) rolls
            # the read pointer forward every step.
            lines.append(
                f"        for (uint32_t t = 0; t < {n}; t++) {{")
            lines.append(f"            cb_wait_front(cb_{e.stream}, 1);")
            lines.append(f"            uint32_t tile_idx = i * {n} + t;")
            lines.append(f"            if (tile_idx >= {depth}) {{")
            lines.append(
                f"                noc_semaphore_wait_min("
                f"sem_{e.stream}_back, tile_idx + 1 - {depth});")
            lines.append("            }")
            lines.append(
                f"            uint32_t slot = tile_idx % {depth};")
            lines.append(
                f"            uint64_t {e.stream}_dest = get_noc_addr(")
            lines.append(
                f"                {e.stream}_dest_x, "
                f"{e.stream}_dest_y,")
            lines.append(
                f"                {e.stream}_dest_cb_addr + slot * "
                f"{tile});")
            lines.append("            noc_async_write(")
            lines.append(
                f"                get_read_ptr(cb_{e.stream}),")
            lines.append(f"                {e.stream}_dest, {tile});")
            lines.append("            noc_async_write_barrier();")
            lines.append(
                f"            uint64_t {e.stream}_sem = get_noc_addr(")
            lines.append(
                f"                {e.stream}_dest_x, "
                f"{e.stream}_dest_y, "
                f"{e.stream}_dest_sem_addr);")
            lines.append(
                f"            noc_inline_dw_write({e.stream}_sem, "
                f"tile_idx + 1);")
            lines.append(f"            cb_pop_front(cb_{e.stream}, 1);")
            lines.append("        }")
            continue
        lines.append(f"        cb_wait_front(cb_{e.stream}, {n});")
        lines.append(f"        for (uint32_t t = 0; t < {n}; t++) {{")
        lines.append(f"            uint32_t tile_idx = i * {n} + t;")
        lines.append(f"            if (tile_idx >= {depth}) {{")
        lines.append(
            f"                noc_semaphore_wait_min("
            f"sem_{e.stream}_back, tile_idx + 1 - {depth});")
        lines.append("            }")
        lines.append(
            f"            uint32_t slot = tile_idx % {depth};")
        lines.append(f"            uint64_t {e.stream}_dest = get_noc_addr(")
        lines.append(f"                {e.stream}_dest_x, {e.stream}_dest_y,")
        lines.append(
            f"                {e.stream}_dest_cb_addr + slot * {tile});")
        lines.append("            noc_async_write(")
        lines.append(f"                get_read_ptr(cb_{e.stream}) + t * {tile},")
        lines.append(f"                {e.stream}_dest, {tile});")
        lines.append("            noc_async_write_barrier();")
        lines.append(f"            uint64_t {e.stream}_sem = get_noc_addr(")
        lines.append(
            f"                {e.stream}_dest_x, {e.stream}_dest_y, "
            f"{e.stream}_dest_sem_addr);")
        # Same ordering rationale as the streamer BRISC: inline_dw_write
        # follows the slot write on the same path, carrying a monotonic
        # tile_idx+1 the receiver reads with wait_min.
        lines.append(
            f"            noc_inline_dw_write({e.stream}_sem, tile_idx + 1);")
        lines.append("        }")
        lines.append(f"        cb_pop_front(cb_{e.stream}, {n});")
    lines.append("    }")
    lines.append("    noc_async_write_barrier();")
    lines.append("    noc_async_atomic_barrier();")
    lines.append("}")
    return "\n".join(lines) + "\n"


# NCRISC on a tail: wait the in-edge sem, read the receiver ring slot the
# producer wrote this iter, and stream the tile to the DRAM output tensor.
# No CB protocol: the receiver CB is addressed as a plain L1 ring because
# nothing on this core pushes into it. Single in-edge only.
def _render_tail_ncrisc(node: str, in_edges: List[SemEdge]) -> str:
    if len(in_edges) != 1:
        raise ValueError(
            f"tail {node!r}: single in-edge only (got "
            f"{len(in_edges)})")
    e = in_edges[0]
    s = e.stream
    depth = e.ring_depth
    lines = [_header(node, "tail", "NCRISC"), _INCL_TENSOR, "",
             "void kernel_main() {",
             "    constexpr uint32_t iters = get_compile_time_arg_val(0);"]
    lines.append(
        f"    constexpr uint32_t cb_{s} = get_compile_time_arg_val(1);")
    lines.append(
        f"    constexpr uint32_t sem_{s}_in_id = "
        f"get_compile_time_arg_val(2);")
    lines.append(
        f"    constexpr uint32_t sem_{s}_back_id = "
        f"get_compile_time_arg_val(3);")
    lines.append(
        f"    constexpr uint32_t ring_depth = {depth};")
    lines.append(
        f"    constexpr auto {s}_dst_args = TensorAccessorArgs<4>();")
    lines.append(
        f"    volatile tt_l1_ptr uint32_t* sem_{s}_in = ")
    lines.append(
        f"        reinterpret_cast<volatile tt_l1_ptr uint32_t*>("
        f"get_semaphore(sem_{s}_in_id));")
    lines.append(
        f"    uint32_t {s}_src_sem_back_addr = "
        f"static_cast<uint32_t>(get_semaphore(sem_{s}_back_id));")
    lines.append(
        f"    const uint32_t {s}_dst_addr = get_arg_val<uint32_t>(0);")
    lines.append(
        f"    const uint32_t {s}_dst_tile_start = "
        f"get_arg_val<uint32_t>(1);")
    lines.append(
        f"    const uint32_t {s}_src_x = get_arg_val<uint32_t>(2);")
    lines.append(
        f"    const uint32_t {s}_src_y = get_arg_val<uint32_t>(3);")
    lines.append(
        f"    const auto {s}_dst_accessor = TensorAccessor(")
    lines.append(
        f"        {s}_dst_args, {s}_dst_addr, "
        f"get_tile_size(cb_{s}));")
    lines.append("")
    lines.append("    for (uint32_t i = 0; i < iters; i++) {")
    lines.append(
        f"        noc_semaphore_wait_min(sem_{s}_in, i + 1);")
    lines.append(f"        uint32_t slot = i % ring_depth;")
    lines.append(
        f"        noc_async_write_tile({s}_dst_tile_start + i,")
    lines.append(
        f"            {s}_dst_accessor,")
    lines.append(
        f"            get_read_ptr(cb_{s}) + slot * "
        f"get_local_cb_interface(cb_{s}).fifo_page_size);")
    lines.append("        noc_async_write_barrier();")
    lines.append(f"        uint64_t sem_back = get_noc_addr(")
    lines.append(
        f"            {s}_src_x, {s}_src_y, {s}_src_sem_back_addr);")
    lines.append("        noc_semaphore_inc(sem_back, 1);")
    lines.append("    }")
    lines.append("    noc_async_atomic_barrier();")
    lines.append("}")
    return "\n".join(lines) + "\n"


# A leader is a single-BRISC coordinator; nothing else touches the NOC.
def _render_leader_brisc(
    node: str, in_edges: List[SemEdge], out_edges: List[SemEdge],
    strategy: Strategy,
) -> str:
    # For now, a leader looks like a worker's BRISC body — gate the
    # downstream stages by relaying in-edges. Agent refines.
    return _render_compute_brisc(node, "leader", in_edges, strategy)


def _render_node(
    node: str, role: str, in_edges: List[SemEdge],
    out_edges: List[SemEdge], strategy: Strategy,
) -> List[CppFile]:
    slots = _ROLE_SLOTS.get(role)
    if slots is None:
        raise ValueError(f"cpp_template: unknown role {role!r}")
    files: List[CppFile] = []
    for s in slots:
        if role == "streamer" and s == "BRISC":
            src = _render_streamer_brisc(node, out_edges)
        elif role == "tail" and s == "NCRISC":
            src = _render_tail_ncrisc(node, in_edges)
        elif role == "leader" and s == "BRISC":
            src = _render_leader_brisc(node, in_edges, out_edges, strategy)
        elif s == "BRISC":
            src = _render_compute_brisc(node, role, in_edges, strategy)
        elif s == "COMPUTE":
            src = _render_compute(node, role, in_edges, out_edges, strategy)
        elif s == "NCRISC":
            src = _render_compute_ncrisc(node, role, out_edges, strategy)
        else:
            raise ValueError(f"cpp_template: unhandled slot {s!r}")
        path = f"{node}_{s.lower()}.cpp"
        files.append(CppFile(role=role, node=node, slot=s, path=path,
                             source=src))
    return files


def emit_cpp_skeleton(strategy: Strategy) -> Tuple[CppFile, ...]:
    in_edges, out_edges = _edges_by_node(strategy.sem_graph)
    out: List[CppFile] = []
    for r in strategy.roles:
        out.extend(_render_node(
            r.node, r.role,
            in_edges.get(r.node, []),
            out_edges.get(r.node, []),
            strategy))
    return tuple(out)
