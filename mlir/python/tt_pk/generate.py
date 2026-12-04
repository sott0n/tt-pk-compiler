"""End-to-end generator: strategy + artifact A + artifact B to disk.

Takes an AnalysisProblem + Topology + StrategyParams, runs the full
compiler pipeline, and writes the two artifacts to an output directory.
See mlir/INTERFACE.md § The two compiler artifacts.
"""

import os
import re
from dataclasses import dataclass
from typing import Tuple

from .cpp_template import emit_cpp_skeleton
from .params import StrategyParams
from .problem import AnalysisProblem
from .program_mlir import emit_mesh_program_mlir, emit_program_mlir
from .qwen36_topology import Topology
from .strategy import Strategy, compute_strategy


class VerifyError(ValueError):
    pass


@dataclass(frozen=True)
class GenerationResult:
    out_dir: str
    strategy: Strategy
    mlir_path: str
    cpp_paths: Tuple[str, ...]


def generate(
    problem: AnalysisProblem, topology: Topology, params: StrategyParams,
    out_dir: str,
) -> GenerationResult:
    os.makedirs(out_dir, exist_ok=True)
    strategy = compute_strategy(problem, topology, params)

    if problem.mesh.tp_axis > 1 or problem.mesh.pp_axis > 1:
        mlir_text = emit_mesh_program_mlir(strategy, name=topology.name)
    else:
        mlir_text = emit_program_mlir(strategy, name=topology.name)
    mlir_path = os.path.join(out_dir, f"{topology.name}.mlir")
    with open(mlir_path, "w") as f:
        f.write(mlir_text)

    cpp_files = emit_cpp_skeleton(strategy)
    cpp_paths = []
    for cpp in cpp_files:
        p = os.path.join(out_dir, cpp.path)
        with open(p, "w") as f:
            f.write(cpp.source)
        cpp_paths.append(p)

    return GenerationResult(
        out_dir=out_dir, strategy=strategy, mlir_path=mlir_path,
        cpp_paths=tuple(cpp_paths))


# The CT arg[0] = iters contract: the host sets ct_arg_val(0) to the
# node's iter_count. Every kernel must bind that slot to `iters` with the
# exact declaration below and drive its outer loop with it, so a per-node
# iter_count rewrite on the host side flows to every slot without touching
# the generated source.
_CT_ARG_ITERS_DECL = (
    "constexpr uint32_t iters = get_compile_time_arg_val(0);")
_CPP_COMMON = (
    "void kernel_main()",
    _CT_ARG_ITERS_DECL,
    "for (uint32_t i = 0; i < iters; i++)",
)
_COMPUTE_GAP = ("// ===== Agent compute here =====", "// ===== end =====")
# Iter-0 DST zero-init prologue: the full LLK 4-step handshake
# (MATH acquire+commit, PACK wait+release) gated on i==0. Release
# ZEROACCs DST; commit+wait keep the MATH/PACK sync semaphores in
# lockstep so later compute does not drift.
_DST_ZERO_PROLOGUE = (
    "if (i == 0) {",
    "tile_regs_acquire();",
    "tile_regs_commit();",
    "tile_regs_wait();",
    "tile_regs_release();",
)

# Must match _ROLE_SLOTS in cpp_template.
_EXPECTED_SLOTS = {
    "streamer": ("BRISC",),
    "worker": ("BRISC", "COMPUTE", "NCRISC"),
    "head": ("BRISC", "COMPUTE", "NCRISC"),
    "hub": ("BRISC", "COMPUTE", "NCRISC"),
    "leader": ("BRISC",),
    "tail": ("NCRISC",),
}


def _check_slot(
    cpp_path: str, src: str, role: str, slot: str, node: str,
    in_edges, out_edges,
) -> None:
    for needle in _CPP_COMMON:
        if needle not in src:
            raise VerifyError(f"{cpp_path}: missing {needle!r}")
    if slot == "COMPUTE":
        for needle in _COMPUTE_GAP:
            if needle not in src:
                raise VerifyError(
                    f"{cpp_path}: missing compute gap {needle!r}")
        for needle in _DST_ZERO_PROLOGUE:
            if needle not in src:
                raise VerifyError(
                    f"{cpp_path}: missing DST zero-init prologue "
                    f"{needle!r}")
        if "noc_async" in src or "noc_semaphore_inc" in src:
            raise VerifyError(
                f"{cpp_path}: COMPUTE slot must not call NOC")
        if in_edges and "cb_wait_front" not in src:
            raise VerifyError(
                f"{cpp_path}: COMPUTE has in-edges but no cb_wait_front")
        if out_edges and "cb_push_back" not in src:
            raise VerifyError(
                f"{cpp_path}: COMPUTE has out-edges but no cb_push_back")
        return
    if role == "streamer" and slot == "BRISC":
        for needle in ("noc_async_read_tile", "noc_async_write",
                       "noc_inline_dw_write",
                       "noc_async_write_barrier",
                       "noc_async_atomic_barrier",
                       "get_arg_val",
                       "TensorAccessor", "TensorAccessorArgs",
                       "get_semaphore", "cb_push_back"):
            if needle not in src:
                raise VerifyError(
                    f"{cpp_path}: streamer BRISC missing {needle!r}")
        return
    if role == "tail" and slot == "NCRISC":
        for needle in ("noc_semaphore_wait_min", "noc_async_write_tile",
                       "noc_async_atomic_barrier",
                       "get_arg_val", "TensorAccessor",
                       "TensorAccessorArgs", "get_semaphore",
                       "tt_l1_ptr"):
            if needle not in src:
                raise VerifyError(
                    f"{cpp_path}: tail NCRISC missing {needle!r}")
        return
    # Compute-node BRISC/NCRISC data mover.
    if slot == "BRISC":
        if in_edges:
            for needle in ("noc_semaphore_wait_min", "cb_push_back",
                           "noc_async_atomic_barrier",
                           "get_semaphore", "tt_l1_ptr"):
                if needle not in src:
                    raise VerifyError(
                        f"{cpp_path}: BRISC in-edges but missing "
                        f"{needle!r}")
        return
    if slot == "NCRISC":
        if out_edges:
            for needle in ("cb_wait_front", "noc_async_write",
                           "noc_inline_dw_write",
                           "noc_async_write_barrier",
                           "noc_async_atomic_barrier",
                           "get_arg_val", "get_semaphore"):
                if needle not in src:
                    raise VerifyError(
                        f"{cpp_path}: NCRISC out-edges but missing "
                        f"{needle!r}")
        return
    raise VerifyError(
        f"{cpp_path}: unhandled (role={role!r}, slot={slot!r})")


def verify_structure(result: GenerationResult) -> None:
    role_by_node = {r.node: r.role for r in result.strategy.roles}
    # Every generated kernel's ct_arg_val(0) is bound to that node's
    # iter_count; the mapping must be complete so the host never has to
    # fall back to Strategy.iter_count for a node the Topology meant to
    # loop at its own rate.
    iter_by_node = dict(result.strategy.iter_count_by_node)
    missing_iter = [n for n in role_by_node if n not in iter_by_node]
    if missing_iter:
        raise VerifyError(
            f"strategy.iter_count_by_node missing nodes: {missing_iter}")
    expected_total = sum(len(_EXPECTED_SLOTS[r.role])
                         for r in result.strategy.roles)
    if len(result.cpp_paths) != expected_total:
        raise VerifyError(
            f"cpp count {len(result.cpp_paths)} != expected "
            f"{expected_total} (sum of slots per node)")
    per_node_slots: dict = {}
    for cpp_path in result.cpp_paths:
        with open(cpp_path) as f:
            src = f.read()
        hdr = re.search(
            r"// role: (\S+)\s+node: (\S+)\s+slot: (\S+)", src)
        if not hdr:
            raise VerifyError(
                f"{cpp_path}: missing role/node/slot header")
        role, node, slot = hdr.group(1), hdr.group(2), hdr.group(3)
        if role_by_node.get(node) != role:
            raise VerifyError(
                f"{cpp_path}: role {role!r} mismatch strategy")
        per_node_slots.setdefault(node, []).append(slot)
        in_edges = [e for e in result.strategy.sem_graph
                    if e.dst == node]
        out_edges = [e for e in result.strategy.sem_graph
                     if e.src == node]
        _check_slot(cpp_path, src, role, slot, node, in_edges, out_edges)
    for node, role in role_by_node.items():
        expected = set(_EXPECTED_SLOTS[role])
        got = set(per_node_slots.get(node, []))
        if got != expected:
            raise VerifyError(
                f"node {node!r}: slots {got} != expected {expected}")

    with open(result.mlir_path) as f:
        mlir = f.read()
    if mlir.count("<") != mlir.count(">"):
        raise VerifyError(
            f"{result.mlir_path}: angle brackets unbalanced "
            f"({mlir.count('<')} < vs {mlir.count('>')} >)")
    if mlir.count("[") != mlir.count("]"):
        raise VerifyError(
            f"{result.mlir_path}: square brackets unbalanced")
    if mlir.count("{") != mlir.count("}"):
        raise VerifyError(
            f"{result.mlir_path}: braces unbalanced")
    for attr in ("tt_pk.mesh", "tt_pk.iter_count",
                 "tt_pk.node_iter_counts", "tt_pk.roles",
                 "tt_pk.cbs", "tt_pk.sems", "tt_pk.weight_rings",
                 "tt_pk.state_buffers", "tt_pk.node_fidelities"):
        if attr not in mlir:
            raise VerifyError(f"{result.mlir_path}: missing {attr}")


def verify_shared_state(
    prefill: GenerationResult, decode: GenerationResult,
) -> None:
    # The cross-phase handoff contract: every state buffer with a
    # non-empty shared_identity must appear in both phases with the same
    # (name, tile_count, dtype). Cores and nodes may differ since the two
    # phases map the same identity onto their own role grids; the DRAM
    # allocation is one region the host hands to both kernels.
    def _by_identity(res: GenerationResult):
        out = {}
        for s in res.strategy.state_buffers:
            key = s.spec.shared_identity
            if not key:
                continue
            if key in out:
                raise VerifyError(
                    f"{res.mlir_path}: duplicate shared_identity {key!r}")
            out[key] = (s.spec.name, s.spec.tile_count, s.spec.dtype)
        return out

    pre = _by_identity(prefill)
    dec = _by_identity(decode)
    if not pre and not dec:
        raise VerifyError(
            "verify_shared_state: no shared_identity state_buffers on "
            "either phase; nothing to hand off")
    missing_in_decode = set(pre) - set(dec)
    if missing_in_decode:
        raise VerifyError(
            f"verify_shared_state: identities {sorted(missing_in_decode)} "
            f"declared by prefill but absent from decode")
    missing_in_prefill = set(dec) - set(pre)
    if missing_in_prefill:
        raise VerifyError(
            f"verify_shared_state: identities {sorted(missing_in_prefill)} "
            f"declared by decode but absent from prefill")
    for key in pre:
        if pre[key] != dec[key]:
            raise VerifyError(
                f"verify_shared_state: identity {key!r} mismatch "
                f"prefill={pre[key]} decode={dec[key]}")
