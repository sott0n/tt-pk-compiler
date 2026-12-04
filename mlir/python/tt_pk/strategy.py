"""Parametric strategy calculation.

Phase 2. Takes an AnalysisProblem + Topology + StrategyParams, returns a
Strategy (role-to-core assignment, CB layout, semaphore graph, weight
rings, state buffers, mesh). Also runs the emit-time L1 constraint
check.

No authority — a record of initial judgement. The Agent may deviate when
rewriting the compute kernels.

See mlir/INTERFACE.md § The two compiler artifacts / A and § The four
irreducible values the compiler keeps.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .params import StrategyParams
from .problem import (AnalysisProblem, HardwareSpec, MeshSpec,
                      StateBufferSpec, WeightRingSpec)
from .qwen36_topology import Topology


@dataclass(frozen=True)
class RoleAssignment:
    node: str
    role: str
    cores: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class CBLayout:
    name: str
    buffer_index: int
    dtype: str
    page_size: int
    tile_count: int
    cores: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class SemEdge:
    src: str
    dst: str
    stream: str
    sem_id: int
    # Tiles consumed per iter on the consumer (dst) and produced per iter
    # on the producer (src). Typically equal, but matmul-style
    # contraction makes them differ (qk consumes 4 Q tiles per 1 S tile
    # it produces).
    tile_rate_in: int = 1
    tile_rate_out: int = 1
    # Unique tiles the producer walks before wrapping the DRAM / local
    # address back to zero. 0 means linear addressing; a positive value
    # lets the producer reuse the same cycle_out tiles across iters, as
    # GQA's reader_k reuses one kv-head's eight K tiles.
    tile_cycle_out: int = 0
    # Backpressure channel for the push model. The producer writes to the
    # consumer CB at (tile_idx % ring_depth) * tile_size; it blocks on
    # sem_back once it has filled the ring. The consumer bumps sem_back
    # after it has freed the prior ring_depth tiles.
    sem_back_id: int = -1
    ring_depth: int = 0


@dataclass(frozen=True)
class WeightRingLayout:
    spec: WeightRingSpec
    cores: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class StateBufferLayout:
    spec: StateBufferSpec
    cores: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class Strategy:
    roles: Tuple[RoleAssignment, ...] = ()
    cbs: Tuple[CBLayout, ...] = ()
    sem_graph: Tuple[SemEdge, ...] = ()
    weight_rings: Tuple[WeightRingLayout, ...] = ()
    state_buffers: Tuple[StateBufferLayout, ...] = ()
    mesh: MeshSpec = MeshSpec()
    params: StrategyParams = field(default_factory=StrategyParams)
    # Layer-level loop count carried from the Topology. The host replays
    # this one layer's kernel set iter_count times against the weight
    # ring and state buffer slots; the compiler never materialises the
    # outer loop.
    iter_count: int = 1
    # Per-node iter_count for Topologies that mix nodes looping at
    # different rates (gdn_iter + attn_iter in one Strategy). Node names
    # not listed here fall back to `iter_count`; the host reads this to
    # pick the right ct_arg 0 value per kernel.
    iter_count_by_node: Tuple[Tuple[str, int], ...] = ()


class StrategyError(ValueError):
    pass


def _available_cores(hardware: HardwareSpec) -> List[Tuple[int, int]]:
    reserved = set(hardware.reserved_cores)
    pool: List[Tuple[int, int]] = []
    for x in range(hardware.grid_x):
        for y in range(hardware.grid_y):
            if (x, y) not in reserved:
                pool.append((x, y))
    return pool


def _role_count(params: StrategyParams, role: str) -> int:
    r = params.roles
    return {"streamer": r.streamer, "worker": r.worker, "tail": r.tail,
            "leader": r.leader, "hub": r.hub, "head": r.head}[role]


def _per_die_budget(params: StrategyParams, role: str, tp_axis: int) -> int:
    # Each die carries 1/tp_axis of the layer's role budget.
    total = _role_count(params, role)
    return max(1, total // max(1, tp_axis))


def _assign_roles(
    topology: Topology, hardware: HardwareSpec, params: StrategyParams,
    mesh: MeshSpec,
) -> Tuple[RoleAssignment, ...]:
    pool = _available_cores(hardware)
    cursor = 0
    by_role: Dict[str, List[str]] = {}
    for node in topology.nodes:
        by_role.setdefault(node.role, []).append(node.name)
    out: List[RoleAssignment] = []
    for node in topology.nodes:
        budget = _per_die_budget(params, node.role, mesh.tp_axis)
        share = max(1, budget // len(by_role[node.role]))
        if cursor + share > len(pool):
            raise StrategyError(
                f"pool exhausted assigning {node.name}: need {share}, "
                f"pool left {len(pool) - cursor}")
        cores = tuple(pool[cursor:cursor + share])
        cursor += share
        out.append(RoleAssignment(node.name, node.role, cores))
    return tuple(out)


def _derive_cbs(
    topology: Topology, roles: Tuple[RoleAssignment, ...],
    params: StrategyParams,
) -> Tuple[CBLayout, ...]:
    overrides = {k: v for k, v in params.cb_sizes}
    cores_by_node = {r.node: r.cores for r in roles}
    streams: Dict[str, Tuple[Tuple[int, int], ...]] = {}
    for node in topology.nodes:
        for stream in node.produces:
            streams.setdefault(stream, cores_by_node[node.name])
    # A stream's CB must hold at least one per-iter burst from the
    # producer and from every consumer; double that for front/back overlap.
    # cb_reserve_back(cb, rate) deadlocks when tile_count < rate.
    max_rate: Dict[str, int] = {name: 1 for name in streams}
    for node in topology.nodes:
        for stream in node.produces:
            if stream in max_rate:
                max_rate[stream] = max(
                    max_rate[stream], _tile_rate(node, stream))
        for stream in node.consumes:
            if stream in max_rate:
                max_rate[stream] = max(
                    max_rate[stream], _tile_rate(node, stream))
    out: List[CBLayout] = []
    for idx, (name, cores) in enumerate(streams.items()):
        default = max(2, 2 * max_rate[name])
        tile_count = overrides.get(name, default)
        out.append(CBLayout(
            name=name, buffer_index=idx, dtype="bf16",
            page_size=2048, tile_count=tile_count, cores=cores))
    return tuple(out)


def _tile_rate(node, stream: str) -> int:
    for s, r in node.tile_rates:
        if s == stream:
            return r
    return 1


def _tile_cycle(node, stream: str) -> int:
    for s, c in node.output_cycle:
        if s == stream:
            return c
    return 0


def _derive_sem_graph(topology: Topology) -> Tuple[SemEdge, ...]:
    producers: Dict[str, str] = {}
    nodes_by_name = {n.name: n for n in topology.nodes}
    for node in topology.nodes:
        for stream in node.produces:
            producers[stream] = node.name
    out: List[SemEdge] = []
    sem_id = 0
    for node in topology.nodes:
        for stream in node.consumes:
            src_name = producers.get(stream)
            if src_name is None:
                continue
            src_node = nodes_by_name[src_name]
            tr_in = _tile_rate(node, stream)
            tr_out = _tile_rate(src_node, stream)
            # The push-model sem protocol bumps once per tile the
            # producer writes and the consumer's compute BRISC waits for
            # (i+1)*rate_in each iter. Asymmetric rates deadlock the
            # wait_min (rate_out < rate_in) or overrun the ring
            # (rate_out > rate_in), so the scaffold rejects any edge
            # whose two sides disagree.
            if tr_in != tr_out:
                raise StrategyError(
                    f"edge {stream!r} rate mismatch: "
                    f"producer={src_name!r} rate_out={tr_out}, "
                    f"consumer={node.name!r} rate_in={tr_in}")
            out.append(SemEdge(
                src=src_name, dst=node.name, stream=stream,
                sem_id=sem_id,
                tile_rate_in=tr_in,
                tile_rate_out=tr_out,
                tile_cycle_out=_tile_cycle(src_node, stream)))
            sem_id += 1
    return tuple(out)


def _cores_for_nodes(
    names: Tuple[str, ...], roles: Tuple[RoleAssignment, ...],
    label: str,
) -> Tuple[Tuple[int, int], ...]:
    cores_by_node = {r.node: r.cores for r in roles}
    out: Tuple[Tuple[int, int], ...] = ()
    for n in names:
        if n not in cores_by_node:
            raise StrategyError(f"{label}: unknown node {n!r}")
        out = out + cores_by_node[n]
    return out


def _all_worker_cores(
    roles: Tuple[RoleAssignment, ...],
) -> Tuple[Tuple[int, int], ...]:
    out: Tuple[Tuple[int, int], ...] = ()
    for r in roles:
        if r.role == "worker":
            out = out + r.cores
    return out


def _place_weight_rings(
    problem: AnalysisProblem, roles: Tuple[RoleAssignment, ...],
) -> Tuple[WeightRingLayout, ...]:
    # A ring with nodes=() lands on every worker core (legacy broadcast).
    # A ring with nodes=(...) lands only on those nodes' cores, so a
    # per-node projection weight (e.g. W_qkv on qkv_proj only) does not
    # occupy L1 on cores that never read it.
    broadcast = _all_worker_cores(roles)
    out: List[WeightRingLayout] = []
    for w in problem.weight_rings:
        cores = (_cores_for_nodes(w.nodes, roles, f"weight_ring {w.name!r}")
                 if w.nodes else broadcast)
        out.append(WeightRingLayout(spec=w, cores=cores))
    return tuple(out)


def _place_state_buffers(
    problem: AnalysisProblem, roles: Tuple[RoleAssignment, ...],
) -> Tuple[StateBufferLayout, ...]:
    # Same policy as _place_weight_rings; recurrent S belongs only on the
    # delta_rule cores, conv state only on the matching conv_* cores.
    broadcast = _all_worker_cores(roles)
    out: List[StateBufferLayout] = []
    for s in problem.state_buffers:
        cores = (_cores_for_nodes(s.nodes, roles, f"state_buffer {s.name!r}")
                 if s.nodes else broadcast)
        out.append(StateBufferLayout(spec=s, cores=cores))
    return tuple(out)


# bf16 tile is 32x32 half-precision + metadata; TTNN reports 2112 bytes.
_BF16_TILE_BYTES = 2112


# PK invariant: resident L1 is the per-iter window — one ring's worth of
# weight tiles, one layer's recurrent state, a few CB slots. iter_count
# is the number of windows the host walks through at runtime, so it must
# never enter this sum. If it did, scaling to 48-layer gdn + 16-layer
# attn stacks would blow L1 at Topology growth instead of at the ring /
# state sizing the strategy actually owns. _check_l1_budget keeps the
# invariant by construction: none of the three loops uses max_iter.
def _check_l1_budget(
    hardware: HardwareSpec, cbs: Tuple[CBLayout, ...],
    rings: Tuple[WeightRingLayout, ...],
    states: Tuple[StateBufferLayout, ...],
    max_iter: int,
) -> None:
    per_core: Dict[Tuple[int, int], int] = {}
    for cb in cbs:
        bytes_each = cb.tile_count * _BF16_TILE_BYTES
        for c in cb.cores:
            per_core[c] = per_core.get(c, 0) + bytes_each
    for ring in rings:
        bytes_each = ring.spec.tile_count * _BF16_TILE_BYTES
        for c in ring.cores:
            per_core[c] = per_core.get(c, 0) + bytes_each
    for state in states:
        # DRAM-backed slots (KV cache, GDN recurrent S) do not add L1
        # per core: the worker reaches them through the streaming CB
        # that already paid its L1 bytes above.
        if state.spec.storage != "l1":
            continue
        bytes_each = state.spec.tile_count * _BF16_TILE_BYTES
        for c in state.cores:
            per_core[c] = per_core.get(c, 0) + bytes_each
    budget = hardware.l1_bytes_per_core
    for core, used in per_core.items():
        if used > budget:
            raise StrategyError(
                f"L1 over budget at {core}: {used} > {budget} bytes "
                f"(max_iter={max_iter}; resident L1 is iter-independent, "
                f"shrink ring/state tile_count or CB depth)")


def _attach_back_channels(
    sem_graph: Tuple[SemEdge, ...], cbs: Tuple[CBLayout, ...],
) -> Tuple[SemEdge, ...]:
    depth_by_stream = {cb.name: cb.tile_count for cb in cbs}
    next_id = max((e.sem_id for e in sem_graph), default=-1) + 1
    out: List[SemEdge] = []
    for e in sem_graph:
        out.append(SemEdge(
            src=e.src, dst=e.dst, stream=e.stream, sem_id=e.sem_id,
            tile_rate_in=e.tile_rate_in, tile_rate_out=e.tile_rate_out,
            tile_cycle_out=e.tile_cycle_out,
            sem_back_id=next_id,
            ring_depth=depth_by_stream[e.stream]))
        next_id += 1
    return tuple(out)


def _node_iter_counts(
    topology: Topology,
) -> Tuple[Tuple[str, int], ...]:
    # Resolve each node's effective iter_count. A node with its own
    # iter_count overrides the enclosing Topology.iter_count; 0 means
    # "use the Topology default". Carried on Strategy so the host can
    # pick ct_arg 0 per kernel.
    default = topology.iter_count
    return tuple(
        (n.name, n.iter_count if n.iter_count > 0 else default)
        for n in topology.nodes
    )


def compute_strategy(
    problem: AnalysisProblem, topology: Topology, params: StrategyParams,
) -> Strategy:
    roles = _assign_roles(topology, problem.hardware, params, problem.mesh)
    cbs = _derive_cbs(topology, roles, params)
    sem_graph = _attach_back_channels(_derive_sem_graph(topology), cbs)
    rings = _place_weight_rings(problem, roles)
    states = _place_state_buffers(problem, roles)
    iter_by_node = _node_iter_counts(topology)
    max_iter = max((c for _, c in iter_by_node), default=topology.iter_count)
    _check_l1_budget(problem.hardware, cbs, rings, states, max_iter)
    return Strategy(roles=roles, cbs=cbs, sem_graph=sem_graph,
                    weight_rings=rings, state_buffers=states,
                    mesh=problem.mesh, params=params,
                    iter_count=topology.iter_count,
                    iter_count_by_node=iter_by_node)
