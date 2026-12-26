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

from .codegen_types import canonical_dtype, math_fidelity_for, tile_bytes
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
    # Per-node math_fidelity derived from the lowest-precision weight
    # ring that targets the node (math_fidelity_for in codegen_types).
    # Nodes with no weight ring, or whose weights are all bf16, get
    # "hifi4". Phase 5 reads this when emitting the compute body's LLK
    # init so an unpack against a bfp4 ring lowers to LoFi4 and never
    # a higher fidelity than the operand pair supports.
    node_fidelities: Tuple[Tuple[str, str], ...] = ()
    # Activation streams whose per-iter burst is wider than any
    # reasonable L1 CB (hidden/TILE for projections, intermediate/TILE
    # for mlp_down). The emit threads per-tile cb_wait_front / cb_pop
    # through the matmul k-loop so one iter's K-tile burst flows
    # through a small CB instead of forcing CB = 2*K at L1.
    burst_streams: Tuple[str, ...] = ()
    # Subset of burst_streams whose CB also shrinks to the per-tile
    # minimum (4 tiles). Shrinking requires BOTH producer and consumer
    # bodies to run per-tile, so this stays empty unless both ends are
    # in the matmul-family set the emit knows how to split.
    shrink_streams: Tuple[str, ...] = ()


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


# Matmul-family nodes whose compute bodies know how to run per-tile
# wait/pop on an activation in-edge or per-tile reserve/push on a
# matmul out-edge. Any stream with one of these as consumer (or, for
# shrink, both producer and consumer) is treated as a burst stream.
_MATMUL_BURST_NODES = frozenset({
    "qkvzba_proj", "qkv_proj", "o_proj",
    "mlp_gate", "mlp_up", "mlp_down",
})

# Small CB target for a shrink stream: enough for a 2-deep front/back
# overlap plus one in-flight slot. The ring_depth protocol already
# serialises per-tile writes, so 4 clears the per-iter window without
# pinning K tiles in L1.
_SHRINK_CB_TILES = 4


def _consumers_by_stream(
    topology: Topology,
) -> Dict[str, List[Tuple[str, int]]]:
    out: Dict[str, List[Tuple[str, int]]] = {}
    for node in topology.nodes:
        for stream in node.consumes:
            out.setdefault(stream, []).append(
                (node.name, _tile_rate(node, stream)))
    return out


def _producers_by_stream(
    topology: Topology,
) -> Dict[str, Tuple[str, int]]:
    out: Dict[str, Tuple[str, int]] = {}
    for node in topology.nodes:
        for stream in node.produces:
            out.setdefault(stream, (node.name, _tile_rate(node, stream)))
    return out


def _burst_classify(
    topology: Topology,
    weight_rings: Tuple[WeightRingSpec, ...],
) -> Tuple[frozenset, frozenset]:
    # Burst streams carry rate > 1 into (or out of) a matmul-family node
    # and are not weight rings (weights still land in their own ring
    # storage and have small per-iter rate).
    weight_names = {w.name for w in weight_rings}
    consumers = _consumers_by_stream(topology)
    producers = _producers_by_stream(topology)
    burst: set = set()
    shrink: set = set()
    for stream, cs in consumers.items():
        if stream in weight_names:
            continue
        matmul_consumer = any(
            name in _MATMUL_BURST_NODES and rate > 1 for name, rate in cs)
        if matmul_consumer:
            burst.add(stream)
    for stream, (pname, prate) in producers.items():
        if stream in weight_names:
            continue
        if pname in _MATMUL_BURST_NODES and prate > 1:
            burst.add(stream)
    # A stream is shrinkable only when every node that touches it (one
    # producer and every consumer) speaks the per-tile protocol; else
    # the shell still emits bulk wait/pop on the untouched side and a
    # 4-tile CB would deadlock on cb_reserve_back(cb, rate).
    for stream in burst:
        pname = producers.get(stream, ("", 0))[0]
        if pname not in _MATMUL_BURST_NODES:
            continue
        if all(name in _MATMUL_BURST_NODES
               for name, _ in consumers.get(stream, [])):
            shrink.add(stream)
    return frozenset(burst), frozenset(shrink)


def _derive_cbs(
    topology: Topology, roles: Tuple[RoleAssignment, ...],
    params: StrategyParams,
    weight_rings: Tuple[WeightRingSpec, ...] = (),
    shrink_streams: frozenset = frozenset(),
) -> Tuple[CBLayout, ...]:
    overrides = {k: v for k, v in params.cb_sizes}
    # A weight ring's name doubles as the stream name its reader produces;
    # the ring's dtype therefore sets the CB page size and MLIR dtype for
    # every CB on that stream. Activation streams have no ring and fall
    # back to bf16, matching the Phase 1-3 default.
    weight_dtype: Dict[str, str] = {w.name: canonical_dtype(w.dtype)
                                    for w in weight_rings}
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
        if name in shrink_streams:
            default = _SHRINK_CB_TILES
        else:
            default = max(2, 2 * max_rate[name])
        tile_count = overrides.get(name, default)
        dtype = weight_dtype.get(name, "bf16")
        out.append(CBLayout(
            name=name, buffer_index=idx, dtype=dtype,
            page_size=tile_bytes(dtype), tile_count=tile_count, cores=cores))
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
        bytes_each = cb.tile_count * tile_bytes(cb.dtype)
        for c in cb.cores:
            per_core[c] = per_core.get(c, 0) + bytes_each
    for ring in rings:
        bytes_each = ring.spec.tile_count * tile_bytes(ring.spec.dtype)
        for c in ring.cores:
            per_core[c] = per_core.get(c, 0) + bytes_each
    for state in states:
        # DRAM-backed slots (KV cache, GDN recurrent S) do not add L1
        # per core: the worker reaches them through the streaming CB
        # that already paid its L1 bytes above.
        if state.spec.storage != "l1":
            continue
        bytes_each = state.spec.tile_count * tile_bytes(state.spec.dtype)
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


# Fidelity ranking: lower index = less precise, so take the min of all
# rings targeting a node to match the lowest-precision LLK the operand
# pair supports. "hifi4" is the unconstrained default for pure bf16.
_FIDELITY_RANK = ("lofi", "hifi2", "hifi3", "hifi4")


def _node_fidelities(
    topology: Topology, rings: Tuple[WeightRingLayout, ...],
) -> Tuple[Tuple[str, str], ...]:
    node_names = tuple(n.name for n in topology.nodes)
    rank = {f: i for i, f in enumerate(_FIDELITY_RANK)}
    chosen: Dict[str, str] = {}
    for ring in rings:
        fid = math_fidelity_for(ring.spec.dtype)
        targets = ring.spec.nodes if ring.spec.nodes else node_names
        for node in targets:
            prev = chosen.get(node)
            if prev is None or rank[fid] < rank[prev]:
                chosen[node] = fid
    return tuple((n, chosen.get(n, "hifi4")) for n in node_names)


def compute_strategy(
    problem: AnalysisProblem, topology: Topology, params: StrategyParams,
) -> Strategy:
    roles = _assign_roles(topology, problem.hardware, params, problem.mesh)
    burst, shrink = _burst_classify(topology, problem.weight_rings)
    cbs = _derive_cbs(topology, roles, params,
                      weight_rings=problem.weight_rings,
                      shrink_streams=shrink)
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
                    iter_count_by_node=iter_by_node,
                    node_fidelities=_node_fidelities(topology, rings),
                    burst_streams=tuple(sorted(burst)),
                    shrink_streams=tuple(sorted(shrink)))
