"""Qwen3.6 topology, aligned with tt-qwen-resident.

Phase 1. Role-oriented topology (streamer / worker / tail / leader / hub
/ head) for the decoder layer and its attention cluster. Replaces the
old Transformer-shaped 6-kernel scaffold in qwen36.py. Numeric constants
come from Qwen3.6-27B's public config. See mlir/INTERFACE.md § Module
layout (v2) and § Parametric inputs.
"""

from dataclasses import dataclass, field, replace
from typing import List, Tuple

from .problem import StateBufferSpec
from .qwen36_config import QWEN36_TOY, Qwen36Config


# One tile is TILE x TILE elements; used to convert config dims into
# tiles (head_dim / TILE, max_pos / TILE, ...).
TILE = 32


# Backward-compat module constants. New code should accept a
# Qwen36Config directly; these aliases preserve M1-M5 call sites that
# still read the toy shape as module attributes.
HIDDEN = QWEN36_TOY.hidden
HEAD_DIM = QWEN36_TOY.head_dim
NUM_HEADS = QWEN36_TOY.num_q_heads
NUM_KV_HEADS = QWEN36_TOY.num_kv_heads
GQA_RATIO = NUM_HEADS // NUM_KV_HEADS
INTERMEDIATE = QWEN36_TOY.intermediate
QKV_OUT = QWEN36_TOY.qkv_out


@dataclass(frozen=True)
class TopologyNode:
    name: str
    role: str
    consumes: Tuple[str, ...] = ()
    produces: Tuple[str, ...] = ()
    # Tiles exchanged on each stream per node iter. Unlisted streams
    # default to 1. Lets a matmul node say "4 Q tiles and 4 K tiles per
    # S tile", or a streamer say "my iter count is the per-stream tile
    # total" (default 1 already matches that for 1-stream streamers).
    tile_rates: Tuple[Tuple[str, int], ...] = ()
    # Per-produced-stream cycle length: how many unique tiles the
    # producer walks before looping its DRAM / local address back to
    # zero. Unlisted streams default to no cycling (linear addressing).
    # Lets reader_k read eight kv-head tiles and reuse them four times
    # for GQA without changing the iter count.
    output_cycle: Tuple[Tuple[str, int], ...] = ()
    # Per-node iter_count override. 0 means "use the enclosing
    # Topology.iter_count". Lets one Topology mix nodes that loop at
    # different rates, as a decode layer that runs 48 gdn nodes and 16
    # attn nodes against the same core pool.
    iter_count: int = 0


@dataclass(frozen=True)
class Topology:
    name: str
    nodes: Tuple[TopologyNode, ...] = field(default_factory=tuple)
    # Hooks for future inter-topology bridges. Left on the type because a
    # later pass may chain two kinds of layer (gdn then attention) in one
    # program; iter-count stacking does not use them.
    input_consumer: str = ""
    output_producer: str = ""
    # Layer-level loop count. One Topology describes one kind of layer;
    # iter_count says how many times the host (or Agent) replays this one
    # layer's kernel set against successive weight / state slots. The
    # compiler emits one layer's worth of kernels regardless.
    iter_count: int = 1


# Attention weight readers. Node names carry the "attn_" prefix so they
# never collide with GDN weight readers once _rename_streams prefixes
# streams (which does not rename nodes).
_ATTN_WEIGHT_READERS: Tuple[Tuple[str, str, str], ...] = (
    # reader_node, stream, target_worker
    ("attn_w_qkv_reader", "w_qkv", "qk"),
    ("attn_w_o_reader", "w_o", "concat_heads"),
)


def attention_topology(
    config: Qwen36Config = QWEN36_TOY,
    include_weight_readers: bool = False,
    chunk_kv: bool = False,
) -> Topology:
    # hd: contraction width per S output tile along the head dim (Q @
    #   K^T, hd Q and hd K tiles per S tile). 4 for QWEN36_TOY (HD=128),
    #   8 for QWEN36_27B (HD=256).
    # l: S/P row width softmax reduces over, and the P contraction
    #   width per O tile (P @ V, l P and l V tiles per O tile). Derived
    #   from ROT (rotary dim), 2 for both TOY (ROT=64) and 27B (ROT=64).
    hd = config.head_dim // 32
    l = config.rot_dim // 32
    # chunk_kv=False keeps the kernel scaffold emitted here binary
    # identical to the Phase 1/2 baseline: reader_k / reader_v push
    # (hd * l) tiles per iter and cycle every 8 output tiles. chunk_kv
    # =True switches the KV stream to the resident-side per-chunk
    # pattern: one iter is one kv_block of KV positions, so the readers
    # and qk / pv see kv_block * hd tiles per iter and cycle over the
    # whole max_pos window (max_pos / TILE tiles per kv head). The
    # caller is then responsible for setting iter_count to the per-chunk
    # unit (max_pos / (TILE * kv_block) blocks per layer).
    if chunk_kv:
        kv_rate = config.kv_block * hd
        kv_cycle = max(config.max_pos // TILE, 1)
    else:
        kv_rate = hd * l
        kv_cycle = 8
    # Producer-side tile_rates mirror the consumer's per-iter burst so
    # _derive_sem_graph sees rate_in == rate_out on every attn edge; the
    # sem protocol bumps once per pushed tile, and a lower producer rate
    # deadlocks the downstream wait_min at (i+1)*rate_in.
    nodes: List[TopologyNode] = [
        TopologyNode("reader_q", "streamer", (), ("q",),
                     tile_rates=(("q", hd),)),
        TopologyNode("reader_k", "streamer", (), ("k",),
                     tile_rates=(("k", kv_rate),),
                     output_cycle=(("k", kv_cycle),)),
        TopologyNode("reader_v", "streamer", (), ("v",),
                     tile_rates=(("v", kv_rate),),
                     output_cycle=(("v", kv_cycle),)),
        TopologyNode("qk", "worker", ("q", "k"), ("s",),
                     tile_rates=(("q", hd), ("k", kv_rate),
                                 ("s", l))),
        TopologyNode("softmax", "worker", ("s",), ("p",),
                     tile_rates=(("s", l), ("p", l))),
        TopologyNode("pv", "worker", ("p", "v"), ("o",),
                     tile_rates=(("p", l), ("v", kv_rate),
                                 ("o", hd))),
        TopologyNode("concat_heads", "hub", ("o",), ("attn",),
                     tile_rates=(("o", hd),)),
        TopologyNode("writer", "tail", ("attn",), ()),
    ]
    if include_weight_readers:
        nodes = _attach_weight_readers(nodes, _ATTN_WEIGHT_READERS)
    return Topology(
        name="qwen36.attention",
        nodes=tuple(nodes),
        input_consumer="reader_q",
        output_producer="concat_heads",
    )


def decoder_layer_topology() -> Topology:
    return Topology(
        name="qwen36.decoder_layer",
        nodes=(
            TopologyNode("qkv_proj", "worker", ("x_norm",), ("qkv",)),
            TopologyNode("attention", "worker", ("qkv",), ("attn",)),
            TopologyNode("o_proj", "worker", ("attn",), ("attn_proj",)),
            TopologyNode("mlp_gate", "worker", ("x_norm2",), ("gate",)),
            TopologyNode("mlp_up", "worker", ("x_norm2",), ("up",)),
            TopologyNode("mlp_down", "worker", ("gate", "up"), ("mlp_out",)),
        ),
    )


# A stacked topology is one kind of layer whose kernel set is replayed
# iter_count times at runtime. The compiler emits one layer's kernels;
# the host (or Agent) advances the weight ring / state slot each iter.
# BH p150 has 108 Tensix cores; a GDN layer alone uses ~11 nodes, so
# physical N-layer expansion exhausts the pool past N=9. One set of
# kernels + runtime iter mirrors Persistent Kernel semantics.
def stacked_topology(
    layer: Topology, iter_count: int, name: str
) -> Topology:
    if iter_count < 1:
        raise ValueError(
            f"stacked_topology: iter_count must be >= 1, got {iter_count}")
    return replace(layer, name=name, iter_count=iter_count)


# GDN (Gated DeltaNet) decode-time topology, matching torch
# gated_deltanet_forward end to end. qkvzba_proj is one fused projection
# whose six output streams (q, k, v, z, beta_pre, a_pre) feed the rest:
# convs + l2norm for q/k, v straight into the delta rule, beta_pre and
# a_pre into the delta rule (sigmoid and -A_log*softplus(x+bias) stay in
# the Agent compute body), z into rms_norm_gated as the output gate.
# delta_rule holds the persistent [B, H, K, V] recurrent state and the
# A_log parameter; convs carry per-stream state and bias.
def _rename_streams(topology: Topology, prefix: str) -> Topology:
    # Rewrites every produces / consumes / tile_rates / output_cycle
    # entry to `<prefix>_<stream>`. Keeps node names and iter_count as
    # they are. Lets qwen36_decode_topology merge two sub-topologies
    # whose stream names collide (attn and gdn both use q / k / v / o).
    def rn(s: str) -> str:
        return f"{prefix}_{s}"
    new_nodes = []
    for node in topology.nodes:
        new_nodes.append(TopologyNode(
            name=node.name,
            role=node.role,
            consumes=tuple(rn(s) for s in node.consumes),
            produces=tuple(rn(s) for s in node.produces),
            tile_rates=tuple((rn(s), r) for s, r in node.tile_rates),
            output_cycle=tuple((rn(s), c) for s, c in node.output_cycle),
            iter_count=node.iter_count,
        ))
    return Topology(
        name=topology.name,
        nodes=tuple(new_nodes),
        input_consumer=topology.input_consumer,
        output_producer=topology.output_producer,
        iter_count=topology.iter_count,
    )


# One generate() invocation that lands one gdn layer plus one attention
# layer against the same core pool, each node carrying its own layer
# count. The compiler emits one gdn kernel set (29 cpp) and one attn
# kernel set (16 cpp); the host replays each set gdn_iter / attn_iter
# times against its weight ring, matching the 48 gdn + 16 attn decode
# stack Qwen3.6 runs. Attn streams are prefixed so they do not alias
# gdn streams (q / k / v / o collide). Node iter_count is per node, so
# the enclosing Topology.iter_count is left at 0.
def qwen36_decode_topology(
    gdn_iter: int, attn_iter: int,
    name: str = "qwen36.decode_mixed",
    config: Qwen36Config = QWEN36_TOY,
    include_weight_readers: bool = False,
    include_mlp: bool = False,
    mlp_iter: int = 0,
    wire_rates: bool = False,
    chunk_kv: bool = False,
    wire_act_rates: bool = False,
) -> Topology:
    if gdn_iter < 1 or attn_iter < 1:
        raise ValueError(
            f"qwen36_decode_topology: iter counts must be >= 1, got "
            f"gdn_iter={gdn_iter}, attn_iter={attn_iter}")
    gdn = gdn_topology(config=config,
                       include_weight_readers=include_weight_readers,
                       wire_rates=wire_rates,
                       wire_act_rates=wire_act_rates)
    attn = _rename_streams(
        attention_topology(config=config,
                           include_weight_readers=include_weight_readers,
                           chunk_kv=chunk_kv),
        "attn")
    gdn_nodes = tuple(replace(n, iter_count=gdn_iter) for n in gdn.nodes)
    attn_nodes = tuple(replace(n, iter_count=attn_iter) for n in attn.nodes)
    out_nodes = gdn_nodes + attn_nodes
    if include_mlp:
        # Real decode runs MLP once per layer: 48 GDN layers + 16 attn
        # layers = 64 MLP iterations. mlp_iter=0 means "pick that total".
        effective_mlp_iter = (mlp_iter if mlp_iter > 0
                              else gdn_iter + attn_iter)
        mlp = mlp_topology(config=config, wire_act_rates=wire_act_rates)
        mlp_nodes = tuple(replace(n, iter_count=effective_mlp_iter)
                          for n in mlp.nodes)
        out_nodes = out_nodes + mlp_nodes
    return Topology(
        name=name,
        nodes=out_nodes,
        input_consumer=gdn.input_consumer,
        output_producer=attn.output_producer,
    )


# Prefill phase companion to qwen36_decode_topology. Same node set (one
# gdn layer plus one renamed attn layer against the same core pool), so
# the emitted scaffold has the same shape — the kernel binary's outer
# `for (i < iters)` loop is unchanged. The semantic distinction is the
# iter_count unit: in prefill one iter is one token of the active layer
# (host walks layers externally, kernel walks seq_len tokens internally),
# in decode one iter is one layer of the active token (host walks tokens
# externally, kernel walks num_layers internally). Both gdn and attn
# nodes share seq_len here; prefill is a per-layer launch and the host
# switches between the gdn-shaped and attn-shaped kernels as it advances
# through the 48 + 16 layer stack. Inter-phase handoff (K/V cache and
# recurrent-S write by prefill, read by decode) is not modeled on the
# Topology yet — a later slice adds a StateBufferSpec kind or a shared
# DRAM pool for it.
def qwen36_prefill_topology(
    seq_len: int,
    name: str = "qwen36.prefill_mixed",
    config: Qwen36Config = QWEN36_TOY,
    include_weight_readers: bool = False,
    include_mlp: bool = False,
    wire_rates: bool = False,
    chunk_kv: bool = False,
    wire_act_rates: bool = False,
) -> Topology:
    if seq_len < 1:
        raise ValueError(
            f"qwen36_prefill_topology: seq_len must be >= 1, got {seq_len}")
    gdn = gdn_topology(config=config,
                       include_weight_readers=include_weight_readers,
                       wire_rates=wire_rates,
                       wire_act_rates=wire_act_rates)
    attn = _rename_streams(
        attention_topology(config=config,
                           include_weight_readers=include_weight_readers,
                           chunk_kv=chunk_kv),
        "attn")
    gdn_nodes = tuple(replace(n, iter_count=seq_len) for n in gdn.nodes)
    attn_nodes = tuple(replace(n, iter_count=seq_len) for n in attn.nodes)
    out_nodes = gdn_nodes + attn_nodes
    if include_mlp:
        mlp = mlp_topology(config=config, wire_act_rates=wire_act_rates)
        mlp_nodes = tuple(replace(n, iter_count=seq_len) for n in mlp.nodes)
        out_nodes = out_nodes + mlp_nodes
    return Topology(
        name=name,
        nodes=out_nodes,
        input_consumer=gdn.input_consumer,
        output_producer=attn.output_producer,
    )


def _kv_cache_tiles(config: Qwen36Config) -> int:
    # One layer's KV cache in DRAM. K and V each hold [max_pos, NKV, HD];
    # one tile is TILE x TILE, so tiles per side =
    # (max_pos / TILE) * (NKV * HD / TILE). The host doubles for K+V.
    tiles_per_side = (config.max_pos // TILE) * (
        config.num_kv_heads * config.head_dim // TILE)
    return 2 * tiles_per_side


def _recurrent_s_tiles(config: Qwen36Config) -> int:
    # One layer's GDN recurrent state in DRAM: fp32 [NV, DK, DV] per
    # chip, counted in fp32 tiles (dtype="fp32" on the spec). The host
    # multiplies tile_count by the fp32 tile size to size the DRAM
    # region; the L1 budget check skips this spec (storage="dram").
    return (config.gdn_num_v_heads
            * (config.gdn_head_dim_k // TILE)
            * (config.gdn_head_dim_v // TILE))


def _conv_history_tiles(config: Qwen36Config) -> int:
    # Per-conv history depth: CONV_K - 1 tiles per worker. Lives in L1
    # on the matching conv_* core, one tile per tap of the depthwise
    # conv. storage="l1" so it is counted in the budget.
    return max(0, config.gdn_conv_k - 1)


def handoff_states(
    config: Qwen36Config = QWEN36_TOY,
) -> Tuple[StateBufferSpec, ...]:
    # Prefill writes and decode reads the same DRAM-backed region through
    # one shared_identity key per state. qwen36 carries two cross-phase
    # slots: the GQA K/V cache the attention cluster consumes, and the
    # recurrent S the GDN delta rule accumulates. storage="dram" tells
    # the L1 budget check to skip these specs; the per-core L1 cost is
    # paid by the streaming CB the attention / delta_rule worker already
    # reserves.
    return (
        StateBufferSpec(
            name="kv_cache", tile_count=_kv_cache_tiles(config),
            dtype="bfp8_b", nodes=("qk", "pv"),
            shared_identity="qwen36.kv_cache", storage="dram"),
        StateBufferSpec(
            name="recurrent_s", tile_count=_recurrent_s_tiles(config),
            dtype="fp32", nodes=("delta_rule",),
            shared_identity="qwen36.recurrent_s", storage="dram"),
    )


def gdn_resident_states(
    config: Qwen36Config = QWEN36_TOY,
) -> Tuple[StateBufferSpec, ...]:
    # Per-conv history buffers (phase-local L1 state, no cross-phase
    # shared_identity). Each worker's own conv input ring; depth is
    # CONV_K - 1 (the taps fed by the past CONV_K - 1 tokens).
    depth = _conv_history_tiles(config)
    return (
        StateBufferSpec("conv_state_q", tile_count=depth,
                        nodes=("q_conv",)),
        StateBufferSpec("conv_state_k", tile_count=depth,
                        nodes=("k_conv",)),
        StateBufferSpec("conv_state_v", tile_count=depth,
                        nodes=("v_conv",)),
    )


@dataclass(frozen=True)
class HandoffPair:
    prefill: "Topology"
    decode: "Topology"
    # One tuple shared by the two phase problems, by identity: both
    # Strategies must reference specs with the same (name, tile_count,
    # dtype, shared_identity). verify_shared_state() cross-checks that.
    shared_states: Tuple[StateBufferSpec, ...]


def qwen36_handoff(
    seq_len: int, gdn_iter: int, attn_iter: int,
    name_prefix: str = "qwen36",
    config: Qwen36Config = QWEN36_TOY,
    include_weight_readers: bool = False,
    include_mlp: bool = False,
    wire_rates: bool = False,
    chunk_kv: bool = False,
    wire_act_rates: bool = False,
) -> HandoffPair:
    prefill = qwen36_prefill_topology(
        seq_len=seq_len, name=f"{name_prefix}.prefill_mixed",
        config=config, include_weight_readers=include_weight_readers,
        include_mlp=include_mlp,
        wire_rates=wire_rates, chunk_kv=chunk_kv,
        wire_act_rates=wire_act_rates)
    decode = qwen36_decode_topology(
        gdn_iter=gdn_iter, attn_iter=attn_iter,
        name=f"{name_prefix}.decode_mixed",
        config=config, include_weight_readers=include_weight_readers,
        include_mlp=include_mlp,
        wire_rates=wire_rates, chunk_kv=chunk_kv,
        wire_act_rates=wire_act_rates)
    return HandoffPair(
        prefill=prefill, decode=decode, shared_states=handoff_states(config))


# GDN weight-ring streamers. Each row names the streamer node, the stream
# it produces, and the GDN worker that consumes the stream. The target
# worker gains the stream on its consumes list; its BRISC therefore waits
# on an extra sem per iter and the weight ring must be sized in the
# problem's WeightRingSpec. The eight entries mirror the fused qkvzba
# projection plus four conv taps, the delta-rule A/beta parameters, the
# rms_norm_gated gate weight, and the GDN output projection.
_GDN_WEIGHT_READERS: Tuple[Tuple[str, str, str], ...] = (
    ("w_qkvzba_reader", "w_qkvzba", "qkvzba_proj"),
    ("w_q_conv_reader", "w_q_conv", "q_conv"),
    ("w_k_conv_reader", "w_k_conv", "k_conv"),
    ("w_v_conv_reader", "w_v_conv", "v_conv"),
    ("w_z_reader", "w_z", "rms_norm_gated"),
    ("w_a_reader", "w_a", "delta_rule"),
    ("w_b_reader", "w_b", "delta_rule"),
    ("w_o_reader", "w_o", "o_proj"),
)


def _attach_weight_readers(
    nodes: List[TopologyNode],
    readers: Tuple[Tuple[str, str, str], ...],
) -> List[TopologyNode]:
    # Adds one streamer per reader row and extends the target worker's
    # consumes list with the new stream. Producer and consumer both get
    # tile_rate 1 for the weight stream: one tile per layer iter.
    by_name = {n.name: i for i, n in enumerate(nodes)}
    for reader_name, stream, target in readers:
        if target not in by_name:
            raise ValueError(
                f"_attach_weight_readers: target {target!r} missing for "
                f"reader {reader_name!r}")
        idx = by_name[target]
        tgt = nodes[idx]
        nodes[idx] = TopologyNode(
            name=tgt.name,
            role=tgt.role,
            consumes=tgt.consumes + (stream,),
            produces=tgt.produces,
            tile_rates=tgt.tile_rates,
            output_cycle=tgt.output_cycle,
            iter_count=tgt.iter_count,
        )
    out: List[TopologyNode] = list(nodes)
    for reader_name, stream, _target in readers:
        out.append(TopologyNode(reader_name, "streamer", (), (stream,)))
    return out


def gdn_topology(
    config: Qwen36Config = QWEN36_TOY,
    include_weight_readers: bool = False,
    wire_rates: bool = False,
    wire_act_rates: bool = False,
) -> Topology:
    # wire_rates=False leaves every stream at the default rate 1, keeping
    # the kernel scaffold emitted here binary-identical to the Phase 1/2
    # baseline. wire_rates=True derives per-iter burst sizes from
    # DK/DV/TILE so one iter is one GDN head's worth of state update (the
    # resident delta_rule inner granularity): dk Q tiles, dk K tiles, dv
    # V tiles, dv Z tiles, 1 beta tile, 1 a tile, 1 gdn_out tile. Rate
    # parity on every edge comes from the matched producer/consumer pair.
    # wire_act_rates=True additionally widens the activation-side edges
    # (x_norm into qkvzba_proj, o_norm into o_proj) to the real
    # projection widths; qkvzba_proj and o_proj then emit matmul k-loops
    # of length hidden/TILE and NV*DV/TILE respectively. Activation CBs
    # scale with these rates, so the caller must override cb_sizes or
    # pick a narrower activation dtype to keep L1 in budget.
    dk = max(1, config.gdn_head_dim_k // TILE)
    dv = max(1, config.gdn_head_dim_v // TILE)
    # Activation-side widths layer on top of the head-internal rates.
    # x_norm carries the full hidden column into qkvzba_proj; o_norm
    # carries the delta-rule output stack (NV * DV elements) into
    # o_proj. Both drive matmul k-loops whose contraction length equals
    # the input width in tiles. Gated by wire_act_rates so existing
    # wire_rates=True callers keep their L1-budget-fit small-rate
    # scaffold; the agent pays for the wider CBs by overriding
    # cb_sizes or stepping down activation dtype.
    x_norm_rate = max(1, config.hidden // TILE) if wire_act_rates else 1
    o_norm_rate = (max(1,
                       config.gdn_num_v_heads * config.gdn_head_dim_v // TILE)
                   if wire_act_rates else dv if wire_rates else 1)
    if wire_rates:
        qkvzba_rates = (("q", dk), ("k", dk), ("v", dv), ("z", dv),
                        ("beta_pre", 1), ("a_pre", 1))
        if wire_act_rates:
            qkvzba_rates = (("x_norm", x_norm_rate),) + qkvzba_rates
        q_conv_rates = (("q", dk), ("q_c", dk))
        k_conv_rates = (("k", dk), ("k_c", dk))
        v_conv_rates = (("v", dv), ("v_c", dv))
        l2norm_q_rates = (("q_c", dk), ("q_n", dk))
        l2norm_k_rates = (("k_c", dk), ("k_n", dk))
        delta_rule_rates = (("q_n", dk), ("k_n", dk), ("v_c", dv),
                            ("beta_pre", 1), ("a_pre", 1), ("o", dv))
        rms_norm_gated_rates = (("o", dv), ("z", dv),
                                ("o_norm", o_norm_rate))
        o_proj_rates = (("o_norm", o_norm_rate),)
    elif wire_act_rates:
        qkvzba_rates = (("x_norm", x_norm_rate),)
        q_conv_rates = ()
        k_conv_rates = ()
        v_conv_rates = ()
        l2norm_q_rates = ()
        l2norm_k_rates = ()
        delta_rule_rates = ()
        rms_norm_gated_rates = (("o_norm", o_norm_rate),)
        o_proj_rates = (("o_norm", o_norm_rate),)
    else:
        qkvzba_rates = ()
        q_conv_rates = ()
        k_conv_rates = ()
        v_conv_rates = ()
        l2norm_q_rates = ()
        l2norm_k_rates = ()
        delta_rule_rates = ()
        rms_norm_gated_rates = ()
        o_proj_rates = ()
    x_norm_reader_rates = (
        (("x_norm", x_norm_rate),) if wire_act_rates else ())
    nodes: List[TopologyNode] = [
        TopologyNode("x_norm_reader", "streamer", (), ("x_norm",),
                     tile_rates=x_norm_reader_rates),
        TopologyNode(
            "qkvzba_proj", "worker", ("x_norm",),
            ("q", "k", "v", "z", "beta_pre", "a_pre"),
            tile_rates=qkvzba_rates),
        TopologyNode("q_conv", "worker", ("q",), ("q_c",),
                     tile_rates=q_conv_rates),
        TopologyNode("k_conv", "worker", ("k",), ("k_c",),
                     tile_rates=k_conv_rates),
        TopologyNode("v_conv", "worker", ("v",), ("v_c",),
                     tile_rates=v_conv_rates),
        TopologyNode("l2norm_q", "worker", ("q_c",), ("q_n",),
                     tile_rates=l2norm_q_rates),
        TopologyNode("l2norm_k", "worker", ("k_c",), ("k_n",),
                     tile_rates=l2norm_k_rates),
        TopologyNode(
            "delta_rule", "worker",
            ("q_n", "k_n", "v_c", "beta_pre", "a_pre"), ("o",),
            tile_rates=delta_rule_rates),
        TopologyNode("rms_norm_gated", "worker",
                     ("o", "z"), ("o_norm",),
                     tile_rates=rms_norm_gated_rates),
        TopologyNode("o_proj", "worker", ("o_norm",), ("gdn_out",),
                     tile_rates=o_proj_rates),
        TopologyNode("gdn_writer", "tail", ("gdn_out",), ()),
    ]
    if include_weight_readers:
        nodes = _attach_weight_readers(nodes, _GDN_WEIGHT_READERS)
    return Topology(
        name="qwen36.gdn",
        nodes=tuple(nodes),
        input_consumer="qkvzba_proj",
        output_producer="o_proj",
    )


# SwiGLU MLP: gate = silu(h @ W_gate), up = h @ W_up, mlp_out =
# (gate * up) @ W_down. Matches tt-qwen-resident model.py's
# `silu(h @ G) * (h @ U) @ D`. The compute body (silu, elementwise mul,
# final matmul) is Phase 5 work; here the topology lays down one worker
# per op plus a weight reader for each of the three weight matrices and
# an input / output streamer pair. mlp_h_hub fans h out to the gate and
# up workers — a streamer may push only one consumer, so a hub owns the
# cross-worker broadcast of the activation.
def mlp_topology(
    config: Qwen36Config = QWEN36_TOY,
    wire_act_rates: bool = False,
) -> Topology:
    # wire_act_rates=False keeps every stream at rate 1, preserving the
    # Phase 1-5 scaffold shape. wire_act_rates=True drives matmul
    # k-loops to the real projection widths: mlp_h / mlp_h_gate /
    # mlp_h_up carry hidden/TILE tiles per iter (gate and up contract
    # over hidden), and mlp_gate_out / mlp_up_out carry
    # intermediate/TILE tiles per iter (mlp_down contracts over
    # intermediate). Weight streams stay at 1 tile per iter so the ring
    # streamers match. Activation CBs scale with these rates, so the
    # caller must override cb_sizes or pick a narrower activation dtype
    # to keep L1 in budget.
    h_rate = max(1, config.hidden // TILE)
    i_rate = max(1, config.intermediate // TILE)
    if wire_act_rates:
        mlp_h_reader_rates = (("mlp_h", h_rate),)
        mlp_h_hub_rates = (("mlp_h", h_rate),
                           ("mlp_h_gate", h_rate),
                           ("mlp_h_up", h_rate))
        mlp_gate_rates = (("mlp_h_gate", h_rate),
                          ("mlp_gate_out", i_rate))
        mlp_up_rates = (("mlp_h_up", h_rate),
                        ("mlp_up_out", i_rate))
        mlp_down_rates = (("mlp_gate_out", i_rate),
                          ("mlp_up_out", i_rate))
    else:
        mlp_h_reader_rates = ()
        mlp_h_hub_rates = ()
        mlp_gate_rates = ()
        mlp_up_rates = ()
        mlp_down_rates = ()
    nodes: List[TopologyNode] = [
        TopologyNode("mlp_h_reader", "streamer", (), ("mlp_h",),
                     tile_rates=mlp_h_reader_rates),
        TopologyNode("mlp_h_hub", "hub", ("mlp_h",),
                     ("mlp_h_gate", "mlp_h_up"),
                     tile_rates=mlp_h_hub_rates),
        TopologyNode("mlp_gate", "worker",
                     ("mlp_h_gate", "w_mlp_gate"), ("mlp_gate_out",),
                     tile_rates=mlp_gate_rates),
        TopologyNode("mlp_up", "worker",
                     ("mlp_h_up", "w_mlp_up"), ("mlp_up_out",),
                     tile_rates=mlp_up_rates),
        TopologyNode("mlp_down", "worker",
                     ("mlp_gate_out", "mlp_up_out", "w_mlp_down"),
                     ("mlp_out",),
                     tile_rates=mlp_down_rates),
        TopologyNode("mlp_writer", "tail", ("mlp_out",), ()),
        TopologyNode("w_mlp_gate_reader", "streamer", (),
                     ("w_mlp_gate",)),
        TopologyNode("w_mlp_up_reader", "streamer", (),
                     ("w_mlp_up",)),
        TopologyNode("w_mlp_down_reader", "streamer", (),
                     ("w_mlp_down",)),
    ]
    return Topology(
        name="qwen36.mlp",
        nodes=tuple(nodes),
        input_consumer="mlp_h_hub",
        output_producer="mlp_down",
    )
