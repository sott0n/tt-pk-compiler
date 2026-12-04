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
) -> Topology:
    # hd: contraction width per S output tile along the head dim (Q @
    #   K^T, hd Q and hd K tiles per S tile). 4 for QWEN36_TOY (HD=128),
    #   8 for QWEN36_27B (HD=256).
    # l: S/P row width softmax reduces over, and the P contraction
    #   width per O tile (P @ V, l P and l V tiles per O tile). Derived
    #   from ROT (rotary dim), 2 for both TOY (ROT=64) and 27B (ROT=64).
    hd = config.head_dim // 32
    l = config.rot_dim // 32
    # Producer-side tile_rates mirror the consumer's per-iter burst so
    # _derive_sem_graph sees rate_in == rate_out on every attn edge; the
    # sem protocol bumps once per pushed tile, and a lower producer rate
    # deadlocks the downstream wait_min at (i+1)*rate_in.
    nodes: List[TopologyNode] = [
        TopologyNode("reader_q", "streamer", (), ("q",),
                     tile_rates=(("q", hd),)),
        TopologyNode("reader_k", "streamer", (), ("k",),
                     tile_rates=(("k", hd * l),),
                     output_cycle=(("k", 8),)),
        TopologyNode("reader_v", "streamer", (), ("v",),
                     tile_rates=(("v", hd * l),),
                     output_cycle=(("v", 8),)),
        TopologyNode("qk", "worker", ("q", "k"), ("s",),
                     tile_rates=(("q", hd), ("k", hd * l),
                                 ("s", l))),
        TopologyNode("softmax", "worker", ("s",), ("p",),
                     tile_rates=(("s", l), ("p", l))),
        TopologyNode("pv", "worker", ("p", "v"), ("o",),
                     tile_rates=(("p", l), ("v", l * hd),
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
) -> Topology:
    if gdn_iter < 1 or attn_iter < 1:
        raise ValueError(
            f"qwen36_decode_topology: iter counts must be >= 1, got "
            f"gdn_iter={gdn_iter}, attn_iter={attn_iter}")
    gdn = gdn_topology(config=config,
                       include_weight_readers=include_weight_readers)
    attn = _rename_streams(
        attention_topology(config=config,
                           include_weight_readers=include_weight_readers),
        "attn")
    gdn_nodes = tuple(replace(n, iter_count=gdn_iter) for n in gdn.nodes)
    attn_nodes = tuple(replace(n, iter_count=attn_iter) for n in attn.nodes)
    out_nodes = gdn_nodes + attn_nodes
    if include_mlp:
        # Real decode runs MLP once per layer: 48 GDN layers + 16 attn
        # layers = 64 MLP iterations. mlp_iter=0 means "pick that total".
        effective_mlp_iter = (mlp_iter if mlp_iter > 0
                              else gdn_iter + attn_iter)
        mlp = mlp_topology(config=config)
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
) -> Topology:
    if seq_len < 1:
        raise ValueError(
            f"qwen36_prefill_topology: seq_len must be >= 1, got {seq_len}")
    gdn = gdn_topology(config=config,
                       include_weight_readers=include_weight_readers)
    attn = _rename_streams(
        attention_topology(config=config,
                           include_weight_readers=include_weight_readers),
        "attn")
    gdn_nodes = tuple(replace(n, iter_count=seq_len) for n in gdn.nodes)
    attn_nodes = tuple(replace(n, iter_count=seq_len) for n in attn.nodes)
    out_nodes = gdn_nodes + attn_nodes
    if include_mlp:
        mlp = mlp_topology(config=config)
        mlp_nodes = tuple(replace(n, iter_count=seq_len) for n in mlp.nodes)
        out_nodes = out_nodes + mlp_nodes
    return Topology(
        name=name,
        nodes=out_nodes,
        input_consumer=gdn.input_consumer,
        output_producer=attn.output_producer,
    )


# Prefill writes and decode reads the same DRAM-backed region through one
# shared_identity key per state. qwen36 carries two cross-phase caches:
# the GQA K/V cache the attention cluster consumes, and the recurrent S
# the GDN delta rule accumulates. Both specs here are the handshake
# records — DRAM placement and the phase-boundary sync stay on the host.
# Tile counts are per-slot and iter-independent (the PK invariant); the
# host sizes the DRAM region to tile_count * ring_depth as usual.
_HANDOFF_STATES: Tuple[StateBufferSpec, ...] = (
    StateBufferSpec(
        name="kv_cache", tile_count=16, nodes=("qk", "pv"),
        shared_identity="qwen36.kv_cache"),
    StateBufferSpec(
        name="recurrent_s", tile_count=8, nodes=("delta_rule",),
        shared_identity="qwen36.recurrent_s"),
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
) -> HandoffPair:
    prefill = qwen36_prefill_topology(
        seq_len=seq_len, name=f"{name_prefix}.prefill_mixed",
        config=config, include_weight_readers=include_weight_readers,
        include_mlp=include_mlp)
    decode = qwen36_decode_topology(
        gdn_iter=gdn_iter, attn_iter=attn_iter,
        name=f"{name_prefix}.decode_mixed",
        config=config, include_weight_readers=include_weight_readers,
        include_mlp=include_mlp)
    return HandoffPair(
        prefill=prefill, decode=decode, shared_states=_HANDOFF_STATES)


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
) -> Topology:
    # Config is passed through for downstream tile_rates / output_cycle
    # wiring that lands in Phase 3+ (NK/NV/DK/DV/CONV_K from config
    # feed the delta-rule recurrent state slot sizing and the conv
    # history stream rates). GDN input / output shapes are identical
    # between QWEN36_TOY and QWEN36_27B (both derive their GDN block
    # from NK=16, NV=48, DK=DV=128, CONV_K=4), so the per-stream rates
    # here stay at the default 1-per-iter until compute-body landing.
    nodes: List[TopologyNode] = [
        TopologyNode("x_norm_reader", "streamer", (), ("x_norm",)),
        TopologyNode(
            "qkvzba_proj", "worker", ("x_norm",),
            ("q", "k", "v", "z", "beta_pre", "a_pre")),
        TopologyNode("q_conv", "worker", ("q",), ("q_c",)),
        TopologyNode("k_conv", "worker", ("k",), ("k_c",)),
        TopologyNode("v_conv", "worker", ("v",), ("v_c",)),
        TopologyNode("l2norm_q", "worker", ("q_c",), ("q_n",)),
        TopologyNode("l2norm_k", "worker", ("k_c",), ("k_n",)),
        TopologyNode(
            "delta_rule", "worker",
            ("q_n", "k_n", "v_c", "beta_pre", "a_pre"), ("o",)),
        TopologyNode("rms_norm_gated", "worker",
                     ("o", "z"), ("o_norm",)),
        TopologyNode("o_proj", "worker", ("o_norm",), ("gdn_out",)),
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
def mlp_topology(config: Qwen36Config = QWEN36_TOY) -> Topology:
    # The intermediate / hidden widths from config scale the DRAM sizes
    # on the WeightRingSpec side (W_gate/W_up: hidden x intermediate;
    # W_down: intermediate x hidden). Per-iter stream tile_rates stay
    # at 1 — one layer per outer iter at decode — so the graph is
    # topology-structural and independent of config shape.
    _ = config
    nodes: List[TopologyNode] = [
        TopologyNode("mlp_h_reader", "streamer", (), ("mlp_h",)),
        TopologyNode("mlp_h_hub", "hub", ("mlp_h",),
                     ("mlp_h_gate", "mlp_h_up")),
        TopologyNode("mlp_gate", "worker",
                     ("mlp_h_gate", "w_mlp_gate"), ("mlp_gate_out",)),
        TopologyNode("mlp_up", "worker",
                     ("mlp_h_up", "w_mlp_up"), ("mlp_up_out",)),
        TopologyNode("mlp_down", "worker",
                     ("mlp_gate_out", "mlp_up_out", "w_mlp_down"),
                     ("mlp_out",)),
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
