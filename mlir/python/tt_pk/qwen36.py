"""Qwen3.6 decoder-layer snapshot as an AnalysisProblem.

Shape numbers come from Qwen36Config (default QWEN36_TOY keeps M1-M5
hardcoded behaviour; QWEN36_27B holds the real model). They feed the
search's weighting only; CP3 does not require them to drive an accurate
placement.
"""

from __future__ import annotations

from typing import Tuple

from .problem import (AnalysisProblem, ComputeKernelConfig, DecoderLayerSpec,
                      HardwareSpec, KernelSpec, WeightRingSpec)
from .qwen36_config import QWEN36_27B, QWEN36_TOY, Qwen36Config


# Weight attention so it gets ~10-15% of the worker grid at Qwen3.6-27B
# shape, roughly the compute share the M0 Resident baseline shows. The
# decode scale factor is a tuning constant; a roofline cost model is a
# later checkpoint.
_ATTN_DECODE_SCALE = 64


def qwen36_27b_layer(config: Qwen36Config = QWEN36_TOY) -> DecoderLayerSpec:
    attn_cost = config.head_dim * config.head_dim * config.num_q_heads * \
        _ATTN_DECODE_SCALE
    return DecoderLayerSpec(kernels=(
        KernelSpec("qwen36.qkv_proj", k=config.hidden, n=config.qkv_out,
                   produces="qkv", consumes=("x_norm",)),
        KernelSpec("qwen36.attention", k=config.head_dim, n=config.head_dim,
                   produces="attn", consumes=("qkv",),
                   cost=attn_cost),
        KernelSpec("qwen36.o_proj", k=config.attn_out, n=config.hidden,
                   produces="attn_proj", consumes=("attn",)),
        KernelSpec("qwen36.mlp_gate", k=config.hidden, n=config.intermediate,
                   produces="gate", consumes=("x_norm2",)),
        KernelSpec("qwen36.mlp_up", k=config.hidden, n=config.intermediate,
                   produces="up", consumes=("x_norm2",)),
        KernelSpec("qwen36.mlp_down", k=config.intermediate, n=config.hidden,
                   produces="mlp_out", consumes=("gate", "up")),
    ))


def bh_p150_hardware() -> HardwareSpec:
    # Blackhole P150 Tensix grid is 13 x 10 (130 workers before reserves).
    # Dispatcher takes column 0, ethernet reserves the top edge; those
    # tiles are blocked out so the search can only land on true workers.
    # Numbers are conservative placeholders until the tt-metal cluster
    # spec is parsed into the compiler.
    reserved = tuple(
        [(0, y) for y in range(10)] +
        [(x, 0) for x in range(1, 13)]
    )
    # Default compute-kernel policy for bf16 matmul on Blackhole: hifi4
    # keeps accuracy; fp32 accumulation and sync flags off is the standard
    # TTNN starting point for a projection kernel. KernelSpec can override.
    policy = ComputeKernelConfig(
        math_fidelity="hifi4",
        fp32_dest_acc_en=False,
        dst_full_sync_en=False,
        bfp8_pack_precise=False,
        math_approx_mode=False,
    )
    return HardwareSpec(name="bh_p150", grid_x=13, grid_y=10,
                        reserved_cores=reserved,
                        default_compute_config=policy)


def qwen36_27b_problem(
    config: Qwen36Config = QWEN36_TOY,
) -> AnalysisProblem:
    return AnalysisProblem(
        model_name=config.name,
        layer=qwen36_27b_layer(config),
        hardware=bh_p150_hardware(),
    )


# Resident-aligned WeightRingSpec tuple for one full decode layer
# (GDN + attention + MLP). Attention ring names carry the "attn_" prefix
# because qwen36_decode_topology pushes attention streams through
# _rename_streams("attn"); rings must name the post-rename stream so the
# strategy's CB lookup finds them. Each ring picks its dtype from the
# Qwen36Config policy, so L1 sizing and MLIR emit read one source of
# truth. Caller-tunable tile counts because the right depth depends on
# the chunking pattern (gdn_resident uses 32 for the fused qkvzba,
# resident attention uses 16 for W_qkv on a p150 1-chip tp).
def qwen36_weight_rings(
    config: Qwen36Config = QWEN36_27B,
    attn_qkv_tiles: int = 16,
    attn_o_tiles: int = 16,
    gdn_qkvzba_tiles: int = 32,
    gdn_conv_tiles: int = 4,
    gdn_a_tiles: int = 1,
    gdn_b_tiles: int = 1,
    gdn_z_tiles: int = 2,
    gdn_o_tiles: int = 16,
    mlp_gate_tiles: int = 16,
    mlp_up_tiles: int = 16,
    mlp_down_tiles: int = 16,
    stages: int = 3,
) -> Tuple[WeightRingSpec, ...]:
    # Ring name == producing stream name == identifier the strategy's
    # weight/activation split keys on. Every stream the GDN weight readers
    # push (w_q_conv, w_k_conv, w_v_conv, w_a, w_b, w_z) must own a ring,
    # otherwise its CB falls back to bf16 and _split_weight_act demotes
    # the edge to an activation (depthwise_conv then picks the wrong
    # operand). See qwen36_topology._GDN_WEIGHT_READERS for the stream
    # names this must mirror.
    def ring(name: str, tile_count: int, nodes: Tuple[str, ...]) -> WeightRingSpec:
        return WeightRingSpec(
            name=name, stages=stages, tile_count=tile_count,
            dtype=config.dtype_for(name), nodes=nodes)
    return (
        ring("attn_w_qkv", attn_qkv_tiles, ("qk",)),
        ring("attn_w_o", attn_o_tiles, ("concat_heads",)),
        ring("w_qkvzba", gdn_qkvzba_tiles, ("qkvzba_proj",)),
        ring("w_q_conv", gdn_conv_tiles, ("q_conv",)),
        ring("w_k_conv", gdn_conv_tiles, ("k_conv",)),
        ring("w_v_conv", gdn_conv_tiles, ("v_conv",)),
        ring("w_a", gdn_a_tiles, ("delta_rule",)),
        ring("w_b", gdn_b_tiles, ("delta_rule",)),
        ring("w_z", gdn_z_tiles, ("rms_norm_gated",)),
        ring("w_o", gdn_o_tiles, ("o_proj",)),
        ring("w_mlp_gate", mlp_gate_tiles, ("mlp_gate",)),
        ring("w_mlp_up", mlp_up_tiles, ("mlp_up",)),
        ring("w_mlp_down", mlp_down_tiles, ("mlp_down",)),
    )
