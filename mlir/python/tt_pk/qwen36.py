"""Qwen3.6 decoder-layer snapshot as an AnalysisProblem.

Shape numbers come from Qwen36Config (default QWEN36_TOY keeps M1-M5
hardcoded behaviour; QWEN36_27B holds the real model). They feed the
search's weighting only; CP3 does not require them to drive an accurate
placement.
"""

from __future__ import annotations

from .problem import (AnalysisProblem, ComputeKernelConfig, DecoderLayerSpec,
                      HardwareSpec, KernelSpec)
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
