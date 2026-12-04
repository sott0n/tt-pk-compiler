"""Qwen3.6-27B shape config.

One frozen record of every shape number the compiler needs to emit for
Qwen3.6-27B's decode layer: attention projection widths, GQA head counts,
GDN state dims (NK/NV/DK/DV/CONV_K), and dense-MLP width. QWEN36_27B
mirrors tt-qwen-resident's model.py NK/NV/DK/DV/CONV_K and NQ/NKV/HD/ROT
plus common.py HIDDEN / INTER. QWEN36_TOY preserves the former hardcoded
toy shape so M1-M5 tests keep binary-identical output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Qwen36Config:
    name: str

    # Dense widths.
    hidden: int
    intermediate: int

    # Attention (GQA): Q heads, KV heads, per-head dim, rotary dim.
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rot_dim: int

    # Gated DeltaNet: K-head count, V-head count, K dim, V dim, conv-K.
    gdn_num_k_heads: int
    gdn_num_v_heads: int
    gdn_head_dim_k: int
    gdn_head_dim_v: int
    gdn_conv_k: int

    # Layer stack.
    num_gdn_layers: int
    num_attn_layers: int

    # Attention / state sizing. `max_pos` is the longest sequence (prompt
    # tokens + generation budget) one slot of the KV cache must hold;
    # resident uses `max_len + 64` per request, the compiler takes it as
    # a single scalar so the host's DRAM region = tile_count * ring_depth
    # stays well defined. `kv_block` is the KV position tiles one
    # attention worker streams per block (resident model.py KV_BLOCK),
    # setting the L1 streaming window independent of context length.
    max_pos: int = 2048
    kv_block: int = 8

    # Per-weight dtype policy. Each entry (ring_name, dtype) names one
    # WeightRingSpec and the dtype it carries in L1, so strategy sizes
    # the CB with the right per-tile byte count and codegen emits the
    # matching CB format. Ring names absent here default to "bf16", which
    # keeps QWEN36_TOY bit-identical to Phase 1-3 output. Dtype strings
    # accept either the TTNN spelling (bfp8_b / bfp4_b / fp32) or the
    # tt-mlir canonical form (bfp_bf8 / bfp_bf4 / f32); codegen_types
    # canonical_dtype() maps them. QWEN36_27B mirrors tt-qwen-resident
    # model.py PROJ_DT / OUT_DT / GU_DT / DOWN_DT.
    weight_dtypes: Tuple[Tuple[str, str], ...] = ()

    @property
    def qkv_out(self) -> int:
        return self.head_dim * (self.num_q_heads + 2 * self.num_kv_heads)

    @property
    def attn_out(self) -> int:
        return self.head_dim * self.num_q_heads

    def dtype_for(self, weight_name: str) -> str:
        for name, dtype in self.weight_dtypes:
            if name == weight_name:
                return dtype
        return "bf16"


QWEN36_TOY = Qwen36Config(
    name="qwen36_toy",
    hidden=4096,
    intermediate=11008,
    num_q_heads=32,
    num_kv_heads=8,
    head_dim=128,
    rot_dim=64,
    gdn_num_k_heads=16,
    gdn_num_v_heads=48,
    gdn_head_dim_k=128,
    gdn_head_dim_v=128,
    gdn_conv_k=4,
    num_gdn_layers=48,
    num_attn_layers=16,
)


# Dtype policy for tt-qwen-resident Qwen3.6-27B, matching model.py's
# PROJ_DT / OUT_DT / GU_DT / DOWN_DT constants. Attention weights carry
# the "attn_" prefix because qwen36_decode_topology renames attention
# streams through _rename_streams("attn"). Weights not listed here (GDN
# fused qkvzba, conv taps, A_log, rms gains) stay bf16 pending explicit
# resident references; Phase 5 refines them when the compute body needs
# them.
_QWEN36_27B_WEIGHT_DTYPES: Tuple[Tuple[str, str], ...] = (
    ("attn_w_qkv", "bfp8_b"),
    ("attn_w_o", "bfp8_b"),
    ("w_o", "bfp8_b"),
    ("w_mlp_gate", "bfp4_b"),
    ("w_mlp_up", "bfp4_b"),
    ("w_mlp_down", "bfp8_b"),
    ("w_head", "bfp8_b"),
)


QWEN36_27B = Qwen36Config(
    name="qwen36_27b",
    hidden=5120,
    intermediate=17408,
    num_q_heads=24,
    num_kv_heads=4,
    head_dim=256,
    rot_dim=64,
    gdn_num_k_heads=16,
    gdn_num_v_heads=48,
    gdn_head_dim_k=128,
    gdn_head_dim_v=128,
    gdn_conv_k=4,
    num_gdn_layers=48,
    num_attn_layers=16,
    weight_dtypes=_QWEN36_27B_WEIGHT_DTYPES,
)
