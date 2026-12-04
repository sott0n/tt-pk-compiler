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

    @property
    def qkv_out(self) -> int:
        return self.head_dim * (self.num_q_heads + 2 * self.num_kv_heads)

    @property
    def attn_out(self) -> int:
        return self.head_dim * self.num_q_heads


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
)
