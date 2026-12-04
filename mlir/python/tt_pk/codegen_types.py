"""Shared dataclasses used by both schedule building and backend emission.

Lives outside codegen.py so resident.py can reference the types without a
circular import.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class CBSpec:
    """One CB that lives on a set of cores."""
    buffer_index: int
    dtype: str
    page_size: int
    tile_count: int
    cores: Tuple[Tuple[int, int], ...] = ()

    def total_size(self) -> int:
        return self.tile_count * self.page_size


@dataclass(frozen=True)
class SemSpec:
    """One tt-metal semaphore the runtime creates in the program."""
    id: int
    producer: str = ""
    consumer: str = ""
    initial_value: int = 0
    cores: Tuple[Tuple[int, int], ...] = ()


# Per-dtype 32x32 tile byte count, keyed by tt-mlir's DataType enum
# spelling (what `ttcore::getTileSizeBytes` returns and what the TTNN
# parser accepts in `#ttnn.kernel_cb_format<dtype = ...>`). Shared by the
# MLIR emit path and the strategy L1 budget check so the two cannot drift.
TILE_BYTES_BY_DTYPE: Dict[str, int] = {
    "f32": 4096,
    "f16": 2048,
    "bf16": 2048,
    "bfp_f8": 1088,
    "bfp_bf8": 1088,
    "bfp_f4": 576,
    "bfp_bf4": 576,
    "bfp_f2": 320,
    "bfp_bf2": 320,
    "u32": 4096,
    "u16": 2048,
    "u8": 1024,
    "si32": 4096,
    "i1": 1024,
}


# Friendly-name aliases for the user-facing spec dtype strings. TTNN
# Python uses "bfp8_b" / "fp32"; tt-mlir prints "bfp_bf8" / "f32". Keep
# both so specs and codegen can speak either form without a conversion
# dance at every call site.
_CANONICAL_DTYPE: Dict[str, str] = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "f16": "f16",
    "float16": "f16",
    "bfp8_b": "bfp_bf8",
    "bfloat8_b": "bfp_bf8",
    "bfp_bf8": "bfp_bf8",
    "bfp_f8": "bfp_f8",
    "bfp4_b": "bfp_bf4",
    "bfloat4_b": "bfp_bf4",
    "bfp_bf4": "bfp_bf4",
    "bfp_f4": "bfp_f4",
    "bfp2_b": "bfp_bf2",
    "bfp_bf2": "bfp_bf2",
    "bfp_f2": "bfp_f2",
    "f32": "f32",
    "fp32": "f32",
    "float32": "f32",
    "u32": "u32",
    "uint32": "u32",
    "u16": "u16",
    "uint16": "u16",
    "u8": "u8",
    "uint8": "u8",
    "si32": "si32",
    "int32": "si32",
    "i1": "i1",
    "bool": "i1",
}


def canonical_dtype(dtype: str) -> str:
    """Map any user-facing dtype string to its tt-mlir enum spelling.

    Raises ValueError for unknown names so a spec typo cannot silently
    size a CB as bf16 (the previous fallback).
    """
    canon = _CANONICAL_DTYPE.get(dtype, dtype)
    if canon not in TILE_BYTES_BY_DTYPE:
        raise ValueError(
            f"unknown dtype {dtype!r}; aliases: "
            f"{sorted(_CANONICAL_DTYPE)}; canonicals: "
            f"{sorted(TILE_BYTES_BY_DTYPE)}")
    return canon


def tile_bytes(dtype: str) -> int:
    """L1 bytes per 32x32 tile for the given dtype, friendly name or canonical."""
    return TILE_BYTES_BY_DTYPE[canonical_dtype(dtype)]


# math_fidelity policy mirrors tt-qwen-resident model.py:
#   streamer / head / attn compute (bf16 x bf16) -> HiFi4
#   worker compute (bfp8_b x bf16)               -> HiFi2
#   gate/up (bfp4_b x bf16)                      -> LoFi
# The compiler picks the fidelity from the lower-precision operand so a
# bfp4 weight pulled against a bf16 activation lands on LoFi, matching
# the lowest-fidelity LLK the operand pair supports.
def math_fidelity_for(weight_dtype: str, input_dtype: str = "bf16") -> str:
    w = canonical_dtype(weight_dtype)
    i = canonical_dtype(input_dtype)
    if w in ("bfp_bf4", "bfp_f4") or i in ("bfp_bf4", "bfp_f4"):
        return "lofi"
    if w in ("bfp_bf8", "bfp_f8") or i in ("bfp_bf8", "bfp_f8"):
        return "hifi2"
    return "hifi4"
