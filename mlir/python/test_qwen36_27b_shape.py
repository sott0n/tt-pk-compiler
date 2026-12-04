"""Phase 1 shape foundation: QWEN36_27B config + static emit.

Checks:
- QWEN36_27B config fields match tt-qwen-resident model.py:50-52 and
  common.py:27-28 ground truth.
- qwen36_27b_layer(QWEN36_27B) KernelSpec k/n values flow through the
  config without hardcoded fallback.
- qwen36_27b_problem(QWEN36_27B) plus the role-only gdn_topology /
  attention_topology / decoder_layer_topology run through generate()
  end to end (strategy + MLIR + cpp emit + verify_structure). Device
  execution belongs to Phase 5-6.
- QWEN36_TOY still produces M1-M5-identical KernelSpec values and
  module-level aliases, so the regression-zero rule holds by
  construction.
"""

import os
import sys
import tempfile
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.generate import generate, verify_structure
from tt_pk.params import RoleCount, StrategyParams
from tt_pk.problem import MeshSpec, StateBufferSpec, WeightRingSpec
from tt_pk.qwen36 import qwen36_27b_layer, qwen36_27b_problem
from tt_pk.qwen36_config import QWEN36_27B, QWEN36_TOY
from tt_pk.qwen36_topology import (HIDDEN, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS,
                                   INTERMEDIATE, QKV_OUT,
                                   attention_topology,
                                   decoder_layer_topology, gdn_topology)


def test_resident_ground_truth():
    # Resident model.py:50-52: NK, NV, DK, DV, CONV_K = 16, 48, 128, 128, 4
    assert QWEN36_27B.gdn_num_k_heads == 16
    assert QWEN36_27B.gdn_num_v_heads == 48
    assert QWEN36_27B.gdn_head_dim_k == 128
    assert QWEN36_27B.gdn_head_dim_v == 128
    assert QWEN36_27B.gdn_conv_k == 4
    # Resident model.py:52: NQ, NKV, HD, ROT = 24, 4, 256, 64
    assert QWEN36_27B.num_q_heads == 24
    assert QWEN36_27B.num_kv_heads == 4
    assert QWEN36_27B.head_dim == 256
    assert QWEN36_27B.rot_dim == 64
    # Resident common.py:27-28: HIDDEN = 5120, INTER = 17408
    assert QWEN36_27B.hidden == 5120
    assert QWEN36_27B.intermediate == 17408
    # Layer stack from design memo.
    assert QWEN36_27B.num_gdn_layers == 48
    assert QWEN36_27B.num_attn_layers == 16
    print("[PASS] QWEN36_27B matches resident ground truth")


def test_toy_identity():
    # QWEN36_TOY must preserve the pre-refactor hardcoded values so no
    # M1-M5 test emits a different KernelSpec.
    assert HIDDEN == 4096
    assert HEAD_DIM == 128
    assert NUM_HEADS == 32
    assert NUM_KV_HEADS == 8
    assert INTERMEDIATE == 11008
    assert QKV_OUT == 128 * (32 + 2 * 8)

    layer = qwen36_27b_layer()
    specs = {k.name: (k.k, k.n, k.cost) for k in layer.kernels}
    assert specs["qwen36.qkv_proj"] == (4096, 128 * (32 + 2 * 8), 0)
    assert specs["qwen36.attention"] == (128, 128, 128 * 128 * 32 * 64)
    assert specs["qwen36.o_proj"] == (128 * 32, 4096, 0)
    assert specs["qwen36.mlp_gate"] == (4096, 11008, 0)
    assert specs["qwen36.mlp_up"] == (4096, 11008, 0)
    assert specs["qwen36.mlp_down"] == (11008, 4096, 0)
    print("[PASS] QWEN36_TOY layer bit-identical to pre-refactor")


def test_real_layer_shapes():
    layer = qwen36_27b_layer(QWEN36_27B)
    specs = {k.name: (k.k, k.n) for k in layer.kernels}
    # qkv_out = head_dim * (num_q + 2*num_kv) = 256 * (24 + 8) = 8192
    assert specs["qwen36.qkv_proj"] == (5120, 8192), specs
    # o_proj input width = head_dim * num_q_heads = 256 * 24 = 6144
    assert specs["qwen36.o_proj"] == (6144, 5120), specs
    assert specs["qwen36.mlp_gate"] == (5120, 17408), specs
    assert specs["qwen36.mlp_up"] == (5120, 17408), specs
    assert specs["qwen36.mlp_down"] == (17408, 5120), specs
    # attention kernel k/n stay per-head (head_dim x head_dim) and track
    # the real head_dim so the cost weighting scales with the model.
    assert specs["qwen36.attention"] == (256, 256), specs
    print("[PASS] QWEN36_27B layer KernelSpec k/n derived from config")


def _toy_rings():
    return (WeightRingSpec("w", stages=3, tile_count=16),)


def _toy_states():
    return (StateBufferSpec("kv", tile_count=4),)


def _run_generate(name, topology, params):
    prob = qwen36_27b_problem(QWEN36_27B)
    prob = replace(prob, mesh=MeshSpec(),
                   weight_rings=_toy_rings(),
                   state_buffers=_toy_states())
    out = tempfile.mkdtemp(prefix=f"gen_27b_{name}_")
    res = generate(prob, topology, params, out)
    verify_structure(res)
    # verify_structure already checks cpp slot coverage and MLIR brackets;
    # the real check here is that the real-shape problem_name flowed into
    # the artifacts.
    with open(res.mlir_path) as f:
        mlir = f.read()
    assert topology.name in mlir, f"{name}: topology name missing from MLIR"
    print(f"[PASS] 27B static emit {name}: "
          f"{len(res.cpp_paths)} cpp at {res.out_dir}")


def test_real_problem_generates():
    # gdn_topology: 11 nodes (1 streamer, 9 workers, 1 tail).
    _run_generate(
        "gdn", gdn_topology(),
        StrategyParams(roles=RoleCount(streamer=1, worker=9, tail=1)))
    # attention_topology: 8 nodes (3 streamer, 3 worker, 1 hub, 1 tail).
    _run_generate(
        "attention", attention_topology(),
        StrategyParams(roles=RoleCount(streamer=3, worker=3, hub=1, tail=1)))
    # decoder_layer_topology: 6 workers (legacy Transformer).
    _run_generate(
        "decoder_layer", decoder_layer_topology(),
        StrategyParams(roles=RoleCount(worker=6)))


def main():
    test_resident_ground_truth()
    test_toy_identity()
    test_real_layer_shapes()
    test_real_problem_generates()
    print("[ALL PASS] Phase 1 shape foundation OK")


if __name__ == "__main__":
    main()
