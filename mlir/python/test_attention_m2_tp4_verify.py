"""M2 agent-side: Qwen3.6-27B attention on 4-chip TP mesh (bh_qb1, tyo-bh-qb1).

Reuses the M1 chunk kernel (1 core x 8 heads x 2 kv_heads fused) and
distributes Q/K/V across 4 dies via a 1x4 mesh. Each die runs one
ttnn.generic on its per-die slice; host concatenates the 4 output slices
into the full [32, 4096] attention output.

Operand shapes per die: Q[32, 1024], K[64, 256], V[64, 256], O[32, 1024].
Mesh shape: 1x4 (tp_axis=4).

Host machine has 4 BH p150 chips with ethernet links disabled; ttrt opens
them as a logical 1x4 mesh over PCIe. True QB2 eth-mesh perf comes in a
later milestone.

Convention matches M1 (tt-qwen-resident model.py): scale 1/sqrt(HD) folded
into Q host-side.
"""

import os
import subprocess
import sys
import tempfile
import math

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt_pk.codegen_types import CBSpec
from tt_pk.problem import ComputeKernelConfig, KernelEntry
from tt_pk.resident import ResidentOp, ResidentSchedule
from tt_pk.codegen import emit_ttnn_generic

import test_attention_m1_verify as m1


_HEAD_DIM = 128
_NUM_HEADS = 32
_NUM_KV_HEADS = 8
_GQA_RATIO = _NUM_HEADS // _NUM_KV_HEADS
_HIDDEN = _NUM_HEADS * _HEAD_DIM
_KV_DIM = _NUM_KV_HEADS * _HEAD_DIM
_HD_TILES = _HEAD_DIM // 32
_L = 2
_SEQ_Q = 32
_SEQ_K = _L * 32

# 1 die = 1/4 of the heads. Mesh distributes 4 dies.
_CHUNK_HEADS = 8
_CHUNK_KV_HEADS = _CHUNK_HEADS // _GQA_RATIO
_NUM_CHUNKS = _NUM_HEADS // _CHUNK_HEADS
_CHUNK_HIDDEN = _CHUNK_HEADS * _HEAD_DIM
_CHUNK_KV_DIM = _CHUNK_KV_HEADS * _HEAD_DIM

_MESH_SHAPE = (1, 4)
_CORES = ((0, 0),)
_LOCAL_NUM_HEADS = _CHUNK_HEADS
_LOCAL_NUM_KV_HEADS = _CHUNK_KV_HEADS
_Q_TILES = _LOCAL_NUM_HEADS * _HD_TILES


_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
_OPT = os.path.join(_ROOT, "third_party", "tt-mlir", "build", "bin",
                    "ttmlir-opt")
_XLATE = os.path.join(_ROOT, "third_party", "tt-mlir", "build", "bin",
                      "ttmlir-translate")


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{r.stderr}")


def _emit_mesh_fb(out_dir):
    cfg = ComputeKernelConfig(
        math_fidelity="hifi4", fp32_dest_acc_en=False,
        dst_full_sync_en=False, bfp8_pack_precise=False,
        math_approx_mode=False)
    core = _CORES
    reader_ct = (("cb_buffer_index", 0), ("cb_buffer_index", 1),
                 ("cb_buffer_index", 2), ("cb_buffer_index", 3),
                 _LOCAL_NUM_HEADS, _GQA_RATIO, _LOCAL_NUM_KV_HEADS,
                 _L, _HD_TILES)
    writer_ct = (("cb_buffer_index", 8), _Q_TILES)
    compute_ct = (("cb_buffer_index", 0), ("cb_buffer_index", 1),
                  ("cb_buffer_index", 2), ("cb_buffer_index", 3),
                  ("cb_buffer_index", 4), ("cb_buffer_index", 5),
                  ("cb_buffer_index", 6), ("cb_buffer_index", 7),
                  ("cb_buffer_index", 8),
                  _LOCAL_NUM_HEADS, _GQA_RATIO, _LOCAL_NUM_KV_HEADS,
                  _L, _HD_TILES)
    reader_rt = (("address_of_tensor", 0),
                 ("address_of_tensor", 1),
                 ("address_of_tensor", 2))
    writer_rt = (("address_of_tensor", 3),)
    entries = (
        KernelEntry("reader", m1._READER_ATTN, core,
                    ct_args=reader_ct, common_rt_args=reader_rt),
        KernelEntry("writer", m1._WRITER_ATTN, core,
                    ct_args=writer_ct, common_rt_args=writer_rt),
        KernelEntry("compute", m1._COMPUTE_ATTN, core,
                    compute_config=cfg, ct_args=compute_ct),
    )
    cbs = (
        CBSpec(buffer_index=0, dtype="bf16", page_size=2048,
               tile_count=_HD_TILES * 2, cores=core),
        CBSpec(buffer_index=1, dtype="bf16", page_size=2048,
               tile_count=_L * _HD_TILES * 2, cores=core),
        CBSpec(buffer_index=2, dtype="bf16", page_size=2048,
               tile_count=_L * _HD_TILES * 2, cores=core),
        CBSpec(buffer_index=3, dtype="bf16", page_size=2048,
               tile_count=1, cores=core),
        CBSpec(buffer_index=4, dtype="bf16", page_size=2048,
               tile_count=_L, cores=core),
        CBSpec(buffer_index=5, dtype="bf16", page_size=2048,
               tile_count=1, cores=core),
        CBSpec(buffer_index=6, dtype="bf16", page_size=2048,
               tile_count=_L, cores=core),
        CBSpec(buffer_index=7, dtype="bf16", page_size=2048,
               tile_count=1, cores=core),
        CBSpec(buffer_index=8, dtype="bf16", page_size=2048,
               tile_count=_HD_TILES * 2, cores=core),
    )
    op = ResidentOp(
        kernel_name="qwen36.attention",
        cores=core,
        consumes=("Q", "K", "V"), produces="O",
        k=_SEQ_Q, n=_CHUNK_HIDDEN, dtype="bf16",
        compute_config=cfg, kernels=entries, cbs=cbs,
        operand_shapes=(("Q", (_SEQ_Q, _CHUNK_HIDDEN)),
                        ("K", (_SEQ_K, _CHUNK_KV_DIM)),
                        ("V", (_SEQ_K, _CHUNK_KV_DIM)),
                        ("O", (_SEQ_Q, _CHUNK_HIDDEN))))
    text = emit_ttnn_generic(ResidentSchedule(
        model_name="qwen36_attn_m2_tp4", hardware="bh_qb1", ops=(op,)),
        operand_memspace="l1_block_sharded",
        mesh_shape=f"{_MESH_SHAPE[0]}x{_MESH_SHAPE[1]}")

    mlir = os.path.join(out_dir, "qwen_attn_m2_tp4.mlir")
    reg = os.path.join(out_dir, "qwen_attn_m2_tp4_reg.mlir")
    fb = os.path.join(out_dir, "qwen_attn_m2_tp4.ttnn")
    with open(mlir, "w") as f:
        f.write(text)
    print(f"[mlir] wrote {mlir} ({os.path.getsize(mlir)} B)", flush=True)
    sysdesc_arg = "--ttcore-register-device"
    sysdesc_env = os.environ.get("SYSTEM_DESC_PATH")
    if sysdesc_env:
        sysdesc_arg = f"--ttcore-register-device=system-desc-path={sysdesc_env}"
    _run([_OPT, sysdesc_arg, mlir, "-o", reg])
    _run([_XLATE, "--ttnn-to-flatbuffer", reg, "-o", fb])
    print(f"[fb] wrote {fb} ({os.path.getsize(fb)} B)", flush=True)
    return fb


def _torch_ref(q_raw, k, v):
    import torch
    def bf(t): return t.to(torch.bfloat16)
    scale = 1.0 / math.sqrt(_HEAD_DIM)
    q = bf(q_raw * scale)

    q_h = q.float().reshape(_SEQ_Q, _NUM_HEADS, _HEAD_DIM).permute(1, 0, 2)
    k_h = k.float().reshape(_SEQ_K, _NUM_KV_HEADS, _HEAD_DIM).permute(1, 0, 2)
    v_h = v.float().reshape(_SEQ_K, _NUM_KV_HEADS, _HEAD_DIM).permute(1, 0, 2)
    k_e = k_h.repeat_interleave(_GQA_RATIO, dim=0)
    v_e = v_h.repeat_interleave(_GQA_RATIO, dim=0)

    S = bf(torch.matmul(q_h, k_e.transpose(-1, -2)))
    P = bf(torch.softmax(S.float(), dim=-1))
    O_h = bf(torch.matmul(P.float(), v_e.float()))
    O = O_h.permute(1, 0, 2).reshape(_SEQ_Q, _HIDDEN)
    return q, O


def _split_shards(t, dim_cols, n_shards, chunk_width):
    """Return list of n_shards contiguous slices along dim 1."""
    return [t[:, c * chunk_width:(c + 1) * chunk_width].contiguous()
            for c in range(n_shards)]


def main():
    import torch
    import ttrt, ttrt.binary, ttrt.runtime
    from ttrt.common.util import (
        Binary, FileManager, Logger, create_tensor, convert_input_layouts,
        convert_runtime_to_torch_tensor,
    )

    out_dir = os.environ.get("VERIFY_OUT_DIR") or tempfile.mkdtemp()
    os.makedirs(out_dir, exist_ok=True)
    fb_path = _emit_mesh_fb(out_dir)
    print(f"[emit] {fb_path} ({os.path.getsize(fb_path)} B)")

    logger = Logger()
    fm = FileManager(logger)
    bin_obj = Binary(logger, fm, fb_path)
    bin_obj.check_version()
    program = bin_obj.get_program(0)
    for i, inp in enumerate(program.inputs):
        print(f"[meta] input[{i}] shape={inp['desc']['shape']}")
    for i, o in enumerate(program.outputs):
        print(f"[meta] output[{i}] shape={o['desc']['shape']}")
    print(f"[meta] program.mesh_shape={program.mesh_shape}")

    torch.manual_seed(0)
    q_raw = (torch.rand(_SEQ_Q, _HIDDEN, dtype=torch.float32) * 0.2 - 0.1)
    k = (torch.rand(_SEQ_K, _KV_DIM, dtype=torch.float32) * 0.2 - 0.1).to(torch.bfloat16)
    v = (torch.rand(_SEQ_K, _KV_DIM, dtype=torch.float32) * 0.2 - 0.1).to(torch.bfloat16)
    q, ref = _torch_ref(q_raw, k, v)

    q_shards = _split_shards(q, _HIDDEN, _NUM_CHUNKS, _CHUNK_HIDDEN)
    k_shards = _split_shards(k, _KV_DIM, _NUM_CHUNKS, _CHUNK_KV_DIM)
    v_shards = _split_shards(v, _KV_DIM, _NUM_CHUNKS, _CHUNK_KV_DIM)
    print(f"[host] Q shards: {[tuple(s.shape) for s in q_shards]}")
    print(f"[host] K shards: {[tuple(s.shape) for s in k_shards]}")
    print(f"[host] V shards: {[tuple(s.shape) for s in v_shards]}")

    # Build multi-device inputs: each input is a list of 4 shards, one per
    # die. create_tensor dispatches to create_multi_device_borrowed_host_tensor
    # when len(shards) > 1.
    program.input_tensors = [q_shards, k_shards, v_shards]
    program.output_tensors = [
        [torch.zeros(_SEQ_Q, _CHUNK_HIDDEN, dtype=torch.bfloat16)
         for _ in range(_NUM_CHUNKS)]]

    # program.mesh_shape reads a flatbuffer meta field the current codegen
    # does not set; force the mesh we compiled for.
    msh = _MESH_SHAPE
    mo = ttrt.runtime.MeshDeviceOptions()
    mo.mesh_shape = msh
    print(f"[dev] opening mesh {msh} (program reported {program.mesh_shape})",
          flush=True)
    dev = ttrt.runtime.open_mesh_device(mo)
    try:
        inputs = [create_tensor(ts, msh) for ts in program.input_tensors]
        print(f"[dev] inputs built: {len(inputs)} multi-device tensors", flush=True)
        inputs = convert_input_layouts(dev, inputs, bin_obj.fbb, 0)
        print(f"[dev] inputs converted; submitting", flush=True)
        outs = ttrt.runtime.submit(dev, bin_obj.fbb, 0, inputs)
        ttrt.runtime.wait(outs)
        print(f"[dev] wait returned; to_host", flush=True)
        host = ttrt.runtime.to_host(outs[0], untilize=True)
        print(f"[dev] to_host shards: {len(host)}", flush=True)
        got_shards = [convert_runtime_to_torch_tensor(h) for h in host]
    finally:
        ttrt.runtime.close_mesh_device(dev)

    for i, s in enumerate(got_shards):
        print(f"[got] shard {i} shape={tuple(s.shape)}")

    got = torch.cat(got_shards, dim=1)
    print(f"[got] concat shape={tuple(got.shape)}")

    got_f, ref_f = got.float(), ref.float()
    max_abs = (got_f - ref_f).abs().max().item()
    g = got_f.reshape(-1); r = ref_f.reshape(-1)
    pcc = (g @ r / (g.norm() * r.norm())).item()
    print(f"[verify] max_abs={max_abs:.3e}  pcc={pcc:.6f}  shape={tuple(got.shape)}")
    print(f"[verify] ref[0,:4]={ref_f[0,:4].tolist()}")
    print(f"[verify] got[0,:4]={got_f[0,:4].tolist()}")
    print(f"[verify] ref[0,2048:2052]={ref_f[0,2048:2052].tolist()}")
    print(f"[verify] got[0,2048:2052]={got_f[0,2048:2052].tolist()}")
    print(f"[verify] ref[0,-4:]={ref_f[0,-4:].tolist()}")
    print(f"[verify] got[0,-4:]={got_f[0,-4:].tolist()}")
    if max_abs < 5e-3 and pcc > 0.999:
        print(f"[PASS] qwen3.6 attention M2 4-chip TP mesh within +/-5e-3")
    else:
        print(f"[FAIL] max_abs={max_abs:.3e} pcc={pcc:.6f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
