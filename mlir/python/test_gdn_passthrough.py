"""GDN minimizer: same topology, all compute replaced by passthrough.

Same 11-node GDN topology as test_gdn_m3_v2_verify, same CBs/sems/edges,
same BRISC/NCRISC bodies. Only differences:
  1. Every compute body is a pure cb_in[0] -> cb_out[0] copy.
  2. No BRISC weight/scaler pre-loop init patching.
  3. Numerical check: writer places iter i's data at row i*32; the
     reader feeds a unique value per iter, so correct iter order ends
     in that row holding that value.

Isolates: if this variant still shows the wrap, the bug is purely in
the compiler plumbing and not in any LLK op or CB pre-init. If it
passes, the bug involves one of the complex compute bodies or BRISC
pre-init tiles.

Env:
    TT_PK_ITERS   iteration count (default 8)
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import test_gdn_m3_v2_verify as g


ITERS = int(os.environ.get("TT_PK_ITERS", "8"))


_GAP_MARK = (
    "        // ===== Agent compute here =====\n"
    "        // ===== end =====\n")

_INCLUDES = (
    '#include "api/compute/tile_move_copy.h"\n'
    '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
)


def _passthrough_patch(path, in_cb, out_cbs):
    """Rewrite one compute body to pure passthrough from in_cb to each
    out_cb (one pack per out)."""
    src = open(path).read()
    assert _GAP_MARK in src, f"compute gap not found in {path}"
    src = src.replace(
        '#include "api/compute/eltwise_unary/eltwise_unary.h"\n',
        '#include "api/compute/eltwise_unary/eltwise_unary.h"\n'
        + _INCLUDES + "\n",
    )
    pre_loop = f"    compute_kernel_hw_startup({in_cb}, {out_cbs[0]});\n"
    src = src.replace(
        "    for (uint32_t i = 0; i < iters; i++) {\n",
        pre_loop + "    for (uint32_t i = 0; i < iters; i++) {\n",
    )
    body_parts = []
    for ocb in out_cbs:
        body_parts.extend([
            "        tile_regs_acquire();\n",
            f"        reconfig_data_format_srca({in_cb});\n",
            f"        copy_init({in_cb});\n",
            f"        copy_tile({in_cb}, 0, 0);\n",
            "        tile_regs_commit();\n",
            "        tile_regs_wait();\n",
            f"        pack_tile(0, {ocb});\n",
            "        tile_regs_release();\n",
        ])
    body = "".join(body_parts)
    src = src.replace(_GAP_MARK, body)
    with open(path, "w") as f:
        f.write(src)


_NODE_IO = {
    # (in_cb, [out_cb0, out_cb1, ...]) per node.
    "qkvzba_proj": ("cb_x_norm",
                    ["cb_q", "cb_k", "cb_v", "cb_z",
                     "cb_beta_pre", "cb_a_pre"]),
    "q_conv": ("cb_q", ["cb_q_c"]),
    "k_conv": ("cb_k", ["cb_k_c"]),
    "v_conv": ("cb_v", ["cb_v_c"]),
    "l2norm_q": ("cb_q_c", ["cb_q_n"]),
    "l2norm_k": ("cb_k_c", ["cb_k_n"]),
    "delta_rule": ("cb_q_n", ["cb_o"]),
    "rms_norm_gated": ("cb_o", ["cb_o_norm"]),
    "o_proj": ("cb_o_norm", ["cb_gdn_out"]),
}


def _patch_all_passthrough(out_dir):
    for node, (in_cb, out_cbs) in _NODE_IO.items():
        _passthrough_patch(
            os.path.join(out_dir, f"{node}_compute.cpp"), in_cb, out_cbs)


def main():
    import ttnn
    import torch

    out_dir = os.environ.get("VERIFY_OUT_DIR") or tempfile.mkdtemp(
        prefix="gdn_pass_")
    os.makedirs(out_dir, exist_ok=True)
    result = g._emit_skeletons(out_dir)
    print(f"[gen] {len(result.cpp_paths)} cpp at {out_dir}", flush=True)
    _patch_all_passthrough(out_dir)
    print("[gen] all compute replaced with passthrough", flush=True)

    # Build the same host side as gdn test, but with our iter-unique
    # x[row,0]=iter+1 scheme and a direct-equality check.
    device = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(0)
        x_cpu = torch.zeros(ITERS * 32, g.HIDDEN, dtype=torch.bfloat16)
        for i in range(ITERS):
            x_cpu[i * 32] = torch.full(
                (g.HIDDEN,), float(i + 1), dtype=torch.bfloat16)
        x_tt = ttnn.from_torch(
            x_cpu, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_tt = ttnn.allocate_tensor_on_device(
            ttnn.Shape([ITERS * 32, g.HIDDEN]), ttnn.bfloat16,
            ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)

        L1_BASE = ttnn.get_allocator_base_address(
            device, ttnn.BufferType.L1)
        cbs = g._make_cbs(ttnn, L1_BASE)
        sems = g._make_sems(ttnn)
        # Patch g.ITERS at module level so _make_kernels uses our value.
        g.ITERS = ITERS
        kernels = g._make_kernels(
            ttnn, device, out_dir, L1_BASE, x_tt, out_tt)
        print(f"[host] ITERS={ITERS} cbs={len(cbs)} sems={len(sems)} "
              f"kernels={len(kernels)}", flush=True)
        pd = ttnn.ProgramDescriptor(
            kernels=kernels, semaphores=sems, cbs=cbs)
        ttnn.generic_op([x_tt, out_tt], pd)
        ttnn.synchronize_device(device)

        got = ttnn.to_torch(out_tt).float()
        all_pass = True
        for i in range(ITERS):
            row = i * 32
            val = got[row, 0].item()
            expected = float(i + 1)
            ok = abs(val - expected) < 1e-3
            mark = "PASS" if ok else "FAIL"
            print(f"[verify] iter={i} expected={expected} "
                  f"got={val:.4f} {mark}")
            if not ok:
                all_pass = False
        print(f"[verify] ITERS={ITERS} all_iters_pass={all_pass}")
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
