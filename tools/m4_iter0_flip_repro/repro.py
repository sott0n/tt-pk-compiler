"""Minimal reproducer for the "iter-0 process-boundary flip" bug.

Observed bug (pre-fix): after `ttnn.close_device` and a subsequent
`ttnn.open_device` from a FRESH python process, the first compute kernel
chain's iter-0 output is corrupted into a deterministic-wrong broadcast
(e.g. 9.0 instead of -2.3). Same program, same input, same build. Only
`tt-smi -r` clears the carrier.

Repro surface: the M3 agent-side GDN chain (test_gdn_m3_v2_verify.py). It
is the smallest existing script that reaches iter 0 through the
qkvzba/conv/l2norm/rms_norm/o_proj matmul chain; smaller single-kernel
probes do not exhibit the flip because the chain is required to amplify
the L1 carrier into a visible broadcast at the output tile.

How to reproduce the flip in under a minute
-------------------------------------------
On a BH p150 host with the test workspace at ..worktrees/m4-flip-rootcause:

  # 1) Cleanse the device to a known-clean HW state.
  tt-smi -r 3,2,1,0

  # 2) Launch the UNFIXED variant (unset TT_METAL_CLEAR_L1) 3-6 times.
  for k in 1 2 3 4 5; do
      echo "=== RUN $k ===";
      env -u TT_METAL_CLEAR_L1 \
      TT_PK_ITERS=48 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
      python3 mlir/python/test_gdn_m3_v2_verify.py 2>&1 | \
          grep -E 'got\[0|iter=0\s' | head -2
  done

Expected on silicon:
  RUN 1: got[0,:4]=[-2.3125, ...] iter=0 max_abs=2.5e-03 pcc=+1  (PASS)
  RUN 2: got[0,:4]=[ 9.0,    ...] iter=0 max_abs=1.1e+01 pcc=-1  (FAIL)
  RUN 3..N: got[0,:4]=[ 9.0, ...]                                 (FAIL)

How to confirm the fix
----------------------
Repeat the loop without unsetting TT_METAL_CLEAR_L1 (the test file now
sets it at import time), after a tt-smi reset:

  tt-smi -r 3,2,1,0
  for k in 1 2 3 4 5 6 7 8 9 10; do
      echo "=== RUN $k ===";
      TT_PK_ITERS=48 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
      python3 mlir/python/test_qwen36_decode_48_16_verify.py 2>&1 | \
          grep -E 'overall=|per-iter' | head -2
  done

Expected: 10/10 runs report "overall=PASS" and "gdn per-iter pass=48/48
converge_iter=0".

Root cause (one-line)
---------------------
tt-metal close_device + open_device cycle re-boots the Tensix RISC cores
(so TRISC `dest_offset_id` globals reset, DST is zeroed) but does NOT
touch non-mailbox L1 unless TT_METAL_CLEAR_L1=1. L1 regions adjacent to
the compiler's CB layout retain the previous process's final bytes, and
the compute chain's first matmul/pack lands on top of that residue
before it is naturally overwritten.
"""
import os
import sys


def main():
    # Smoke check: just emit the loop snippet above so this file is also
    # executable as a "print the exact repro commands" utility.
    print(__doc__)


if __name__ == "__main__":
    main()
