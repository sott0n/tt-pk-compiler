# M4 iter-0 process-boundary flip — reproducer

## What it reproduces

Pre-fix: the first compute kernel chain launched after a FRESH
`ttnn.open_device` (from a new python process) returns the correct
iter-0 output on the *first* process after a `tt-smi -r`, then every
subsequent python process returns a corrupted iter-0 broadcast (e.g.
9.0 instead of the algebraic -2.3125) until the device is reset again.

## Repro in under a minute

```
cd <this worktree root>
tt-smi -r 3,2,1,0
for k in 1 2 3 4 5; do
    echo "=== RUN $k ===";
    env -u TT_METAL_CLEAR_L1 \
    TT_PK_ITERS=48 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
    python3 mlir/python/test_gdn_m3_v2_verify.py 2>&1 | \
        grep -E 'got\[0|iter=0\s' | head -2
done
```

Expected on BH p150 (unfixed):

```
RUN 1: got[0,:4]=[-2.3125, ...]  max_abs=2.5e-03  pcc=+1   PASS
RUN 2: got[0,:4]=[ 9.0,    ...]  max_abs=1.1e+01  pcc=-1   FAIL
RUN 3..5: got[0,:4]=[ 9.0, ...]                             FAIL
```

## Fix verification (post-fix)

The fix sets `TT_METAL_CLEAR_L1=1` at module import in both
`mlir/python/test_gdn_m3_v2_verify.py` and
`mlir/python/test_qwen36_decode_48_16_verify.py`. Rerun without
unsetting it:

```
tt-smi -r 3,2,1,0
for k in 1 2 3 4 5 6 7 8 9 10; do
    echo "=== RUN $k ===";
    TT_PK_ITERS=48 TT_METAL_OPERATION_TIMEOUT_SECONDS=30 \
    python3 mlir/python/test_qwen36_decode_48_16_verify.py 2>&1 | \
        grep -E 'overall=|per-iter' | head -2
done
```

Expected (fixed): 10/10 runs report
`[verify] gdn per-iter pass=48/48 converge_iter=0` and
`[verify] overall=PASS`.

## Root cause

tt-metal's `close_device` asserts RISC reset on the Tensix cores; on a
subsequent `open_device` it reloads the BRISC/NCRISC/TRISC ELFs and
reruns `brisc::device_setup()`, which re-zeros DST via
`core.ex_zeroacc` and reinits the Tensix semaphores. But non-mailbox L1
(kernel binary regions, CB buffer memory, SRCA/SRCB ping-pong areas,
LLK-private L1 bands) is NOT touched. The previous process's final
bytes stay in L1 across the close+open boundary, and the compiler's
compute chain's first matmul/pack cycle lands on top of those bytes
before the producer path can overwrite them. Because the chain is
multi-stage and matmul accumulates into DST, a small L1 residue at any
upstream node amplifies into a visible broadcast at the GDN output.

tt-metal already has a knob for exactly this hygiene gap —
`TT_METAL_CLEAR_L1=1` makes `RiscFirmwareInitializer::
initialize_and_launch_firmware` zero L1 on every open_device. It is
off by default (one multicast L1 zero per open costs ~ms and is
unnecessary for workloads that fully overwrite everything they read).
For first-light persistent-kernel workloads the chain depends on bytes
near the CB boundaries that are not always covered by the natural
producer→consumer flow in iter 0, so the flag has to be on.

## Why not a compiler-side fix

The carrier is cross-process L1 state at addresses tt-metal manages
(dispatch mailboxes, LLK private L1 bands, pack/unpack ping-pong
regions). A compute kernel cannot zero those regions without breaking
LLK invariants, and a BRISC prologue that zeros user CB regions
wouldn't cover the LLK-private bands that are the actual carrier. The
right scope for the fix is tt-metal's open-device L1 hygiene, which
`TT_METAL_CLEAR_L1=1` already provides.

## Evidence

- Job 803 / 807 (pre-fix, same test, M3 solo): first run PASS or FAIL
  depending on device history, subsequent runs stuck at FAIL until
  reset.
- Job 809 (pre-fix): after `tt-smi -r`, run 1 PASS (max_abs=2.475e-03,
  pcc=+1); runs 2-6 FAIL (output=9.0 broadcast).
- Job 813 (pre-fix, single process with 5 generic_op calls on one
  open): all 5 PASS. So the carrier is NOT HW state that survives a
  program launch; it is close+open-boundary state.
- Job 815 (pre-fix, same-process close+open cycle between runs): run
  1 PASS, runs 2-5 FAIL. Confirms close+open is the boundary that
  leaks state.
- Job 823 (pre-fix + `TT_METAL_CLEAR_L1=1`): runs 1-5 PASS. Confirms
  L1 clear is the fix.
- Job 825 / 827 (post-fix on full M4 test): 10/10 PASS with
  `converge_iter=0`.

Full logs at `/tmp/tt-device-mcp-1001/state/2026-12-01_*_{803,807,809,
813,815,823,825,827}.log`.
