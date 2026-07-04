## Problem

33 source files in `sgl-kernel` and `python/sglang/jit_kernel` directly included `<cuda_runtime.h>` without ROCm guards, causing compilation failures on AMD GPUs (MI300X).

This prevented **speculative decoding (EAGLE/MTP)** from working on ROCm, as the draft model's JIT kernels could not compile without the CUDA header that doesn't exist in the ROCm environment.

## Root Cause

These files were added without `#ifdef USE_ROCM` guards — an oversight since the main development happens on NVIDIA GPUs where `cuda_runtime.h` is always available. The speculative decoding code path was never tested on ROCm, which the official docs confirm: "MTP on AMD is not yet validated."

## Fix

Wrap each unguarded `#include <cuda_runtime.h>` with:

```cpp
#ifndef USE_ROCM
#include <cuda_runtime.h>
#else
#include <hip/hip_runtime.h>
#endif
```

Files already having proper `USE_ROCM` guards were left unchanged.

## Verification

Tested on **AMD MI300X** (gfx942, ROCm 6.4.4, Docker `lmsysorg/sglang-rocm:v0.5.13.post1-rocm700-mi30x-20260616`):

- **Model**: `zai-org/GLM-5.2-FP8` (MoE, DSA, 256 experts, MTP)
- **Config**: `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`
- **Result**: Server starts successfully, speculative decoding works correctly
  - Accept length: 3.33
  - Accept rate: 47%
  - Single-request throughput: **112.5 tok/s** (baseline without spec: 55 tok/s, **2x speedup**)
  - Single-request TPOT: **8.9ms** (baseline: 16.1ms, **-44.7%**)

## Files Changed

33 files across `sgl-kernel/csrc/`, `sgl-kernel/include/`, and `python/sglang/jit_kernel/csrc/` — all `.cu`, `.cuh`, `.h`, and `.hpp` files with unguarded `cuda_runtime.h` includes.
