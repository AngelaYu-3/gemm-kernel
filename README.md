# gemm-kernel

Progressively optimized single-precision matrix multiplication (SGEMM) kernels in CUDA, loosely following [siboehm's CUDA matmul worklog](https://siboehm.com/articles/22/CUDA-MMM). Each kernel is benchmarked and checked for correctness against a CPU reference.

## Results

4096 × 4096 × 4096 SGEMM on an **NVIDIA Tesla T4** (Google Colab, CUDA 13.0), averaged over 10 runs after a warm-up.

| Kernel | Time (ms) | GFLOPS | Speedup vs. naive |
|---|---|---|---|
| 1. Naive | 2224.41 | 61.79 | 1.00x |
| 2. Global memory coalescing | 290.22 | 473.57 | **7.66x** |

![](outputs/results.png)

## Running

```bash
make run          # build and run all kernels
./sgemm 2         # run a single kernel
make ARCH=sm_80   # build for a different GPU (default sm_75 = T4)
```

## Project structure

```
kernels/1_naive.cuh       kernel 1 + launch config
kernels/2_coalesced.cuh   kernel 2 + launch config
sgemm.cu                  shared harness: setup, correctness check, timing, reporting
```

Correctness: A and B are filled with random values, and 100 random entries of C are compared against a CPU dot product (PASS if max error < 1e-2). Random inputs matter here: with all-ones inputs every entry equals K, so indexing bugs would go unnoticed.

## Kernel 1: Naive

- One thread per output element. Each thread computes one entry of C as a full dot product over K.
- 32×32 thread blocks tile the M×N output, with `CEIL_DIV` sizing the grid and a bounds check for dimensions that aren't multiples of 32.
- No shared memory or data reuse: every thread reads its row of A and column of B directly from global memory.
- **Memory access pattern:** threads in a warp differ in `threadIdx.x`, so they step down *rows* of C:
  - `A[x*K + i]`: adjacent threads read addresses K floats apart, so the reads are **uncoalesced**
  - `B[i*N + y]`: every thread in the warp reads the same address, which is a **broadcast** (one load for the whole warp)
  - `C[x*N + y]`: writes are N floats apart, so they're **uncoalesced**
- **Bottleneck:** memory-bound. Far more global memory transactions than needed for the work done.

## Kernel 2: Global Memory Coalescing

- Same math and same number of threads (1024 per block); only the **thread-to-output mapping** changes.
- The block becomes 1D, with `x = threadIdx.x / 32` and `y = threadIdx.x % 32`, so threads in a warp share a row and step across consecutive *columns* of C:
  - `A[x*K + i]`: same address across the warp → **broadcast**
  - `B[i*N + y]`: 32 consecutive floats → **coalesced** into a few wide transactions
  - `C[x*N + y]`: contiguous writes → **coalesced**
- **Result:** 7.66x faster than naive (61.8 → 473.6 GFLOPS), from cutting wasted memory traffic alone.

## Next steps

- [ ] Kernel 3: shared memory cache-blocking
- [ ] Add cuBLAS as a performance ceiling (% of cuBLAS)
- [ ] Profile with Nsight Compute (memory throughput per kernel)