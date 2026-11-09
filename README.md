# matmul-kernel

## coalescing global memory access
## shared memory caching
## occupancy optimizations

## Kernel 1: Naive Implementation

- One thread per output element — each thread computes exactly one entry of C via a full dot product over K, using `blockIdx`/`threadIdx` to map to a unique (x, y) position in the output matrix.
- 32x32 thread blocks tiling the M x N output, with `CEIL_DIV` sizing the grid so blocks fully cover matrices whose dimensions aren't multiples of 32 (with a bounds check to handle the overhang).
- No shared memory / no data reuse. Every thread re-reads its row of A and column of B directly from global memory, K times each. Threads in the same block reading adjacent rows/columns don't share any of that traffic.
- Uncoalesced-ish access on B where consecutive threads (adjacent x) read the same column pattern of B with stride N, and A access (`A[x*K+i]`) means adjacent threads (varying in x, same y) hit far-apart rows. Access patterns aren't optimized for the GPU's memory coalescing.
- Bottleneck: memory-bound, not compute-bound and massively more global memory traffic than necessary relative to the FLOPs done, so achieved throughput is far below optimal performance.

## Kernel 2: Global Memory Coalescing

- Same algorithm as Kernel 1 (one thread per C element, no shared memory). The only change is how thread IDs map to output positions.
- Switched to a 1D block of 1024 threads and computed `row = threadIdx.x / 32`, `col = threadIdx.x % 32`. The 32 threads of a warp now share one row of C and cover 32 adjacent columns.
- Per loop iteration, a warp now:
  - reads **one** address of A (`A[row*K + i]`), which is broadcast to all 32 threads;
  - reads **32 consecutive floats** of B (`B[i*N + col..col+31]`) = one 128-byte coalesced transaction;
  - writes 32 consecutive floats of C at the end, also coalesced.
- In Kernel 1 the warp varied along the *row* index, so every A load and C store hit 32 different rows (stride K / N), so 32 separate memory transactions where 1 would do.
- Also added a correctness check: random inputs spot-checked against a CPU reference. All-ones inputs give the same answer even if indexing is transposed, so they can't catch mapping bugs.
- Still memory-bound: every thread still streams its full row of A and column of B from global memory. Next step is shared memory tiling so a block loads each tile once and reuses it 32 times.

| Kernel | Time (ms) | GFLOPS | vs. naive |
|---|---|---|---|
| 1: Naive | TODO | TODO | 1.0x |
| 2: GMEM coalescing | TODO | TODO | TODO |

(in progress!)
loosely following: https://siboehm.com/articles/22/CUDA-MMM

