#pragma once
#include <cuda_runtime.h>

#ifndef CEIL_DIV
#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))
#endif

// Kernel 2: global memory coalescing
// 1D block of 1024 threads: consecutive threadIdx.x (threads in the same warp)
// share a row (x) and step across consecutive columns (y), so the warp's
// accesses to B and C are contiguous and coalesce into few memory transactions
template <const uint BLOCKSIZE>
__global__ void sgemm_coalescing(int M, int N, int K, float alpha, const float *A,
                                 const float *B, float beta, float *C) {
  const uint x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  const uint y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

  // `if` condition is necessary for when M or N aren't multiples of 32.
  if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      // A[x*K+i]: same address for the whole warp -> broadcast
      // B[i*N+y]: 32 consecutive floats across the warp -> coalesced
      tmp += A[x * K + i] * B[i * N + y];
    }
    // C = α*(A@B)+β*C; writes are also contiguous across the warp
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}

inline void run_sgemm_coalescing(int M, int N, int K, float alpha, const float *A,
                                 const float *B, float beta, float *C) {
  const uint BLOCKSIZE = 32;
  dim3 gridDim(CEIL_DIV(M, BLOCKSIZE), CEIL_DIV(N, BLOCKSIZE));  // same grid as naive
  dim3 blockDim(BLOCKSIZE * BLOCKSIZE);  // 1D block, still 1024 threads
  sgemm_coalescing<BLOCKSIZE><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}