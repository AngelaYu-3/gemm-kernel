#pragma once
#include <cuda_runtime.h>

#ifndef CEIL_DIV
#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))
#endif

// Kernel 1: naive
// 2D block: consecutive threadIdx.x (threads in the same warp) step down
// consecutive rows (x), so the warp's accesses to A and C are strided
// (K and N floats apart) and do not coalesce
__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  // `if` condition is necessary for when M or N aren't multiples of 32.
  if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
      // A[x*K+i]: K floats apart across the warp -> uncoalesced
      // B[i*N+y]: same address for the whole warp -> broadcast
      tmp += A[x * K + i] * B[i * N + y];
    }
    // C = α*(A@B)+β*C; writes are N floats apart across the warp -> uncoalesced
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}

inline void run_sgemm_naive(int M, int N, int K, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 blockDim(32, 32);  // 32 * 32 = 1024 threads per block
  sgemm_naive<<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
}