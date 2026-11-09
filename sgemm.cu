// Benchmark + correctness harness for all SGEMM kernels.
// Usage: ./sgemm          run every kernel
//        ./sgemm 2        run only kernel 2
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#include "kernels/1_naive.cuh"
#include "kernels/2_coalesced.cuh"

typedef void (*SgemmFn)(int, int, int, float, const float *, const float *, float, float *);

struct Kernel {
  const char *name;
  SgemmFn run;
};

// add new kernels here
const Kernel KERNELS[] = {
    {"Kernel 1 (naive)", run_sgemm_naive},
    {"Kernel 2 (global memory coalescing)", run_sgemm_coalescing},
};
const int NUM_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);

int main(int argc, char **argv) {
  const int M = 4096, N = 4096, K = 4096;
  const float alpha = 1.0f, beta = 0.0f;
  const int num_runs = 10;

  int only = (argc > 1) ? atoi(argv[1]) : 0;  // 0 = run all
  if (only < 0 || only > NUM_KERNELS) {
    printf("Kernel number must be 1-%d\n", NUM_KERNELS);
    return 1;
  }

  size_t sizeA = (size_t)M * K * sizeof(float);
  size_t sizeB = (size_t)K * N * sizeof(float);
  size_t sizeC = (size_t)M * N * sizeof(float);

  float *hA = (float *)malloc(sizeA);
  float *hB = (float *)malloc(sizeB);
  float *hC = (float *)malloc(sizeC);

  // random inputs so indexing bugs show up in the correctness check
  // (all-ones inputs give K in every entry no matter how C is indexed)
  srand(42);
  for (int i = 0; i < M * K; ++i) hA[i] = (float)rand() / RAND_MAX - 0.5f;
  for (int i = 0; i < K * N; ++i) hB[i] = (float)rand() / RAND_MAX - 0.5f;

  // CPU reference for 100 random entries of C, computed once and reused for every kernel
  const int num_checks = 100;
  int checkR[num_checks], checkC[num_checks];
  float checkRef[num_checks];
  for (int t = 0; t < num_checks; ++t) {
    checkR[t] = rand() % M;
    checkC[t] = rand() % N;
    float ref = 0.0f;
    for (int i = 0; i < K; ++i) ref += hA[checkR[t] * K + i] * hB[i * N + checkC[t]];
    checkRef[t] = alpha * ref;
  }

  float *dA, *dB, *dC;
  cudaMalloc(&dA, sizeA);
  cudaMalloc(&dB, sizeB);
  cudaMalloc(&dC, sizeC);
  cudaMemcpy(dA, hA, sizeA, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, sizeB, cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  double baseline_gflops = 0.0;  // kernel 1's GFLOPS, for speedup
  const double flops = 2.0 * M * N * K;

  for (int k = 0; k < NUM_KERNELS; ++k) {
    if (only && only != k + 1) continue;
    const Kernel &kern = KERNELS[k];

    // clear C so a kernel can't "pass" using a previous kernel's output
    cudaMemset(dC, 0, sizeC);

    // warm-up run, not timed (avoids counting one-time GPU/driver init cost)
    kern.run(M, N, K, alpha, dA, dB, beta, dC);
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) {
      printf("%s: launch failed: %s\n\n", kern.name, cudaGetErrorString(err));
      continue;
    }

    // correctness check on the warm-up output
    cudaMemcpy(hC, dC, sizeC, cudaMemcpyDeviceToHost);
    float max_err = 0.0f;
    for (int t = 0; t < num_checks; ++t)
      max_err = fmaxf(max_err, fabsf(checkRef[t] - hC[checkR[t] * N + checkC[t]]));

    // timed runs
    cudaEventRecord(start);
    for (int i = 0; i < num_runs; ++i) kern.run(M, N, K, alpha, dA, dB, beta, dC);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    float avg_ms = ms / num_runs;
    double gflops = flops / (avg_ms / 1000.0) / 1e9;
    if (k == 0) baseline_gflops = gflops;

    printf("%s\n", kern.name);
    printf("  Max error over %d sampled entries: %.2e %s\n", num_checks, max_err,
           max_err < 1e-2f ? "(PASS)" : "(FAIL)");
    printf("  Avg kernel time: %.3f ms\n", avg_ms);
    printf("  Achieved: %.2f GFLOPS", gflops);
    if (k > 0 && baseline_gflops > 0) printf("  (%.2fx vs naive)", gflops / baseline_gflops);
    printf("\n\n");
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  free(hA);
  free(hB);
  free(hC);
  return 0;
}