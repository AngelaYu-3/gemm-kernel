NVCC = nvcc
# T4 on Colab is sm_75; override with: make ARCH=sm_XX
ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++17 -arch=$(ARCH)

sgemm: sgemm.cu kernels/*.cuh
	$(NVCC) $(NVCC_FLAGS) -o $@ sgemm.cu

run: sgemm
	./sgemm

clean:
	rm -f sgemm

.PHONY: run clean