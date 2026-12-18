# Fused ML-DSA-87 (CUDA cooperative launch: one kernel per operation, stages as device functions + grid.sync)
NVCC ?= nvcc
CC ?= gcc
ARCH ?= -arch=sm_87
MULTI ?= 200,1000,1000
NB ?= 4,8,8
B = build/fused
NVCCFLAGS = -O2 -std=c++17 -rdc=true $(ARCH) -Isrc/primitives -Isrc/common
GPU_SRC = $(wildcard src/primitives/*.cu src/common/*.cu src/fused/*.cu)
HDRS = $(wildcard src/primitives/*.h src/common/*.cuh src/fused/*.cuh tests/*.h)
REFSRC = $(wildcard reference/*.c)
.PHONY: all bench res clean
all: $(B)/mldsa87_gpu $(B)/make_vectors
$(B)/mldsa87_gpu: bench/mldsa87_gpu.cu $(GPU_SRC) $(HDRS) Makefile | $(B)
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $< -o $@
$(B)/make_vectors: tests/make_vectors.c $(REFSRC) $(wildcard reference/*.h tests/*.h) Makefile | $(B)
	$(CC) -O2 -std=c99 -Ireference $(REFSRC) $< -o $@
$(B)/vectors.bin: $(B)/make_vectors
	$< $@ 20 3 100
$(B):
	mkdir -p $(B)
bench: $(B)/mldsa87_gpu $(B)/vectors.bin
	$(B)/mldsa87_gpu bench $(B)/vectors.bin --multi=$(MULTI) --nb=$(NB)
res: $(B)/mldsa87_gpu
	cuobjdump -res-usage $<
clean:
	rm -rf $(B)
