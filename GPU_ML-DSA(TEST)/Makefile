# ML-DSA-87 GPU: CDP / fused (Single Kernel) / coop (협력 커널 1개 + 25-lane SHAKE) 비교 (CUDA 12+)
#   make bench      세 구현의 커널 평균 (MULTI 회, coop 블록 NB, fused 블록 NBF)
#   make phase      단계별 시간 측정 빌드로 실행 (단계 표 + 커널 평균, 기록 비용이 조금 더해짐)
NVCC ?= nvcc
CC ?= gcc
ARCH ?= -arch=sm_87
MULTI ?= 200,1000,1000
NB ?= 16
NBF ?= 4,8,8
IMPL ?= cdp,fused,coop
MULTI_PH ?= 50,200,200
B = build/parallel
NVCCFLAGS = -O2 -std=c++17 -rdc=true $(ARCH) -Isrc/primitives -Isrc/common -Isrc/single
GPU_SRC = $(wildcard src/primitives/*.cu src/common/*.cu src/parallel/*.cu src/single/*.cu src/tasks/*.cu src/fused/*.cu src/coop/*.cu)
HDRS = $(wildcard src/primitives/*.h src/common/*.cuh src/parallel/*.cuh src/single/*.h src/single/*.cuh src/tasks/*.cuh src/fused/*.cuh src/coop/*.cuh tests/*.h)
REFSRC = $(wildcard reference/*.c)
.PHONY: all bench phase res clean logical-check
all: $(B)/mldsa87_gpu $(B)/make_vectors
$(B)/mldsa87_gpu: bench/mldsa87_gpu.cu $(GPU_SRC) $(HDRS) Makefile | $(B)
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $< -lcudadevrt -o $@
$(B)/mldsa87_phase: bench/mldsa87_gpu.cu $(GPU_SRC) $(HDRS) Makefile | $(B)
	$(NVCC) $(NVCCFLAGS) -DPHASE_TIMING $(GPU_SRC) $< -lcudadevrt -o $@
$(B)/make_vectors: tests/make_vectors.c $(REFSRC) $(wildcard reference/*.h tests/*.h) Makefile | $(B)
	$(CC) -O2 -std=c99 -Ireference $(REFSRC) $< -o $@
$(B)/vectors.bin: $(B)/make_vectors
	$< $@ 20 3 100
$(B):
	mkdir -p $(B)
bench: $(B)/mldsa87_gpu $(B)/vectors.bin
	$(B)/mldsa87_gpu bench $(B)/vectors.bin --multi=$(MULTI) --nb=$(NB) --nbf=$(NBF) --impl=$(IMPL)
phase: $(B)/mldsa87_phase $(B)/vectors.bin
	$(B)/mldsa87_phase bench $(B)/vectors.bin --multi=$(MULTI_PH) --nb=$(NB) --nbf=$(NBF) --impl=$(IMPL)
res: $(B)/mldsa87_gpu
	cuobjdump -res-usage $<
logical-check:
	node tests/cdp_logic.cjs
clean:
	rm -rf $(B)
