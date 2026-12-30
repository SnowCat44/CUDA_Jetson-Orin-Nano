# ML-DSA-87 GPU: CDP / fused (Single Kernel) / coop (협력 커널 1개 + 25-lane SHAKE) 비교 (CUDA 12+)
#   make bench      세 구현의 커널 평균 (MULTI 회, coop 블록 NB, fused 블록 NBF, 순서는 KeyGen,Sign,Verify)
#   make spec       coop Sign 의 블록 수 × 동시 시도 수 조합별 비교 표
#   make kgcmp      KeyGen 의 중복 계산 방식과 공유 방식 비교 (KGCMP 회씩 번갈아 측정)
#   make phase      단계별 시간 측정 빌드로 실행 (단계 표 + 커널 평균, 기록 비용이 조금 더해짐)
NVCC ?= nvcc
CC ?= gcc
ARCH ?= -arch=sm_87
MULTI ?= 200,1000,1000
NB ?= 32,16,32
NBF ?= 4,8,8
# coop Sign 이 동시에 계산하는 시도 수 (1..8, 1 이면 차례로 시도)
SPEC ?= 6
IMPL ?= cdp,fused,coop
KGCMP ?= 1000
MULTI_PH ?= 50,200,200
B = build/parallel
NVCCFLAGS = -O2 -std=c++17 -rdc=true $(ARCH) -Isrc/primitives -Isrc/common -Isrc/single
GPU_SRC = $(wildcard src/primitives/*.cu src/common/*.cu src/parallel/*.cu src/single/*.cu src/tasks/*.cu src/fused/*.cu src/coop/*.cu)
HDRS = $(wildcard src/primitives/*.h src/common/*.cuh src/parallel/*.cuh src/single/*.h src/single/*.cuh src/tasks/*.cuh src/fused/*.cuh src/coop/*.cuh tests/*.h)
# coop 은 두 벌로 빌드: 제한 없음 (GPU_SRC 에 포함) + 레지스터 MAXREG 개 제한 (아래 4개 파일, src/tasks/variant.cuh 참고)
MAXREG ?= 128
R128 = wshake tasks coop compare
R128_OBJ = $(R128:%=$(B)/r128/%.o)
R128_PH = $(R128:%=$(B)/r128_phase/%.o)
R128FLAGS = $(NVCCFLAGS) -maxrregcount=$(MAXREG) -DCOOP_R128
REFSRC = $(wildcard reference/*.c)
.PHONY: all bench spec kgcmp phase res clean logical-check
all: $(B)/mldsa87_gpu $(B)/make_vectors
$(B)/mldsa87_gpu: bench/mldsa87_gpu.cu $(R128_OBJ) $(GPU_SRC) $(HDRS) Makefile | $(B)
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $< $(R128_OBJ) -lcudadevrt -o $@
$(B)/mldsa87_phase: bench/mldsa87_gpu.cu $(R128_PH) $(GPU_SRC) $(HDRS) Makefile | $(B)
	$(NVCC) $(NVCCFLAGS) -DPHASE_TIMING $(GPU_SRC) $< $(R128_PH) -lcudadevrt -o $@
$(B)/r128/%.o: src/tasks/%.cu $(HDRS) Makefile | $(B)
	@mkdir -p $(@D)
	$(NVCC) $(R128FLAGS) -c $< -o $@
$(B)/r128/%.o: src/coop/%.cu $(HDRS) Makefile | $(B)
	@mkdir -p $(@D)
	$(NVCC) $(R128FLAGS) -c $< -o $@
$(B)/r128_phase/%.o: src/tasks/%.cu $(HDRS) Makefile | $(B)
	@mkdir -p $(@D)
	$(NVCC) $(R128FLAGS) -DPHASE_TIMING -c $< -o $@
$(B)/r128_phase/%.o: src/coop/%.cu $(HDRS) Makefile | $(B)
	@mkdir -p $(@D)
	$(NVCC) $(R128FLAGS) -DPHASE_TIMING -c $< -o $@
$(B)/make_vectors: tests/make_vectors.c $(REFSRC) $(wildcard reference/*.h tests/*.h) Makefile | $(B)
	$(CC) -O2 -std=c99 -Ireference $(REFSRC) $< -o $@
$(B)/vectors.bin: $(B)/make_vectors
	$< $@ 20 3 100
$(B):
	mkdir -p $(B)
bench: $(B)/mldsa87_gpu $(B)/vectors.bin
	$(B)/mldsa87_gpu bench $(B)/vectors.bin --multi=$(MULTI) --nb=$(NB) --nbf=$(NBF) --impl=$(IMPL) --spec=$(SPEC)
spec: $(B)/mldsa87_gpu $(B)/vectors.bin
	$(B)/mldsa87_gpu bench $(B)/vectors.bin --multi=$(MULTI) --impl=coop --sweep
kgcmp: $(B)/mldsa87_gpu $(B)/vectors.bin
	$(B)/mldsa87_gpu bench $(B)/vectors.bin --impl=coop --kgcmp=$(KGCMP)
phase: $(B)/mldsa87_phase $(B)/vectors.bin
	$(B)/mldsa87_phase bench $(B)/vectors.bin --multi=$(MULTI_PH) --nb=$(NB) --nbf=$(NBF) --impl=$(IMPL) --spec=$(SPEC)
res: $(B)/mldsa87_gpu
	cuobjdump -res-usage $<
logical-check:
	node tests/cdp_logic.cjs
clean:
	rm -rf $(B)
