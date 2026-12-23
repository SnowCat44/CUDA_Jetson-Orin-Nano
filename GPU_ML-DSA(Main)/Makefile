# ML-DSA-87 GPU
#
#   make          빌드 (build/mldsa87_gpu, build/make_vectors)
#   make bench    정답 벡터 생성 → GPU 실행 (기준 base 와 현재 main) → 정답 비교 + 커널 평균 시간 비교
#   make clean    빌드 결과 삭제
#
# 변수: ARCH (기본 sm_87 = Jetson Orin), NSEED (KeyGen 정답 수), NMSG (Sign·Verify 정답 수), WARMUP (예열 횟수, 기본 3)

NVCC  ?= nvcc
CC    ?= gcc
ARCH  ?= -arch=sm_87
NSEED ?= 100
NMSG  ?= 100
WARMUP ?= 3

B = build

# -rdc=true : 커널이 다른 .cu 파일의 __device__ 함수 (shake256, polyvec_* 등) 를 호출할 수 있게 함
NVCCFLAGS = -O2 -std=c++17 -rdc=true $(ARCH) -Isrc/primitives -Isrc/main
GPU_SRC   = $(wildcard src/primitives/*.cu) $(wildcard src/main/*.cu) $(wildcard src/base/*.cu)
GPU_HDR   = $(wildcard src/primitives/*.cuh src/primitives/*.h src/main/*.cuh src/base/*.cuh tests/*.h)

# 정답 생성용 CPU PQClean 원본
REF_SRC   = $(wildcard reference/*.c)

.PHONY: all bench clean

all: $(B)/mldsa87_gpu $(B)/make_vectors

# GPU 프로그램: primitives + 현재 커널 3개 (src/main) + 기준 커널 3개 (src/base) + bench
$(B)/mldsa87_gpu: bench/mldsa87_gpu.cu $(GPU_SRC) $(GPU_HDR) Makefile | $(B)
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $< -o $@

# 정답 생성기: CPU PQClean 원본 + make_vectors.c
$(B)/make_vectors: tests/make_vectors.c tests/vectors.h $(REF_SRC) Makefile | $(B)
	$(CC) -O2 -std=c99 -Ireference -Itests $(REF_SRC) $< -o $@

# 정답 벡터 파일
$(B)/vectors.bin: $(B)/make_vectors
	$< $@ $(NSEED) $(NMSG)

$(B):
	mkdir -p $(B)

bench: $(B)/mldsa87_gpu $(B)/vectors.bin
	$(B)/mldsa87_gpu $(B)/vectors.bin $(WARMUP)

clean:
	rm -rf $(B)
