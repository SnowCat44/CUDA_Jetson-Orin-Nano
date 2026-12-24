/*
 * src/tasks/wshake.cuh  ---  warp 단위 25-lane SHAKE
 *
 * src/parallel/SHA3 와 같은 lane 분담 (lane t 가 Keccak 상태 lane t 담당, __shfl_sync 로 라운드 계산)
 * 차이: lane 번호 = warp 안 번호 (threadIdx.x & 31), 동기화 = __syncwarp
 *       → 블록 하나에 warp 마다 서로 다른 SHAKE 를 동시에 실행 가능, 다른 warp 와 독립 진행
 * 호출 규칙: warp 의 32스레드 모두 같은 인수로 호출 (lane 25..31 은 계산 없이 동기화에만 참여)
 *           pos 는 모든 lane 이 같은 값을 계산하고 lane 0 만 공유메모리에 기록
 */
#pragma once
#include <cuda_runtime.h>
#include "variant.cuh"
#include <stddef.h>
#include <stdint.h>

namespace wk {
VARIANT_BEGIN
typedef unsigned long long Word;
constexpr unsigned FULL = 0xFFFFFFFFu;            /* warp 전체 */
constexpr unsigned MASK25 = 0x01FFFFFFu;          /* lane 0..24 */
constexpr uint32_t RATE128 = 168, RATE256 = 136;

/* warp 하나가 쓰는 SHAKE 상태 (공유메모리) */
struct state {
    Word s[25];
    uint32_t pos;
};

__device__ void init(state *st);
__device__ void absorb(state *st, uint32_t rate, const uint8_t *in, size_t inlen);
__device__ void finalize(state *st, uint32_t rate);
__device__ void squeeze(uint8_t *out, size_t outlen, state *st, uint32_t rate);

/* SHAKE256(in1 ‖ in2 ‖ in3 ‖ in4) 한 번 계산 (길이 0 인 입력은 생략) */
__device__ void shake256x(uint8_t *out, size_t outlen, state *st,
                          const uint8_t *in1, size_t len1, const uint8_t *in2 = nullptr, size_t len2 = 0,
                          const uint8_t *in3 = nullptr, size_t len3 = 0, const uint8_t *in4 = nullptr, size_t len4 = 0);
VARIANT_END
} // namespace wk
