#include "wshake.cuh"

namespace wk {
VARIANT_BEGIN
__device__ __constant__ Word RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

__device__ __constant__ int ROT[25] = {
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14};

__device__ __constant__ int PIINV[25] = {
    0, 6, 12, 18, 24, 3, 9, 10, 16, 22, 1, 7, 13, 19, 20, 4, 5, 11, 17, 23, 2, 8, 14, 15, 21};

/**************************************************
 * 이름: rotl
 *
 * 설명: 64비트 왼쪽 회전 (n = 0 도 정의되도록 오른쪽 이동량 (64−n)&63)
 *
 * 인수: - a: 64비트 값
 *       - n: 회전량 0..63
 *
 * 회전한 값을 반환
 **************************************************/
__device__ __forceinline__ Word rotl(Word a, int n) { return (a << n) | (a >> ((64 - n) & 63)); }

/**************************************************
 * 이름: keccak_f
 *
 * 설명: Keccak-f[1600] 24라운드. lane 0..24 가 상태 lane 하나씩 레지스터에 들고 __shfl_sync 로
 *       θ, ρ, π, χ, ι 계산 (src/parallel/SHA3 의 keccak_f 와 같은 계산). lane 25..31 은 대기
 *       끝에 __syncwarp 로 상태 기록 완료 보장
 *
 * 인수: - s: 공유메모리 상태 (lane 25개)
 **************************************************/
__device__ void keccak_f(Word *s) {
    const int t = threadIdx.x & 31;
    if (t < 25) {
        const int x = t % 5, y = t / 5;
        const int left = (x + 4) % 5, right = (x + 1) % 5;
        const int s1 = x + 5 * ((y + 1) % 5), s2 = x + 5 * ((y + 2) % 5);
        const int s3 = x + 5 * ((y + 3) % 5), s4 = x + 5 * ((y + 4) % 5);
        const int chi1 = 5 * y + (x + 1) % 5, chi2 = 5 * y + (x + 2) % 5;
        const int rho = ROT[t], pi = PIINV[t];
        Word a = s[t];
#pragma unroll 24
        for (int round = 0; round < 24; ++round) {
            Word cp = a ^ __shfl_sync(MASK25, a, s1);
            cp ^= __shfl_sync(MASK25, a, s2);
            cp ^= __shfl_sync(MASK25, a, s3);
            cp ^= __shfl_sync(MASK25, a, s4);
            const Word l = __shfl_sync(MASK25, cp, left);
            const Word r = __shfl_sync(MASK25, cp, right);
            a = a ^ l ^ rotl(r, 1);
            a = rotl(a, rho);
            a = __shfl_sync(MASK25, a, pi);
            const Word b = __shfl_sync(MASK25, a, chi1);
            const Word c = __shfl_sync(MASK25, a, chi2);
            a = a ^ ((~b) & c);
            if (t == 0) { a ^= RC[round]; }
        }
        s[t] = a;
    }
    __syncwarp();
}

/**************************************************
 * 이름: init
 *
 * 설명: SHAKE 상태를 0 으로, pos 를 0 으로 초기화. warp 공동 호출
 *
 * 인수: - st: warp 의 SHAKE 상태
 **************************************************/
__device__ void init(state *st) {
    const unsigned t = threadIdx.x & 31;
    if (t < 25) { st->s[t] = 0; }
    if (t == 0) { st->pos = 0; }
    __syncwarp();
}

/**************************************************
 * 이름: absorb
 *
 * 설명: 입력 흡수. lane t 는 자기 lane 의 바이트 범위 [8t, 8t+8) 와 이번 구간이 겹치는 부분만 XOR
 *       rate 를 채우면 keccak_f. warp 공동 호출
 *
 * 인수: - st: warp 의 SHAKE 상태
 *       - rate: 블록 크기 (SHAKE128 168, SHAKE256 136)
 *       - in: 입력
 *       - inlen: 입력 길이
 **************************************************/
__device__ void absorb(state *st, uint32_t rate, const uint8_t *in, size_t inlen) {
    const unsigned t = threadIdx.x & 31;
    uint32_t pos = st->pos;
    while (inlen > 0) {
        size_t len = rate - pos;
        if (inlen < len) { len = inlen; }
        if (t < 25) {
            const uint32_t ls = 8 * t, le = ls + 8;
            const uint32_t s = pos > ls ? pos : ls;
            const uint32_t e = (pos + (uint32_t)len) < le ? (pos + (uint32_t)len) : le;
            if (s < e) {
                Word v = 0;
                for (uint32_t b = s; b < e; ++b) { v |= ((Word)in[b - pos]) << (8 * (b & 7)); }
                st->s[t] ^= v;
            }
        }
        __syncwarp();
        pos += (uint32_t)len;
        in += len;
        inlen -= len;
        if (pos == rate) {
            keccak_f(st->s);
            pos = 0;
        }
    }
    __syncwarp();
    if (t == 0) { st->pos = pos; }
    __syncwarp();
}

/**************************************************
 * 이름: finalize
 *
 * 설명: 패딩 (현재 위치에 0x1F, rate 마지막 바이트에 0x80) 후 pos = rate. lane 0 이 기록. warp 공동 호출
 *
 * 인수: - st: warp 의 SHAKE 상태
 *       - rate: 블록 크기
 **************************************************/
__device__ void finalize(state *st, uint32_t rate) {
    if ((threadIdx.x & 31) == 0) {
        const uint32_t pos = st->pos;
        st->s[pos >> 3] ^= ((Word)0x1F) << (8 * (pos & 7));
        st->s[(rate - 1) >> 3] ^= ((Word)0x80) << (8 * ((rate - 1) & 7));
        st->pos = rate;
    }
    __syncwarp();
}

/**************************************************
 * 이름: squeeze
 *
 * 설명: outlen 바이트 출력. pos == rate 이면 keccak_f 후 각 lane 이 자기 lane 의 바이트를 out 에 기록
 *       이어서 호출하면 앞 출력의 다음 바이트부터 출력. 끝에 __syncwarp (lane 0 이 바로 읽을 수 있음)
 *
 * 인수: - out: 출력 버퍼
 *       - outlen: 출력 길이
 *       - st: warp 의 SHAKE 상태
 *       - rate: 블록 크기
 **************************************************/
__device__ void squeeze(uint8_t *out, size_t outlen, state *st, uint32_t rate) {
    const unsigned t = threadIdx.x & 31;
    uint32_t pos = st->pos;
    while (outlen > 0) {
        if (pos == rate) {
            keccak_f(st->s);
            pos = 0;
        }
        size_t ext = rate - pos;
        if (outlen < ext) { ext = outlen; }
        if (t < 25) {
            const uint32_t ls = 8 * t, le = ls + 8;
            const uint32_t s = pos > ls ? pos : ls;
            const uint32_t e = (pos + (uint32_t)ext) < le ? (pos + (uint32_t)ext) : le;
            const Word v = st->s[t];
            for (uint32_t b = s; b < e; ++b) { out[b - pos] = (uint8_t)(v >> (8 * (b & 7))); }
        }
        pos += (uint32_t)ext;
        out += ext;
        outlen -= ext;
    }
    __syncwarp();
    if (t == 0) { st->pos = pos; }
    __syncwarp();
}

/**************************************************
 * 이름: shake256x
 *
 * 설명: SHAKE256(in1 ‖ in2 ‖ in3 ‖ in4) 한 번 계산 (init → absorb × 4 → finalize → squeeze). warp 공동 호출
 *
 * 인수: - out: 출력
 *       - outlen: 출력 길이
 *       - st: warp 의 SHAKE 상태
 *       - in1..in4, len1..len4: 입력 조각 (길이 0 이면 생략)
 **************************************************/
__device__ void shake256x(uint8_t *out, size_t outlen, state *st,
                          const uint8_t *in1, size_t len1, const uint8_t *in2, size_t len2,
                          const uint8_t *in3, size_t len3, const uint8_t *in4, size_t len4) {
    init(st);
    if (len1) { absorb(st, RATE256, in1, len1); }
    if (len2) { absorb(st, RATE256, in2, len2); }
    if (len3) { absorb(st, RATE256, in3, len3); }
    if (len4) { absorb(st, RATE256, in4, len4); }
    finalize(st, RATE256);
    squeeze(out, outlen, st, RATE256);
}
VARIANT_END
} // namespace wk
