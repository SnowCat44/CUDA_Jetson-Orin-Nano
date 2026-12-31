#include "tasks.cuh"
#include "../parallel/sampling.cuh"
#include "packing.h"

namespace tk {
VARIANT_BEGIN

/**************************************************
 * 이름: block_init
 *
 * 설명: zeta 표를 공유메모리로 복사하고 블록 동기화. 블록 작업 전에 커널마다 1회 호출
 *
 * 인수: - sm: 블록 공유메모리
 **************************************************/
__device__ void block_init(smem *sm) {
    zetas_to_shared(sm->z, threadIdx.x);
    __syncthreads();
}

/**************************************************
 * 이름: copy_cg
 *
 * 설명: 다른 블록이 쓴 전역 데이터를 L1 을 거치지 않고 (__ldcg) 공유메모리로 복사한 뒤 블록 동기화
 *       A 의 "마지막 블록" 처리에서 다른 블록의 결과를 읽을 때 사용. 블록 전체 공동 호출
 *
 * 인수: - dst: 공유메모리 목적지
 *       - src: 전역 원본
 *       - n: 바이트 수
 **************************************************/
__device__ void copy_cg(uint8_t *dst, const uint8_t *src, unsigned n) {
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) { dst[i] = __ldcg(src + i); }
    __syncthreads();
}

/* ======================================================================== warp 작업 */

/**************************************************
 * 이름: w_poly_uniform
 *
 * 설명: ExpandA 원소 하나 (poly_uniform). SHAKE128(ρ ‖ nonce) 에서 840바이트를 먼저 추출하고,
 *       부족하면 남은 1~2바이트를 앞으로 옮긴 뒤 168바이트씩 추가 추출. 기각 샘플링은 lane 0
 *
 * 인수: - out: 출력 다항식
 *       - rho: ρ (32바이트)
 *       - nonce: (행 << 8) + 열
 *       - st: warp 의 SHAKE 상태
 *       - buf: warp 의 버퍼 (TK_ABUF 바이트)
 **************************************************/
__device__ void w_poly_uniform(poly *out, const uint8_t *rho, uint16_t nonce, wk::state *st, uint8_t *buf) {
    const unsigned lane = threadIdx.x & 31;
    const uint8_t t[2] = { (uint8_t)nonce, (uint8_t)(nonce >> 8) };
    wk::init(st);
    wk::absorb(st, wk::RATE128, rho, SEEDBYTES);
    wk::absorb(st, wk::RATE128, t, 2);
    wk::finalize(st, wk::RATE128);
    wk::squeeze(buf, 5 * 168, st, wk::RATE128);
    unsigned buflen = 5 * 168, ctr = 0;
    if (lane == 0) { ctr = cdp::reject_uniform(out->coeffs, N, buf, buflen); }
    ctr = __shfl_sync(wk::FULL, ctr, 0);
    while (ctr < N) {
        const unsigned off = buflen % 3;
        if (lane == 0) { for (unsigned j = 0; j < off; ++j) { buf[j] = buf[buflen - off + j]; } }
        __syncwarp();
        wk::squeeze(buf + off, 168, st, wk::RATE128);
        buflen = 168 + off;
        if (lane == 0) { ctr += cdp::reject_uniform(out->coeffs + ctr, N - ctr, buf, buflen); }
        ctr = __shfl_sync(wk::FULL, ctr, 0);
    }
}

/**************************************************
 * 이름: w_poly_eta
 *
 * 설명: ExpandS 다항식 하나 (poly_uniform_eta). SHAKE256(ρ' ‖ nonce) 에서 136바이트씩 추출하며
 *       η 기각 샘플링 (lane 0)
 *
 * 인수: - out: 출력 다항식
 *       - seed: ρ' (64바이트)
 *       - nonce: 다항식 번호 (s1: 0..L−1, s2: L..L+K−1)
 *       - st: warp 의 SHAKE 상태
 *       - buf: warp 의 버퍼 (136바이트 이상)
 **************************************************/
__device__ void w_poly_eta(poly *out, const uint8_t *seed, uint16_t nonce, wk::state *st, uint8_t *buf) {
    const unsigned lane = threadIdx.x & 31;
    const uint8_t t[2] = { (uint8_t)nonce, (uint8_t)(nonce >> 8) };
    wk::init(st);
    wk::absorb(st, wk::RATE256, seed, CRHBYTES);
    wk::absorb(st, wk::RATE256, t, 2);
    wk::finalize(st, wk::RATE256);
    unsigned ctr = 0;
    do {
        wk::squeeze(buf, 136, st, wk::RATE256);
        if (lane == 0) { ctr += cdp::reject_eta(out->coeffs + ctr, N - ctr, buf, 136); }
        ctr = __shfl_sync(wk::FULL, ctr, 0);
    } while (ctr < N);
}

/**************************************************
 * 이름: w_poly_gamma1
 *
 * 설명: ExpandMask 다항식 하나 (poly_uniform_gamma1). SHAKE256(ρ'' ‖ nonce) 에서 680바이트를 추출해
 *       앞 640바이트를 polyz_unpack (lane 0)
 *
 * 인수: - out: 출력 다항식
 *       - seed: ρ'' (64바이트)
 *       - nonce: L·시도 번호 + l
 *       - st: warp 의 SHAKE 상태
 *       - buf: warp 의 버퍼 (680바이트 이상)
 **************************************************/
__device__ void w_poly_gamma1(poly *out, const uint8_t *seed, uint16_t nonce, wk::state *st, uint8_t *buf) {
    const uint8_t t[2] = { (uint8_t)nonce, (uint8_t)(nonce >> 8) };
    wk::init(st);
    wk::absorb(st, wk::RATE256, seed, CRHBYTES);
    wk::absorb(st, wk::RATE256, t, 2);
    wk::finalize(st, wk::RATE256);
    wk::squeeze(buf, 5 * 136, st, wk::RATE256);
    if ((threadIdx.x & 31) == 0) { PQCLEAN_MLDSA87_CLEAN_polyz_unpack(out, buf); }
    __syncwarp();
}

/**************************************************
 * 이름: w_challenge
 *
 * 설명: SampleInBall. SHAKE256(c̃) 첫 8바이트로 부호, 이후 바이트로 위치를 골라 ±1 계수 TAU 개 생성
 *       위치 선택은 lane 0 이 원본 순서대로 처리, 136바이트를 다 쓰면 추가 추출
 *
 * 인수: - c: 출력 계수 256개 (전역 또는 공유메모리)
 *       - ctilde: c̃ (64바이트)
 *       - st: warp 의 SHAKE 상태
 *       - buf: warp 의 버퍼 (136바이트 이상)
 **************************************************/
__device__ void w_challenge(int32_t *c, const uint8_t *ctilde, wk::state *st, uint8_t *buf) {
    const unsigned lane = threadIdx.x & 31;
    wk::init(st);
    wk::absorb(st, wk::RATE256, ctilde, CTILDEBYTES);
    wk::finalize(st, wk::RATE256);
    wk::squeeze(buf, 136, st, wk::RATE256);
    for (unsigned j = lane; j < N; j += 32) { c[j] = 0; }
    __syncwarp();
    uint64_t signs = 0;
    unsigned pos = 8, index = N - TAU;
    if (lane == 0) { for (unsigned j = 0; j < 8; ++j) { signs |= (uint64_t)buf[j] << (8 * j); } }
    while (index < N) {                                    /* index·pos 는 모든 lane 이 같은 값 유지 */
        if (pos == 136) {
            wk::squeeze(buf, 136, st, wk::RATE256);
            pos = 0;
        }
        unsigned take = 0;
        if (lane == 0) {
            const unsigned b = buf[pos];
            if (b <= index) {
                c[index] = c[b];
                c[b] = 1 - 2 * (int)(signs & 1);
                signs >>= 1;
                take = 1;
            }
        }
        take = __shfl_sync(wk::FULL, take, 0);
        ++pos;
        index += take;
    }
    __syncwarp();
}

/**************************************************
 * 이름: w_kg_seed
 *
 * 설명: KeyGen 시드 확장. SHAKE256(seed ‖ K ‖ L) 128바이트 (ρ ‖ ρ' ‖ K) 를 블록 공유메모리 sm->seed 에 기록
 *       warp 하나가 계산. 블록 0 만 호출해 공유 (src/coop/seed_shared.cuh)
 *
 * 인수: - w: KeyGen 작업 공간 (seed 읽기)
 *       - sm: 블록 공유메모리 (st[0], seed 사용)
 **************************************************/
__device__ void w_kg_seed(const kgm_ws *w, smem *sm) {
    const uint8_t kl[2] = { K, L };
    wk::shake256x(sm->seed, sizeof sm->seed, &sm->st[0], w->seed, SEEDBYTES, kl, 2);
}

/**************************************************
 * 이름: w_sg_prepare
 *
 * 설명: Sign 준비 해시. μ = SHAKE256(tr ‖ 0x00 ‖ 0x00 ‖ msg), ρ'' = SHAKE256(K ‖ rnd(0 × 32) ‖ μ)
 *
 * 인수: - w: Sign 작업 공간 (sk·msg·mlen 읽기, mu·rhoprime 쓰기)
 *       - st: warp 의 SHAKE 상태
 **************************************************/
__device__ void w_sg_prepare(sgm_ws *w, wk::state *st) {
    const uint8_t zeros[RNDBYTES] = { 0 };
    wk::shake256x(w->mu, CRHBYTES, st, w->sk + 2 * SEEDBYTES, TRBYTES, zeros, 2, w->msg, (size_t)w->mlen);
    wk::shake256x(w->rhoprime, CRHBYTES, st, w->sk + SEEDBYTES, SEEDBYTES, zeros, RNDBYTES, w->mu, CRHBYTES);
}

/**************************************************
 * 이름: w_vf_prepare
 *
 * 설명: Verify 준비 해시. tr = SHAKE256(pk), μ = SHAKE256(tr ‖ 0x00 ‖ 0x00 ‖ msg)
 *
 * 인수: - w: Verify 작업 공간 (pk·msg·mlen 읽기, mu 쓰기)
 *       - st: warp 의 SHAKE 상태
 *       - buf: warp 의 버퍼 (tr 64바이트 임시 저장)
 **************************************************/
__device__ void w_vf_prepare(vfm_ws *w, wk::state *st, uint8_t *buf) {
    const uint8_t pre[2] = { 0, 0 };
    wk::shake256x(buf, TRBYTES, st, w->pk, VF_PKB);
    wk::shake256x(w->mu, CRHBYTES, st, buf, TRBYTES, pre, 2, w->msg, (size_t)w->mlen);
}

/**************************************************
 * 이름: w_vf_hint
 *
 * 설명: 서명의 힌트 해독과 형식 검사 (vfm_decode_hint, lane 0). 오류면 bad 증가
 *
 * 인수: - w: Verify 작업 공간 (sig 읽기, h·bad 쓰기)
 **************************************************/
__device__ void w_vf_hint(vfm_ws *w) {
    if ((threadIdx.x & 31) == 0 && vfm_decode_hint(w->sig + CTILDEBYTES + L * POLYZ_PACKEDBYTES, &w->h)) {
        atomicAdd(&w->bad, 1);
    }
    __syncwarp();
}

/* ======================================================================== 블록 작업 */

/**************************************************
 * 이름: ntt_store
 *
 * 설명: sm->a 를 협력 NTT 해 dst 에 기록. 블록 전체 공동 호출 (진입 전 sm->a 준비, __syncthreads 필요)
 *
 * 인수: - dst: 출력 계수 256개
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ static void ntt_store(int32_t *dst, smem *sm) {
    const unsigned t = threadIdx.x;
    ntt_coop(sm->a, sm->z, t);
    dst[t] = sm->a[t];
    dst[t + 128] = sm->a[t + 128];
    __syncthreads();
}

/**************************************************
 * 이름: b_kg_expand_s
 *
 * 설명: KeyGen 비밀 다항식 j 하나: warp 0 이 ExpandS (j < L: s1[j], 그 외 s2[j−L]) 후 lane 0 이 sk 에 패킹
 *       j < L 이면 이어서 블록 전체가 ŝ1[j] = NTT(s1[j]) 계산. 진입 전 sm->seed 준비 필요
 *
 * 인수: - w: KeyGen 작업 공간
 *       - j: 다항식 번호 0..L+K−1
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_kg_expand_s(kgm_ws *w, unsigned j, smem *sm) {
    const unsigned t = threadIdx.x;
    poly *p = j < (unsigned)L ? &w->s1.vec[j] : &w->s2.vec[j - L];
    if (t < 32) {
        w_poly_eta(p, sm->seed + SEEDBYTES, (uint16_t)j, &sm->st[0], sm->buf[0]);
        if (t == 0) { PQCLEAN_MLDSA87_CLEAN_polyeta_pack(w->sk + KGM_SK_ETA + j * POLYETA_PACKEDBYTES, p); }
    }
    __syncthreads();
    if (j < (unsigned)L) {
        sm->a[t] = p->coeffs[t];
        sm->a[t + 128] = p->coeffs[t + 128];
        __syncthreads();
        ntt_store(w->s1hat.vec[j].coeffs, sm);
    }
}

/**************************************************
 * 이름: b_kg_row
 *
 * 설명: KeyGen 행 k: Σ_l Â[k][l] ∘ ŝ1[l] → reduce32 → 역NTT → kgm_finish8 (s2 덧셈, power2round, t1·t0 패킹)
 *
 * 인수: - w: KeyGen 작업 공간
 *       - k: 행 번호 0..K−1
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_kg_row(kgm_ws *w, unsigned k, smem *sm) {
    const unsigned t = threadIdx.x;
    for (unsigned c = t; c < (unsigned)N; c += 128) {
        int32_t acc = MT_MR(w->mat[k].vec[0].coeffs[c], w->s1hat.vec[0].coeffs[c]);
        for (int l = 1; l < L; ++l) { acc += MT_MR(w->mat[k].vec[l].coeffs[c], w->s1hat.vec[l].coeffs[c]); }
        sm->a[c] = PQCLEAN_MLDSA87_CLEAN_reduce32(acc);
    }
    __syncthreads();
    invntt_tomont_coop(sm->a, sm->z, t);
    if (t < (unsigned)(N / 8)) { kgm_finish8(w, k, t, sm->a); }
    __syncthreads();
}

/**************************************************
 * 이름: b_kg_tr
 *
 * 설명: tr = SHAKE256(pk) 를 sk 의 tr 자리에 기록. 다른 블록이 쓴 pk 를 copy_cg 로 복사한 뒤 warp 0 이 해시
 *
 * 인수: - w: KeyGen 작업 공간 (pk 읽기, sk 쓰기)
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_kg_tr(kgm_ws *w, smem *sm) {
    copy_cg(sm->big, w->pk, KGM_PKB);
    if (threadIdx.x < 32) { wk::shake256x(w->sk + KGM_SK_TR, TRBYTES, &sm->st[0], sm->big, KGM_PKB); }
    __syncthreads();
}

/**************************************************
 * 이름: b_sg_unpack_ntt
 *
 * 설명: Sign 비밀 다항식 tau 하나: sk 에서 풀어 (sgm_unpack8) NTT 후 ŝ1 / ŝ2 / t̂0 에 기록
 *
 * 인수: - w: Sign 작업 공간
 *       - tau: 0..L−1 = s1, L..L+K−1 = s2, 그 뒤 K개 = t0
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_sg_unpack_ntt(sgm_ws *w, unsigned tau, smem *sm) {
    const unsigned t = threadIdx.x;
    if (t < (unsigned)(N / 8)) { sgm_unpack8(w->sk, tau, t, sm->a); }
    __syncthreads();
    int32_t *dst = tau < (unsigned)L         ? w->s1hat.vec[tau].coeffs
                 : tau < (unsigned)(L + K)   ? w->s2hat.vec[tau - L].coeffs
                                             : w->t0hat.vec[tau - L - K].coeffs;
    ntt_store(dst, sm);
}

/**************************************************
 * 이름: b_sg_y_ntt
 *
 * 설명: 블록이 맡은 마스크 다항식 (작업 first, first+step, …) 의 y 생성과 NTT
 *       작업 j = 시도 j/L 의 다항식 j%L: y = ExpandMask(ρ'', L·(nonce0 + j/L) + j%L), ŷ = NTT(y)
 *       해시는 warp 마다 작업 하나씩 최대 4개를 동시에, NTT 는 블록 전체가 하나씩 차례로 처리
 *
 * 인수: - w: Sign 작업 공간 (rhoprime 읽기)
 *       - tr: 시도별 작업 공간 배열 (y·yhat 쓰기)
 *       - first: 블록의 첫 작업 번호 (= 블록 번호)
 *       - step: 작업 번호 간격 (= 블록 수)
 *       - n: 전체 작업 수 (= L·동시 시도 수)
 *       - nonce0: 이번 반복의 첫 시도 번호
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_sg_y_ntt(const sgm_ws *w, sg_try *tr, unsigned first, unsigned step, unsigned n, unsigned nonce0, smem *sm) {
    const unsigned t = threadIdx.x, warp = t >> 5;
    for (unsigned base = first; base < n; base += TK_WPB * step) {
        const unsigned mine = base + warp * step;
        if (mine < n) {
            const unsigned l = mine % L;
            w_poly_gamma1(&tr[mine / L].y.vec[l], w->rhoprime, (uint16_t)(L * (nonce0 + mine / L) + l), &sm->st[warp], sm->buf[warp]);
        }
        __syncthreads();
        for (unsigned q = 0, j = base; q < TK_WPB && j < n; ++q, j += step) {
            const int32_t *y = tr[j / L].y.vec[j % L].coeffs;
            sm->a[t] = y[t];
            sm->a[t + 128] = y[t + 128];
            __syncthreads();
            ntt_store(tr[j / L].yhat.vec[j % L].coeffs, sm);
        }
    }
}

/**************************************************
 * 이름: b_sg_row
 *
 * 설명: Sign 행 k: w = 역NTT(reduce32(Σ_l Â[k][l] ∘ ŷ[l])) → caddq → decompose 로 (w1, w0) 생성, w1 패킹
 *
 * 인수: - w: Sign 작업 공간 (읽기)
 *       - tr: 시도의 작업 공간
 *       - k: 행 번호 0..K−1
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_sg_row(const sgm_ws *w, sg_try *tr, unsigned k, smem *sm) {
    const unsigned t = threadIdx.x;
    for (unsigned c = t; c < (unsigned)N; c += 128) {
        int32_t acc = MT_MR(w->mat[k].vec[0].coeffs[c], tr->yhat.vec[0].coeffs[c]);
        for (int l = 1; l < L; ++l) { acc += MT_MR(w->mat[k].vec[l].coeffs[c], tr->yhat.vec[l].coeffs[c]); }
        sm->a[c] = PQCLEAN_MLDSA87_CLEAN_reduce32(acc);
    }
    __syncthreads();
    invntt_tomont_coop(sm->a, sm->z, t);
    int32_t h0, h1, l0, l1;
    h0 = PQCLEAN_MLDSA87_CLEAN_decompose(&l0, PQCLEAN_MLDSA87_CLEAN_caddq(sm->a[2 * t]));
    h1 = PQCLEAN_MLDSA87_CLEAN_decompose(&l1, PQCLEAN_MLDSA87_CLEAN_caddq(sm->a[2 * t + 1]));
    tr->w1.vec[k].coeffs[2 * t] = h0;
    tr->w1.vec[k].coeffs[2 * t + 1] = h1;
    tr->w0.vec[k].coeffs[2 * t] = l0;
    tr->w0.vec[k].coeffs[2 * t + 1] = l1;
    tr->w1pack[k * POLYW1_PACKEDBYTES + t] = (uint8_t)(h0 | (h1 << 4));
    __syncthreads();
}

/**************************************************
 * 이름: b_sg_challenge
 *
 * 설명: c̃ = SHAKE256(μ ‖ w1 패킹) 을 시도의 ct 에 기록, c = SampleInBall(c̃), ĉ = NTT(c)
 *       μ, w1 패킹은 copy_cg 로 공유메모리에 복사 (다른 블록 결과). 해시·SampleInBall 은 warp 0
 *
 * 인수: - w: Sign 작업 공간 (mu 읽기)
 *       - tr: 시도의 작업 공간 (w1pack 읽기, ct·cphat 쓰기)
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_sg_challenge(const sgm_ws *w, sg_try *tr, smem *sm) {
    const unsigned t = threadIdx.x;
    copy_cg(sm->big, w->mu, CRHBYTES);
    copy_cg(sm->big + CRHBYTES, tr->w1pack, K * POLYW1_PACKEDBYTES);
    if (t < 32) {
        wk::shake256x(sm->ct, CTILDEBYTES, &sm->st[0], sm->big, CRHBYTES + K * POLYW1_PACKEDBYTES);
        for (unsigned i = t; i < CTILDEBYTES; i += 32) { tr->ct[i] = sm->ct[i]; }
        w_challenge(sm->a, sm->ct, &sm->st[0], sm->buf[0]);   /* μ ‖ w1 복사본은 해시 후 불필요 */
    }
    __syncthreads();
    ntt_store(tr->cphat.coeffs, sm);
}

/**************************************************
 * 이름: b_sg_check
 *
 * 설명: Sign 검사 작업 tau 하나 (src/parallel sg_checks 와 같은 계산)
 *       tau < L : z = reduce32(역NTT(ĉ ∘ ŝ1[tau]) + y), ‖z‖ < γ1−β
 *       tau ≥ L : 행 k = tau−L 의 ‖w0 − c·s2‖ < γ2−β, ‖c·t0‖ < γ2, 힌트 생성
 *       실패 수는 flag[par], 행별 힌트 수는 nh_row[par][k] 에 원자적 누적
 *
 * 인수: - w: Sign 작업 공간 (읽기)
 *       - tr: 시도의 작업 공간
 *       - tau: 작업 번호 0..L+K−1
 *       - par: 반복 번호의 홀짝
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_sg_check(const sgm_ws *w, sg_try *tr, unsigned tau, int par, smem *sm) {
    const unsigned t = threadIdx.x;
    const bool isz = tau < (unsigned)L;
    const unsigned k = isz ? 0 : tau - L;
    int bad = 0;
    unsigned cnt = 0;
    int32_t w0p[2] = { 0, 0 };
    const int32_t *s = isz ? w->s1hat.vec[tau].coeffs : w->s2hat.vec[k].coeffs;
    sm->a[t] = MT_MR(tr->cphat.coeffs[t], s[t]);
    sm->a[t + 128] = MT_MR(tr->cphat.coeffs[t + 128], s[t + 128]);
    __syncthreads();
    invntt_tomont_coop(sm->a, sm->z, t);
    for (int q = 0; q < 2; ++q) {
        const unsigned c = t + 128 * q;
        if (isz) {
            int32_t v = PQCLEAN_MLDSA87_CLEAN_reduce32(sm->a[c] + tr->y.vec[tau].coeffs[c]);
            tr->z.vec[tau].coeffs[c] = v;
            bad |= mt_over(v, GAMMA1 - BETA);
        } else {
            int32_t v = PQCLEAN_MLDSA87_CLEAN_reduce32(tr->w0.vec[k].coeffs[c] - sm->a[c]);
            w0p[q] = v;
            bad |= mt_over(v, GAMMA2 - BETA);
        }
    }
    __syncthreads();
    if (!isz) {                                            /* 블록 전체가 같은 분기 */
        sm->a[t] = MT_MR(tr->cphat.coeffs[t], w->t0hat.vec[k].coeffs[t]);
        sm->a[t + 128] = MT_MR(tr->cphat.coeffs[t + 128], w->t0hat.vec[k].coeffs[t + 128]);
        __syncthreads();
        invntt_tomont_coop(sm->a, sm->z, t);
        for (int q = 0; q < 2; ++q) {
            const unsigned c = t + 128 * q;
            int32_t hv = PQCLEAN_MLDSA87_CLEAN_reduce32(sm->a[c]);
            bad |= mt_over(hv, GAMMA2);
            unsigned hb = PQCLEAN_MLDSA87_CLEAN_make_hint(w0p[q] + hv, tr->w1.vec[k].coeffs[c]);
            tr->h.vec[k].coeffs[c] = (int32_t)hb;
            cnt += hb;
        }
        if (cnt) { atomicAdd(&tr->nh_row[par][k], cnt); }
    }
    if (bad) { atomicAdd(&tr->flag[par], 1); }
    __syncthreads();
}

/**************************************************
 * 이름: b_sg_failed
 *
 * 설명: 이 시도가 이미 탈락했는지 확인. 스레드 0 이 읽은 값을 블록 전체가 같이 사용
 *       (다른 블록이 검사 중이라 스레드마다 직접 읽으면 값이 갈릴 수 있음)
 *
 * 인수: - tr: 시도의 작업 공간 (flag 읽기)
 *       - par: 반복 번호의 홀짝
 *       - sm: 블록 공유메모리
 *
 * 이미 탈락이면 true 를 반환
 **************************************************/
__device__ bool b_sg_failed(const sg_try *tr, int par, smem *sm) {
    if (threadIdx.x == 0) { sm->skip = __ldcg(&tr->flag[par]); }
    __syncthreads();
    const bool failed = sm->skip != 0;
    __syncthreads();
    return failed;
}

/**************************************************
 * 이름: b_sg_accept
 *
 * 설명: 시도 하나의 채택 여부 판정. 실패 수 flag[par] = 0 이고 힌트 총수 ≤ OMEGA 이면 채택
 *       다른 블록의 원자적 누적 결과를 __ldcg 로 읽음
 *
 * 인수: - tr: 시도의 작업 공간
 *       - par: 반복 번호의 홀짝
 *
 * 채택이면 true 를 반환
 **************************************************/
__device__ bool b_sg_accept(const sg_try *tr, int par) {
    if (__ldcg(&tr->flag[par])) { return false; }
    unsigned tot = 0;
    for (int k = 0; k < K; ++k) { tot += __ldcg(&tr->nh_row[par][k]); }
    return tot <= (unsigned)OMEGA;
}

/**************************************************
 * 이름: b_sg_pack
 *
 * 설명: 채택된 시도의 서명 패킹을 블록 하나가 처리 (src/parallel sg_pack 과 같은 형식)
 *       c̃ 복사, z (2계수 → 5바이트), 힌트 (행별 인덱스 목록 + 행 끝 누적 개수). 다른 블록 결과는 __ldcg 로 읽음
 *
 * 인수: - w: Sign 작업 공간 (sig 쓰기)
 *       - tr: 채택된 시도의 작업 공간 (ct·z·h·nh_row 읽기)
 *       - par: 채택된 반복 번호의 홀짝
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_sg_pack(sgm_ws *w, const sg_try *tr, int par, smem *sm) {
    const unsigned t = threadIdx.x;
    uint8_t *zb = w->sig + CTILDEBYTES;
    uint8_t *hb = w->sig + CTILDEBYTES + L * POLYZ_PACKEDBYTES;
    if (t < CTILDEBYTES) { w->sig[t] = __ldcg(&tr->ct[t]); }
    for (unsigned i = t; i < (unsigned)(L * N / 2); i += blockDim.x) {
        const unsigned l = i / (N / 2), j = i % (N / 2);
        uint32_t t0v = GAMMA1 - __ldcg(&tr->z.vec[l].coeffs[2 * j]);
        uint32_t t1v = GAMMA1 - __ldcg(&tr->z.vec[l].coeffs[2 * j + 1]);
        uint8_t *r = zb + l * POLYZ_PACKEDBYTES + 5 * j;
        r[0] = (uint8_t)(t0v);
        r[1] = (uint8_t)(t0v >> 8);
        r[2] = (uint8_t)(t0v >> 16);
        r[2] |= (uint8_t)(t1v << 4);
        r[3] = (uint8_t)(t1v >> 4);
        r[4] = (uint8_t)(t1v >> 12);
    }
    unsigned nh[K], tot = 0;
    for (int k = 0; k < K; ++k) { nh[k] = __ldcg(&tr->nh_row[par][k]); tot += nh[k]; }
    for (unsigned i = tot + t; i < (unsigned)OMEGA; i += blockDim.x) { hb[i] = 0; }
    int32_t *cntv = sm->a;
    unsigned rowbase = 0;
    for (unsigned k = 0; k < (unsigned)K; ++k) {
        const bool h0 = __ldcg(&tr->h.vec[k].coeffs[2 * t]) != 0;
        const bool h1 = __ldcg(&tr->h.vec[k].coeffs[2 * t + 1]) != 0;
        cntv[t] = (int32_t)(h0 + h1);
        __syncthreads();
        unsigned pos = rowbase;
        for (unsigned i = 0; i < t; ++i) { pos += (unsigned)cntv[i]; }
        if (h0) { hb[pos++] = (uint8_t)(2 * t); }
        if (h1) { hb[pos] = (uint8_t)(2 * t + 1); }
        rowbase += nh[k];
        if (t == 0) { hb[OMEGA + k] = (uint8_t)rowbase; }
        __syncthreads();
    }
}

/**************************************************
 * 이름: b_vf_z_ntt
 *
 * 설명: Verify z[l] 하나: 서명에서 풀고 (스레드당 2계수) ‖z‖ < γ1−β 검사 (실패면 bad 증가), ẑ[l] = NTT(z[l])
 *
 * 인수: - w: Verify 작업 공간 (sig 읽기, zhat·bad 쓰기)
 *       - l: 다항식 번호 0..L−1
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_vf_z_ntt(vfm_ws *w, unsigned l, smem *sm) {
    const unsigned t = threadIdx.x;
    const uint8_t *p = w->sig + CTILDEBYTES + l * POLYZ_PACKEDBYTES + 5 * t;
    int32_t a = (p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16)) & 0xfffff;
    int32_t b = (p[2] >> 4) | ((uint32_t)p[3] << 4) | ((uint32_t)p[4] << 12);
    a = GAMMA1 - a;
    b = GAMMA1 - b;
    sm->a[2 * t] = a;
    sm->a[2 * t + 1] = b;
    if (mt_over(a, GAMMA1 - BETA) | mt_over(b, GAMMA1 - BETA)) { atomicAdd(&w->bad, 1); }
    __syncthreads();
    ntt_store(w->zhat.vec[l].coeffs, sm);
}

/**************************************************
 * 이름: b_vf_t1_ntt
 *
 * 설명: Verify t1 행 k 하나: pk 에서 t1[k] 를 풀어 2^D 를 곱한 뒤 t̂1[k] = NTT
 *
 * 인수: - w: Verify 작업 공간 (pk 읽기, t1hat 쓰기)
 *       - k: 행 번호 0..K−1
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_vf_t1_ntt(vfm_ws *w, unsigned k, smem *sm) {
    const unsigned t = threadIdx.x;
    if (t < (unsigned)(N / 4)) {
        const uint8_t *p = w->pk + SEEDBYTES + k * POLYT1_PACKEDBYTES + 5 * t;
        sm->a[4 * t + 0] = (int32_t)(((p[0] >> 0) | ((uint32_t)p[1] << 8)) & 0x3FF) << D;
        sm->a[4 * t + 1] = (int32_t)(((p[1] >> 2) | ((uint32_t)p[2] << 6)) & 0x3FF) << D;
        sm->a[4 * t + 2] = (int32_t)(((p[2] >> 4) | ((uint32_t)p[3] << 4)) & 0x3FF) << D;
        sm->a[4 * t + 3] = (int32_t)(((p[3] >> 6) | ((uint32_t)p[4] << 2)) & 0x3FF) << D;
    }
    __syncthreads();
    ntt_store(w->t1hat.vec[k].coeffs, sm);
}

/**************************************************
 * 이름: b_vf_c_ntt
 *
 * 설명: Verify 챌린지: warp 0 이 c = SampleInBall(서명의 c̃) 를 공유메모리에 만들고 블록 전체가 ĉ = NTT(c)
 *
 * 인수: - w: Verify 작업 공간 (sig 읽기, cphat 쓰기)
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_vf_c_ntt(vfm_ws *w, smem *sm) {
    if (threadIdx.x < 32) { w_challenge(sm->a, w->sig, &sm->st[0], sm->buf[0]); }
    __syncthreads();
    ntt_store(w->cphat.coeffs, sm);
}

/**************************************************
 * 이름: b_vf_row
 *
 * 설명: Verify 행 k: w' = 역NTT(reduce32(Σ_l Â[k][l] ∘ ẑ[l] − ĉ ∘ t̂1[k])) → caddq → use_hint → w1' 패킹
 *
 * 인수: - w: Verify 작업 공간
 *       - k: 행 번호 0..K−1
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_vf_row(vfm_ws *w, unsigned k, smem *sm) {
    const unsigned t = threadIdx.x;
    for (unsigned c = t; c < (unsigned)N; c += 128) {
        int32_t acc = MT_MR(w->mat[k].vec[0].coeffs[c], w->zhat.vec[0].coeffs[c]);
        for (int l = 1; l < L; ++l) { acc += MT_MR(w->mat[k].vec[l].coeffs[c], w->zhat.vec[l].coeffs[c]); }
        acc -= MT_MR(w->cphat.coeffs[c], w->t1hat.vec[k].coeffs[c]);
        sm->a[c] = PQCLEAN_MLDSA87_CLEAN_reduce32(acc);
    }
    __syncthreads();
    invntt_tomont_coop(sm->a, sm->z, t);
    int32_t u0 = PQCLEAN_MLDSA87_CLEAN_use_hint(PQCLEAN_MLDSA87_CLEAN_caddq(sm->a[2 * t]), (unsigned)w->h.vec[k].coeffs[2 * t]);
    int32_t u1 = PQCLEAN_MLDSA87_CLEAN_use_hint(PQCLEAN_MLDSA87_CLEAN_caddq(sm->a[2 * t + 1]), (unsigned)w->h.vec[k].coeffs[2 * t + 1]);
    w->w1pack[k * POLYW1_PACKEDBYTES + t] = (uint8_t)(u0 | (u1 << 4));
    __syncthreads();
}

/**************************************************
 * 이름: b_vf_final
 *
 * 설명: c̃' = SHAKE256(μ ‖ w1') 를 서명의 c̃ 와 비교하고, 앞 단계 오류 수 bad 까지 반영해 result 기록
 *       μ, w1' 는 copy_cg 로 복사 (다른 블록 결과). 해시는 warp 0
 *
 * 인수: - w: Verify 작업 공간 (mu·w1pack·sig·bad 읽기, result 쓰기)
 *       - sm: 블록 공유메모리
 **************************************************/
__device__ void b_vf_final(vfm_ws *w, smem *sm) {
    copy_cg(sm->big, w->mu, CRHBYTES);
    copy_cg(sm->big + CRHBYTES, w->w1pack, K * POLYW1_PACKEDBYTES);
    if (threadIdx.x < 32) {
        wk::shake256x(sm->ct, CTILDEBYTES, &sm->st[0], sm->big, CRHBYTES + K * POLYW1_PACKEDBYTES);
        if (threadIdx.x == 0) {
            int ok = __ldcg(&w->bad) == 0;
            for (unsigned i = 0; i < CTILDEBYTES; ++i) { if (sm->ct[i] != w->sig[i]) { ok = 0; } }
            w->result = ok ? 0 : -1;
        }
    }
    __syncthreads();
}
VARIANT_END
} // namespace tk
