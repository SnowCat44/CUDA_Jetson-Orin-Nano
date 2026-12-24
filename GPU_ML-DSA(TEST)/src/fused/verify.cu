#include "fused.cuh"
#include "fips202.h"
#include <cooperative_groups.h>

namespace fused {

/**************************************************
 * 이름: verify_kernel
 *
 * 설명: Verify 협력 커널 (<<<nb, 256>>>, cudaLaunchCooperativeKernel). 단계 사이 grid.sync()
 *      P1 ExpandA 56개 ‖ μ = H(H(pk), 0, 0, M) ‖ SampleInBall ‖ 힌트 해독 ‖ z unpack·노름 검사
 *      → P2 NTT 16개 (ẑ 7개, t̂1·2^d 8개, ĉ 1개) → P3 행 k 마다 A·ẑ − ĉ·t̂1, 역NTT, UseHint, w1 패킹
 *      → P4 c̃' = H(μ‖w1) 와 c̃ 비교 (스레드 1개)
 *
 * 인수: - w: Verify 작업 공간 (입력 pk·sig·msg·mlen, 출력 result: 0 통과 / −1 거부)
 **************************************************/
__global__ void __launch_bounds__(MT_THREADS) verify_kernel(vfm_ws *w) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    __shared__ int32_t s_z[N];
    __shared__ int32_t s_a[MT_GROUPS * N];
    const unsigned int t = threadIdx.x, b = blockIdx.x, nb = gridDim.x;
    const unsigned int grp = t / 128, lt = t % 128;
    int32_t *a = s_a + grp * N;
    const bool rec = (b == 0 && t == 0);
    const uint8_t *rho = w->pk;

    if (rec) { w->bad = 0; }
    PH_BEGIN(PH_F_INIT);
    zetas_to_shared(s_z, t);
    grid.sync();

    PH_ENTER(PH_F_VFPREP);
    /* ---- P1 ---- */
    if (t < 128) {                                                      /* ExpandA 56개 */
        for (unsigned int i = b + nb * t; i < (unsigned)(K * L); i += nb * 128) {
            const unsigned int r = i / L, c = i % L;
            PQCLEAN_MLDSA87_CLEAN_poly_uniform(&w->mat[r].vec[c], rho, (uint16_t)((r << 8) + c));
        }
    } else if (b == 0 && t == 128) {                                    /* mu = H(H(pk) || 0 || 0 || m) */
        uint8_t tr[TRBYTES];
        shake256(tr, TRBYTES, w->pk, VF_PKB);
        shake256incctx st;
        uint8_t pre[2] = { 0, 0 };
        shake256_inc_init(&st);
        shake256_inc_absorb(&st, tr, TRBYTES);
        shake256_inc_absorb(&st, pre, 2);
        shake256_inc_absorb(&st, w->msg, (size_t)w->mlen);
        shake256_inc_finalize(&st);
        shake256_inc_squeeze(w->mu, CRHBYTES, &st);
        shake256_inc_ctx_release(&st);
    } else if (b == (1 % nb) && t == 160) {                             /* c = SampleInBall(c_tild) */
        PQCLEAN_MLDSA87_CLEAN_poly_challenge(&w->cp, w->sig);
    } else if (b == (2 % nb) && t == 192) {                             /* 힌트 검사 */
        if (vfm_decode_hint(w->sig + CTILDEBYTES + L * POLYZ_PACKEDBYTES, &w->h)) { atomicAdd(&w->bad, 1); }
    } else if (t >= 224) {                                              /* z unpack + 검사 */
        int bad = 0;
        for (unsigned int i = b * 32 + (t - 224); i < (unsigned)(L * N / 2); i += nb * 32) {
            const unsigned int l = i / (N / 2), j = i % (N / 2);
            const uint8_t *p = w->sig + CTILDEBYTES + l * POLYZ_PACKEDBYTES + 5 * j;
            int32_t c0, c1;
            c0  = p[0];
            c0 |= (uint32_t)p[1] << 8;
            c0 |= (uint32_t)p[2] << 16;
            c0 &= 0xFFFFF;
            c1  = p[2] >> 4;
            c1 |= (uint32_t)p[3] << 4;
            c1 |= (uint32_t)p[4] << 12;
            c0 = GAMMA1 - c0; c1 = GAMMA1 - c1;
            w->z.vec[l].coeffs[2 * j] = c0; w->z.vec[l].coeffs[2 * j + 1] = c1;
            bad |= mt_over(c0, GAMMA1 - BETA) | mt_over(c1, GAMMA1 - BETA);
        }
        if (bad) { atomicAdd(&w->bad, 1); }
    }
    grid.sync();

    PH_ENTER(PH_F_NTT);
    /* ---- P2: NTT 16개 = z_hat 7개, t1_hat 8개(pk unpack -> ·2^d), c_hat 1개 ---- */
    MT_FOR_TASKS(L + K + 1, tau, act) {
        if (act) {
            if (tau < (unsigned)L) {
                a[lt] = w->z.vec[tau].coeffs[lt]; a[lt + 128] = w->z.vec[tau].coeffs[lt + 128];
            } else if (tau < (unsigned)(L + K)) {
                if (lt < (unsigned)(N / 4)) {
                    const uint8_t *p = w->pk + SEEDBYTES + (tau - L) * POLYT1_PACKEDBYTES + 5 * lt;
                    a[4 * lt + 0] = (int32_t)(((p[0] >> 0) | ((uint32_t)p[1] << 8)) & 0x3FF) << D;
                    a[4 * lt + 1] = (int32_t)(((p[1] >> 2) | ((uint32_t)p[2] << 6)) & 0x3FF) << D;
                    a[4 * lt + 2] = (int32_t)(((p[2] >> 4) | ((uint32_t)p[3] << 4)) & 0x3FF) << D;
                    a[4 * lt + 3] = (int32_t)(((p[3] >> 6) | ((uint32_t)p[4] << 2)) & 0x3FF) << D;
                }
            } else {
                a[lt] = w->cp.coeffs[lt]; a[lt + 128] = w->cp.coeffs[lt + 128];
            }
        }
        __syncthreads();
        ntt_coop(a, s_z, lt, act);
        if (act) {
            int32_t *dst = (tau < (unsigned)L) ? w->zhat.vec[tau].coeffs
                         : (tau < (unsigned)(L + K)) ? w->t1hat.vec[tau - L].coeffs : w->cphat.coeffs;
            dst[lt] = a[lt]; dst[lt + 128] = a[lt + 128];
        }
        __syncthreads();
    }
    grid.sync();

    PH_ENTER(PH_F_VFROWS);
    /* ---- P3: 행 k: A_hat_k·z_hat − c_hat·t1_hat_k → reduce → NTT Inverse → caddq → use_hint → w1 packing ---- */
    MT_FOR_TASKS(K, k, act) {
        if (act) {
            for (unsigned int c = lt; c < (unsigned)N; c += 128) {
                int32_t acc = MT_MR(w->mat[k].vec[0].coeffs[c], w->zhat.vec[0].coeffs[c]);
                for (int l = 1; l < L; ++l) { acc += MT_MR(w->mat[k].vec[l].coeffs[c], w->zhat.vec[l].coeffs[c]); }
                acc -= MT_MR(w->cphat.coeffs[c], w->t1hat.vec[k].coeffs[c]);
                a[c] = PQCLEAN_MLDSA87_CLEAN_reduce32(acc);
            }
        }
        __syncthreads();
        invntt_tomont_coop(a, s_z, lt, act);
        if (act) {
            int32_t u0 = PQCLEAN_MLDSA87_CLEAN_use_hint(PQCLEAN_MLDSA87_CLEAN_caddq(a[2 * lt]), (unsigned)w->h.vec[k].coeffs[2 * lt]);
            int32_t u1 = PQCLEAN_MLDSA87_CLEAN_use_hint(PQCLEAN_MLDSA87_CLEAN_caddq(a[2 * lt + 1]), (unsigned)w->h.vec[k].coeffs[2 * lt + 1]);
            w->w1pack[k * POLYW1_PACKEDBYTES + lt] = (uint8_t)(u0 | (u1 << 4));
        }
        __syncthreads();
    }
    grid.sync();

    PH_ENTER(PH_F_VFCMP);
    /* ---- P4: c_tile` = H(mu||w1), 비교 ---- */
    if (rec) {
        uint8_t c2[CTILDEBYTES];
        shake256incctx st;
        shake256_inc_init(&st);
        shake256_inc_absorb(&st, w->mu, CRHBYTES);
        shake256_inc_absorb(&st, w->w1pack, K * POLYW1_PACKEDBYTES);
        shake256_inc_finalize(&st);
        shake256_inc_squeeze(c2, CTILDEBYTES, &st);
        shake256_inc_ctx_release(&st);
        int ok = (w->bad == 0);
        for (int i = 0; i < CTILDEBYTES; ++i) { if (w->sig[i] != c2[i]) { ok = 0; } }
        w->result = ok ? 0 : -1;
    }
    PH_ENTER(PH_END);
}

} // namespace fused
