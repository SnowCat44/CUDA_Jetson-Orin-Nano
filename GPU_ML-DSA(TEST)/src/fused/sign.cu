#include "fused.cuh"
#include "fips202.h"
#include <cooperative_groups.h>

namespace fused {

/**************************************************
 * 이름: sign_kernel
 *
 * 설명: Sign 협력 커널 (<<<nb, 256>>>, cudaLaunchCooperativeKernel). 단계 사이 grid.sync()
 *      P1 ExpandA 56개 (호출 1개당 스레드 1개) ‖ μ, ρ'' (스레드 1개) → P2 sk unpack + NTT(s1, s2, t0) 23개
 *      → 기각 반복 { L1 ExpandMask 7개 + NTT(y) → L2 행 k 마다 A·ŷ, 역NTT, Decompose, w1 패킹
 *      → L3 c̃ = H(μ‖w1), SampleInBall, NTT(c) → L4 z 검사 7개 + 행 검사·힌트 8개 } → P3 서명 패킹
 *
 * 인수: - w: Sign 작업 공간 (입력 sk·msg·mlen, 출력 sig·iters)
 **************************************************/
__global__ void __launch_bounds__(MT_THREADS) sign_kernel(sgm_ws *w) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    __shared__ int32_t s_z[N];
    __shared__ int32_t s_a[MT_GROUPS * N];
    const unsigned int t = threadIdx.x, b = blockIdx.x, nb = gridDim.x;
    const unsigned int grp = t / 128, lt = t % 128;    /* 묶음 번호, 묶음 안 스레드 번호 */
    int32_t *a = s_a + grp * N;
    const bool rec = (b == 0 && t == 0);               /* 반복 판정 칸 초기화 */
    const uint8_t *rho = w->sk, *key = w->sk + SEEDBYTES, *tr = w->sk + 2 * SEEDBYTES;

    PH_BEGIN(PH_F_SGPREP);
    zetas_to_shared(s_z, t);

    /* ---- P1: ExpandA 56개 ---- */
    if (t < 128) {
        for (unsigned int i = b + nb * t; i < (unsigned)(K * L); i += nb * 128) {
            const unsigned int r = i / L, c = i % L;
            PQCLEAN_MLDSA87_CLEAN_poly_uniform(&w->mat[r].vec[c], rho, (uint16_t)((r << 8) + c));
        }
    } else if (b == 0 && t == 128) {
        shake256incctx st;
        uint8_t pre[2] = { 0, 0 };
        shake256_inc_init(&st);
        shake256_inc_absorb(&st, tr, TRBYTES);
        shake256_inc_absorb(&st, pre, 2);
        shake256_inc_absorb(&st, w->msg, (size_t)w->mlen);
        shake256_inc_finalize(&st);
        shake256_inc_squeeze(w->mu, CRHBYTES, &st);
        shake256_inc_ctx_release(&st);
        uint8_t kb[SEEDBYTES + RNDBYTES + CRHBYTES];
        for (int i = 0; i < SEEDBYTES; i++) { kb[i] = key[i]; }
        for (int i = 0; i < RNDBYTES; i++) { kb[SEEDBYTES + i] = 0; }
        for (int i = 0; i < CRHBYTES; i++) { kb[SEEDBYTES + RNDBYTES + i] = w->mu[i]; }
        shake256(w->rhoprime, CRHBYTES, kb, sizeof kb);
    }
    grid.sync();

    PH_ENTER(PH_F_UNPACK);
    /* ---- P2: sk unpack + NTT ---- */
    MT_FOR_TASKS(L + 2 * K, tau, act) {
        if (act && lt < (unsigned)(N / 8)) { sgm_unpack8(w->sk, tau, lt, a); }
        __syncthreads();
        ntt_coop(a, s_z, lt, act);
        if (act) {
            int32_t *dst = (tau < (unsigned)L) ? w->s1hat.vec[tau].coeffs
                         : (tau < (unsigned)(L + K)) ? w->s2hat.vec[tau - L].coeffs : w->t0hat.vec[tau - L - K].coeffs;
            dst[lt] = a[lt]; dst[lt + 128] = a[lt + 128];
        }
        __syncthreads();
    }
    grid.sync();

    uint16_t nonce = 0;
    int it = 0;
    for (;;) {
        const int par = it & 1;
        it++;
        PH_ENTER(PH_F_Y);
        /* ---- L1: y = ExpandMask, y_hat = NTT(y) ---- */
        if (rec) { w->flag[par] = 0; for (int k = 0; k < K; k++) { w->nh_row[par][k] = 0; } }
        MT_FOR_TASKS(L, l, act) {
            if (act && lt == 0) {
                PQCLEAN_MLDSA87_CLEAN_poly_uniform_gamma1(&w->y.vec[l], w->rhoprime, (uint16_t)(L * nonce + l));
            }
            __syncthreads();
            if (act) { a[lt] = w->y.vec[l].coeffs[lt]; a[lt + 128] = w->y.vec[l].coeffs[lt + 128]; }
            __syncthreads();
            ntt_coop(a, s_z, lt, act);
            if (act) { w->yhat.vec[l].coeffs[lt] = a[lt]; w->yhat.vec[l].coeffs[lt + 128] = a[lt + 128]; }
            __syncthreads();
        }
        nonce++;
        grid.sync();

        PH_ENTER(PH_F_SGROWS);
        /* ---- L2: 행 k: w = NTT Inverse(reduce(A_hat_k·y_hat)) → caddq → decompose → w1 packing ---- */
        MT_FOR_TASKS(K, k, act) {
            if (act) {
                for (unsigned int c = lt; c < (unsigned)N; c += 128) {
                    int32_t acc = MT_MR(w->mat[k].vec[0].coeffs[c], w->yhat.vec[0].coeffs[c]);
                    for (int l = 1; l < L; ++l) { acc += MT_MR(w->mat[k].vec[l].coeffs[c], w->yhat.vec[l].coeffs[c]); }
                    a[c] = PQCLEAN_MLDSA87_CLEAN_reduce32(acc);
                }
            }
            __syncthreads();
            invntt_tomont_coop(a, s_z, lt, act);
            if (act) {
                int32_t h0, h1, l0, l1;
                h0 = PQCLEAN_MLDSA87_CLEAN_decompose(&l0, PQCLEAN_MLDSA87_CLEAN_caddq(a[2 * lt]));
                h1 = PQCLEAN_MLDSA87_CLEAN_decompose(&l1, PQCLEAN_MLDSA87_CLEAN_caddq(a[2 * lt + 1]));
                w->w1.vec[k].coeffs[2 * lt] = h0; w->w1.vec[k].coeffs[2 * lt + 1] = h1;
                w->w0.vec[k].coeffs[2 * lt] = l0; w->w0.vec[k].coeffs[2 * lt + 1] = l1;
                w->w1pack[k * POLYW1_PACKEDBYTES + lt] = (uint8_t)(h0 | (h1 << 4));
            }
            __syncthreads();
        }
        grid.sync();

        PH_ENTER(PH_F_CHAL);
        /* ---- L3: c_tild = H(mu‖w1), c = SampleInBall(c_tild), c_hat = NTT(c) ---- */
        if (b == 0) {
            if (t == 0) {
                shake256incctx st;
                shake256_inc_init(&st);
                shake256_inc_absorb(&st, w->mu, CRHBYTES);
                shake256_inc_absorb(&st, w->w1pack, K * POLYW1_PACKEDBYTES);
                shake256_inc_finalize(&st);
                shake256_inc_squeeze(w->sig, CTILDEBYTES, &st);
                shake256_inc_ctx_release(&st);
                PQCLEAN_MLDSA87_CLEAN_poly_challenge(&w->cp, w->sig);
            }
            __syncthreads();
            const bool act = (grp == 0);
            if (act) { a[lt] = w->cp.coeffs[lt]; a[lt + 128] = w->cp.coeffs[lt + 128]; }
            __syncthreads();
            ntt_coop(a, s_z, lt, act);
            if (act) { w->cphat.coeffs[lt] = a[lt]; w->cphat.coeffs[lt + 128] = a[lt + 128]; }
        }
        grid.sync();

        PH_ENTER(PH_F_CHECK);
        /* ---- L4: 작업 15개 = z 검사 7개 + 행 검사·힌트 8개 ---- */
        MT_FOR_TASKS(L + K, tau, act) {
            const bool isz = tau < (unsigned)L;
            const unsigned int k = isz ? 0 : tau - L;
            int bad = 0;
            unsigned int cnt = 0;
            int32_t w0p[2] = { 0, 0 };
            /* 1단계: z = c_hat·s1_hat[l], 행 = c_hat·s2_hat[k] */
            if (act) {
                const int32_t *s = isz ? w->s1hat.vec[tau].coeffs : w->s2hat.vec[k].coeffs;
                a[lt] = MT_MR(w->cphat.coeffs[lt], s[lt]);
                a[lt + 128] = MT_MR(w->cphat.coeffs[lt + 128], s[lt + 128]);
            }
            __syncthreads();
            invntt_tomont_coop(a, s_z, lt, act);
            if (act) {
                for (int q = 0; q < 2; ++q) {
                    const unsigned int c = lt + 128 * q;
                    if (isz) {                                         /* z = reduce(NTT Inverse + y), ||z|| < gamma1−beta */
                        int32_t v = PQCLEAN_MLDSA87_CLEAN_reduce32(a[c] + w->y.vec[tau].coeffs[c]);
                        w->z.vec[tau].coeffs[c] = v;
                        bad |= mt_over(v, GAMMA1 - BETA);
                    } else {                                           /* w0 − cs2 = reduce, ||.|| < gamma2−beta */
                        int32_t v = PQCLEAN_MLDSA87_CLEAN_reduce32(w->w0.vec[k].coeffs[c] - a[c]);
                        w0p[q] = v;
                        bad |= mt_over(v, GAMMA2 - BETA);
                    }
                }
            }
            __syncthreads();
            /* 2단계: ct0 = reduce(NTT Inverse(c_hat·t0_hat[k])), ||ct0|| < gamma2, 힌트 = make_hint(w0−cs2+ct0, w1) */
            const bool act2 = act && !isz;
            if (act2) {
                a[lt] = MT_MR(w->cphat.coeffs[lt], w->t0hat.vec[k].coeffs[lt]);
                a[lt + 128] = MT_MR(w->cphat.coeffs[lt + 128], w->t0hat.vec[k].coeffs[lt + 128]);
            }
            __syncthreads();
            invntt_tomont_coop(a, s_z, lt, act2);
            if (act2) {
                for (int q = 0; q < 2; ++q) {
                    const unsigned int c = lt + 128 * q;
                    int32_t hv = PQCLEAN_MLDSA87_CLEAN_reduce32(a[c]);
                    bad |= mt_over(hv, GAMMA2);
                    unsigned int hb = PQCLEAN_MLDSA87_CLEAN_make_hint(w0p[q] + hv, w->w1.vec[k].coeffs[c]);
                    w->h.vec[k].coeffs[c] = (int32_t)hb;
                    cnt += hb;
                }
                if (cnt) { atomicAdd(&w->nh_row[par][k], cnt); }
            }
            if (bad) { atomicAdd(&w->flag[par], 1); }
            __syncthreads();
        }
        grid.sync();
        unsigned int tot = 0;
        for (int k = 0; k < K; k++) { tot += w->nh_row[par][k]; }
        if (w->flag[par] == 0 && tot <= (unsigned)OMEGA) { break; }
    }

    PH_ENTER(PH_F_PACK);
    /* ---- P3: 서명 packing ---- */
    {
        const int par = (it - 1) & 1;
        uint8_t *zb = w->sig + CTILDEBYTES;
        uint8_t *hb = w->sig + CTILDEBYTES + L * POLYZ_PACKEDBYTES;
        const unsigned int gt = b * blockDim.x + t, nt = nb * blockDim.x;
        for (unsigned int i = gt; i < (unsigned)(L * N / 2); i += nt) {
            const unsigned int l = i / (N / 2), j = i % (N / 2);
            uint32_t t0v = GAMMA1 - w->z.vec[l].coeffs[2 * j], t1v = GAMMA1 - w->z.vec[l].coeffs[2 * j + 1];
            uint8_t *r = zb + l * POLYZ_PACKEDBYTES + 5 * j;
            r[0] = (uint8_t)(t0v);
            r[1] = (uint8_t)(t0v >> 8);
            r[2] = (uint8_t)(t0v >> 16);
            r[2] |= (uint8_t)(t1v << 4);
            r[3] = (uint8_t)(t1v >> 4);
            r[4] = (uint8_t)(t1v >> 12);
        }
        unsigned int tot = 0;
        for (int k = 0; k < K; k++) { tot += w->nh_row[par][k]; }
        for (unsigned int i = tot + gt; i < (unsigned)OMEGA; i += nt) { hb[i] = 0; }
        MT_FOR_TASKS(K, k, act) {
            int32_t *cntv = a;
            unsigned int c2 = 0;
            if (act) {
                c2 = (w->h.vec[k].coeffs[2 * lt] != 0) + (w->h.vec[k].coeffs[2 * lt + 1] != 0);
                cntv[lt] = (int32_t)c2;
            }
            __syncthreads();
            if (act) {
                unsigned int pos = 0;
                for (unsigned int i = 0; i < (unsigned)k; i++) { pos += w->nh_row[par][i]; }
                const unsigned int rowbase = pos;
                for (unsigned int i = 0; i < lt; i++) { pos += (unsigned)cntv[i]; }
                if (w->h.vec[k].coeffs[2 * lt] != 0)     { hb[pos++] = (uint8_t)(2 * lt); }
                if (w->h.vec[k].coeffs[2 * lt + 1] != 0) { hb[pos]   = (uint8_t)(2 * lt + 1); }
                if (lt == 0) { hb[OMEGA + k] = (uint8_t)(rowbase + w->nh_row[par][k]); }
            }
            __syncthreads();
        }
        if (rec) { w->iters = it; }
    }
    PH_ENTER(PH_END);
}

} // namespace fused
