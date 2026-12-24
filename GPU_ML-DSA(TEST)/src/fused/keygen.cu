#include "fused.cuh"
#include "fips202.h"
#include "packing.h"
#include <cooperative_groups.h>

namespace fused {

/**************************************************
 * 이름: seed_expand
 *
 * 설명: KeyGen 시드 확장. (ρ, ρ', K) = SHAKE256(seed ‖ K ‖ L, 128바이트) 를 작업 공간에 저장
 *
 * 인수: - w: KeyGen 작업 공간 (seed 읽기, rho·rhoprime·key 쓰기)
 **************************************************/
__device__ static void seed_expand(kgm_ws *w) {
    uint8_t buf[2 * SEEDBYTES + CRHBYTES];
    for (int i = 0; i < SEEDBYTES; ++i) { buf[i] = w->seed[i]; }
    buf[SEEDBYTES + 0] = K; buf[SEEDBYTES + 1] = L;
    shake256(buf, 2 * SEEDBYTES + CRHBYTES, buf, SEEDBYTES + 2);
    for (int i = 0; i < SEEDBYTES; ++i) { w->rho[i] = buf[i]; }
    for (int i = 0; i < CRHBYTES;  ++i) { w->rhoprime[i] = buf[SEEDBYTES + i]; }
    for (int i = 0; i < SEEDBYTES; ++i) { w->key[i] = buf[SEEDBYTES + CRHBYTES + i]; }
}

/**************************************************
 * 이름: keygen_kernel
 *
 * 설명: KeyGen 협력 커널 (<<<nb, 256>>>, cudaLaunchCooperativeKernel). 단계 사이 grid.sync()
 *      P0 시드 확장 (스레드 1개) → P1 ExpandA 56개 ‖ ExpandS 15개 (호출 1개당 스레드 1개)
 *      → P2 NTT(s1) 7개 (다항식당 128스레드) → P3 행 k 마다 A·ŝ1, 역NTT, t1·t0 패킹
 *      → P4 tr = H(pk) (스레드 1개)
 *
 * 인수: - w: KeyGen 작업 공간 (입력 seed, 출력 pk·sk)
 **************************************************/
__global__ void __launch_bounds__(MT_THREADS) keygen_kernel(kgm_ws *w) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    __shared__ int32_t s_z[N];
    __shared__ int32_t s_a[MT_GROUPS * N];
    const unsigned int t = threadIdx.x, b = blockIdx.x, nb = gridDim.x;
    const unsigned int grp = t / 128, lt = t % 128;    /* 묶음 번호, 묶음 안 스레드 번호 */
    int32_t *a = s_a + grp * N;
    const bool rec = (b == 0 && t == 0);

    PH_BEGIN(PH_F_SEED);
    zetas_to_shared(s_z, t);

    /* ---- P0: seed 확장 (호출 1개 → 스레드 1개) ---- */
    if (rec) { seed_expand(w); }
    grid.sync();

    PH_ENTER(PH_F_EXPAND);
    /* ---- P1: ExpandA 56개 || ExpandS 15개 ---- */
    if (t < 128) {                                     /* 앞쪽 128스레드: ExpandA. 원소 i -> 블록 i mod nb */
        for (unsigned int i = b + nb * t; i < (unsigned)(K * L); i += nb * 128) {
            const unsigned int r = i / L, c = i % L;
            PQCLEAN_MLDSA87_CLEAN_poly_uniform(&w->mat[r].vec[c], w->rho, (uint16_t)((r << 8) + c));
        }
    } else {                                           /* 뒤쪽 128스레드: ExpandS (s1: 0..6, s2: 7..14) */
        for (unsigned int j = b + nb * (t - 128); j < (unsigned)(L + K); j += nb * 128) {
            poly *p = (j < (unsigned)L) ? &w->s1.vec[j] : &w->s2.vec[j - L];
            PQCLEAN_MLDSA87_CLEAN_poly_uniform_eta(p, w->rhoprime, (uint16_t)j);
            PQCLEAN_MLDSA87_CLEAN_polyeta_pack(w->sk + KGM_SK_ETA + j * POLYETA_PACKEDBYTES, p);
        }
    }
    if (b == 0) {                                      /* pk, sk 앞부분: ρ, K */
        for (unsigned int i = t; i < (unsigned)SEEDBYTES; i += blockDim.x) {
            w->pk[i] = w->rho[i]; w->sk[i] = w->rho[i]; w->sk[SEEDBYTES + i] = w->key[i];
        }
    }
    grid.sync();

    PH_ENTER(PH_F_NTT);
    /* ---- P2: s_hat1 = NTT(s1) ---- */
    MT_FOR_TASKS(L, l, act) {
        if (act) { a[lt] = w->s1.vec[l].coeffs[lt]; a[lt + 128] = w->s1.vec[l].coeffs[lt + 128]; }
        __syncthreads();
        ntt_coop(a, s_z, lt, act);
        if (act) { w->s1hat.vec[l].coeffs[lt] = a[lt]; w->s1hat.vec[l].coeffs[lt + 128] = a[lt + 128]; }
        __syncthreads();
    }
    grid.sync();

    PH_ENTER(PH_F_ROWS);
    /* ---- P3: 행 k = 0..7 을 배분, 행마다 matvec -> reduce -> NTT_Inverse ---- */
    MT_FOR_TASKS(K, k, act) {
        if (act) {
            for (unsigned int c = lt; c < (unsigned)N; c += 128) {
                int32_t acc = MT_MR(w->mat[k].vec[0].coeffs[c], w->s1hat.vec[0].coeffs[c]);
                for (int l = 1; l < L; ++l) { acc += MT_MR(w->mat[k].vec[l].coeffs[c], w->s1hat.vec[l].coeffs[c]); }
                a[c] = PQCLEAN_MLDSA87_CLEAN_reduce32(acc);
            }
        }
        __syncthreads();
        invntt_tomont_coop(a, s_z, lt, act);
        if (act && lt < (unsigned)(N / 8)) { kgm_finish8(w, k, lt, a); }   /* 32스레드 × 8계수 */
        __syncthreads();
    }
    grid.sync();

    PH_ENTER(PH_F_TR);
    /* ---- P4: tr = H(pk) -> sk ---- */
    if (rec) { shake256(w->sk + KGM_SK_TR, TRBYTES, w->pk, KGM_PKB); }
    PH_ENTER(PH_END);
}

} // namespace fused
