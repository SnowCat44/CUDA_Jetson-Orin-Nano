#include <cooperative_groups.h>
#include "compare.cuh"
#include "../common/ntt_coop.cuh"

namespace cg = cooperative_groups;

namespace cp {
#ifdef COOP_R128
namespace r128 {
#endif

/**************************************************
 * 이름: seed_shared
 *
 * 설명: 시드 해시를 블록 0 만 계산해 전역메모리에 기록하고, grid.sync 뒤 모든 블록이 공유메모리로 복사
 *
 * 인수: - w: KeyGen 작업 공간 (rho·rhoprime·key 를 전달 공간으로 사용)
 *       - sm: 블록 공유메모리 (seed 쓰기)
 *       - grid: 그리드 동기화 객체
 **************************************************/
static __device__ __forceinline__ void seed_shared(kgm_ws *w, tk::smem *sm, cg::grid_group &grid) {
    const unsigned t = threadIdx.x;
    if (blockIdx.x == 0) {
        if (t < 32) { tk::w_kg_seed(w, sm); }
        __syncthreads();
        if (t < SEEDBYTES) {
            w->rho[t] = sm->seed[t];
            w->key[t] = sm->seed[SEEDBYTES + CRHBYTES + t];
        }
        if (t < CRHBYTES) { w->rhoprime[t] = sm->seed[SEEDBYTES + t]; }
    }
    grid.sync();
    if (t < SEEDBYTES) {
        sm->seed[t] = __ldcg(&w->rho[t]);
        sm->seed[SEEDBYTES + CRHBYTES + t] = __ldcg(&w->key[t]);
    }
    if (t < CRHBYTES) { sm->seed[SEEDBYTES + t] = __ldcg(&w->rhoprime[t]); }
}

/**************************************************
 * 이름: expand_s_only
 *
 * 설명: 비밀 다항식 j 의 ExpandS 와 η 패킹만 계산 (tk::b_kg_expand_s 에서 NTT 제외)
 *
 * 인수: - w: KeyGen 작업 공간
 *       - j: 다항식 번호 0..L+K−1
 *       - sm: 블록 공유메모리
 **************************************************/
static __device__ __forceinline__ void expand_s_only(kgm_ws *w, unsigned j, tk::smem *sm) {
    poly *p = j < (unsigned)L ? &w->s1.vec[j] : &w->s2.vec[j - L];
    if (threadIdx.x < 32) {
        tk::w_poly_eta(p, sm->seed + SEEDBYTES, (uint16_t)j, &sm->st[0], sm->buf[0]);
        if (threadIdx.x == 0) { PQCLEAN_MLDSA87_CLEAN_polyeta_pack(w->sk + KGM_SK_ETA + j * POLYETA_PACKEDBYTES, p); }
    }
    __syncthreads();
}

/**************************************************
 * 이름: ntt_s1
 *
 * 설명: ŝ1[l] = NTT(s1[l]). 블록 전체가 다항식 하나를 계산
 *
 * 인수: - w: KeyGen 작업 공간
 *       - l: 다항식 번호 0..L−1
 *       - sm: 블록 공유메모리
 **************************************************/
static __device__ __forceinline__ void ntt_s1(kgm_ws *w, unsigned l, tk::smem *sm) {
    const unsigned t = threadIdx.x;
    sm->a[t] = w->s1.vec[l].coeffs[t];
    sm->a[t + 128] = w->s1.vec[l].coeffs[t + 128];
    __syncthreads();
    ntt_coop(sm->a, sm->z, t);
    w->s1hat.vec[l].coeffs[t] = sm->a[t];
    w->s1hat.vec[l].coeffs[t + 128] = sm->a[t + 128];
    __syncthreads();
}

/**************************************************
 * 이름: kg_body
 *
 * 설명: 비교용 KeyGen 본문. 작업 배정은 cp::keygen_kernel 과 같음
 *
 * 인수: - w: KeyGen 작업 공간
 *       - sm: 블록 공유메모리
 *       - SHARE: 시드를 블록 0 이 계산해 공유할지 여부
 *       - LATE: NTT(s1) 을 별도 구간으로 뺄지 여부
 **************************************************/
template <bool SHARE, bool LATE>
static __device__ __forceinline__ void kg_body(kgm_ws *w, tk::smem *sm) {
    cg::grid_group grid = cg::this_grid();
    const unsigned t = threadIdx.x, b = blockIdx.x, nb = gridDim.x, warp = t >> 5;
    const unsigned gw = b * TK_WPB + warp, nw = nb * TK_WPB;
    tk::block_init(sm);
    if (SHARE) {
        seed_shared(w, sm, grid);
    } else if (t < 32) {
        tk::w_kg_seed(w, sm);
    }
    __syncthreads();
    if (b == 0 && t < SEEDBYTES) {
        w->pk[t] = sm->seed[t];
        w->sk[t] = sm->seed[t];
        w->sk[SEEDBYTES + t] = sm->seed[SEEDBYTES + CRHBYTES + t];
    }
    for (unsigned i = gw; i < (unsigned)(K * L); i += nw) {
        const unsigned r = i / L, c = i % L;
        tk::w_poly_uniform(&w->mat[r].vec[c], sm->seed, (uint16_t)((r << 8) + c), &sm->st[warp], sm->buf[warp]);
    }
    __syncthreads();
    for (unsigned j = nb - 1 - b; j < (unsigned)(L + K); j += nb) {
        if (LATE) { expand_s_only(w, j, sm); }
        else { tk::b_kg_expand_s(w, j, sm); }
    }
    grid.sync();
    if (LATE) {
        for (unsigned l = b; l < (unsigned)L; l += nb) { ntt_s1(w, l, sm); }
        grid.sync();
    }
    for (unsigned k = b; k < (unsigned)K; k += nb) { tk::b_kg_row(w, k, sm); }
    grid.sync();
    if (b == 0) { tk::b_kg_tr(w, sm); }
}

/* 시드만 공유 */
__global__ void __launch_bounds__(TK_TPB) kg_share_kernel(kgm_ws *w) {
    __shared__ tk::smem sm;
    kg_body<true, false>(w, &sm);
}

/* NTT(s1) 만 별도 구간 */
__global__ void __launch_bounds__(TK_TPB) kg_late_kernel(kgm_ws *w) {
    __shared__ tk::smem sm;
    kg_body<false, true>(w, &sm);
}

/* 두 가지 모두 */
__global__ void __launch_bounds__(TK_TPB) kg_both_kernel(kgm_ws *w) {
    __shared__ tk::smem sm;
    kg_body<true, true>(w, &sm);
}

#ifdef COOP_R128
} // namespace r128
#endif
} // namespace cp
