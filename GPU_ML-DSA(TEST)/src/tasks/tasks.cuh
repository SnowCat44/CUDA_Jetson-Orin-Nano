/*
 * src/tasks/tasks.cuh  ---  협력 커널 (src/coop) 이 쓰는 작업 함수
 *
 * 블록 = 128스레드 = warp 4개
 *   warp 작업 (tk::w_*) : warp 하나가 25-lane SHAKE 하나 담당. warp 32스레드 공동 호출, __syncwarp 만 사용
 *   블록 작업 (tk::b_*) : 블록 128스레드가 다항식 하나 (협력 NTT) 담당. 블록 전체 공동 호출, __syncthreads 사용
 * 계산 내용은 src/parallel 의 자식 커널과 같음 (기각 샘플링·패킹 등 직렬 부분도 같은 순서)
 */
#pragma once
#include <cuda_runtime.h>
#include "wshake.cuh"
#include "variant.cuh"
#include "../common/keygen.cuh"
#include "../common/sign.cuh"
#include "../common/verify.cuh"

#define TK_TPB  128                        /* 블록당 스레드 */
#define TK_WPB  (TK_TPB / 32)              /* 블록당 warp = 4 */
#define TK_ABUF (5 * 168 + 2)              /* ExpandA 버퍼 (warp 당) */

namespace tk {
VARIANT_BEGIN
/* 블록 공유메모리 */
struct smem {
    int32_t z[N];                          /* zeta 표 */
    int32_t a[N];                          /* 협력 NTT 작업 다항식 */
    int skip;                              /* 이미 탈락한 시도의 검사 생략 여부 */
    wk::state st[TK_WPB];                  /* warp 별 SHAKE 상태 */
    uint8_t ct[CTILDEBYTES];               /* c̃ */
    uint8_t seed[2 * SEEDBYTES + CRHBYTES];/* KeyGen: ρ ‖ ρ' ‖ K */
    union {
        uint8_t buf[TK_WPB][TK_ABUF];      /* warp 별 SHAKE 출력 버퍼 */
        uint8_t big[TK_WPB * TK_ABUF];     /* 블록 작업용 큰 버퍼 (pk, μ ‖ w1 복사) */
    };
};

__device__ void block_init(smem *sm);
__device__ void copy_cg(uint8_t *dst, const uint8_t *src, unsigned n);

/* ---- warp 작업 ---- */
__device__ void w_poly_uniform(poly *out, const uint8_t *rho, uint16_t nonce, wk::state *st, uint8_t *buf);
__device__ void w_poly_eta(poly *out, const uint8_t *seed, uint16_t nonce, wk::state *st, uint8_t *buf);
__device__ void w_poly_gamma1(poly *out, const uint8_t *seed, uint16_t nonce, wk::state *st, uint8_t *buf);
__device__ void w_challenge(int32_t *c, const uint8_t *ctilde, wk::state *st, uint8_t *buf);
__device__ void w_kg_seed(const kgm_ws *w, smem *sm);
__device__ void w_sg_prepare(sgm_ws *w, wk::state *st);
__device__ void w_vf_prepare(vfm_ws *w, wk::state *st, uint8_t *buf);
__device__ void w_vf_hint(vfm_ws *w);

/* ---- 블록 작업 ---- */
__device__ void b_kg_expand_s(kgm_ws *w, unsigned j, smem *sm);
__device__ void b_kg_row(kgm_ws *w, unsigned k, smem *sm);
__device__ void b_kg_tr(kgm_ws *w, smem *sm);
__device__ void b_sg_unpack_ntt(sgm_ws *w, unsigned tau, smem *sm);
__device__ void b_sg_y_ntt(const sgm_ws *w, sg_try *tr, unsigned first, unsigned step, unsigned n, unsigned nonce0, smem *sm);
__device__ void b_sg_row(const sgm_ws *w, sg_try *tr, unsigned k, smem *sm);
__device__ void b_sg_challenge(const sgm_ws *w, sg_try *tr, smem *sm);
__device__ void b_sg_check(const sgm_ws *w, sg_try *tr, unsigned tau, int par, smem *sm);
__device__ bool b_sg_failed(const sg_try *tr, int par, smem *sm);
__device__ bool b_sg_accept(const sg_try *tr, int par);
__device__ void b_sg_pack(sgm_ws *w, const sg_try *tr, int par, smem *sm);
__device__ void b_vf_z_ntt(vfm_ws *w, unsigned l, smem *sm);
__device__ void b_vf_t1_ntt(vfm_ws *w, unsigned k, smem *sm);
__device__ void b_vf_c_ntt(vfm_ws *w, smem *sm);
__device__ void b_vf_row(vfm_ws *w, unsigned k, smem *sm);
__device__ void b_vf_final(vfm_ws *w, smem *sm);
VARIANT_END
} // namespace tk
