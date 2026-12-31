#include "coop.cuh"
#include "seed_shared.cuh"
#include "../common/phase.cuh"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

/**************************************************
 * 이름: FOR_WARP_TASKS
 *
 * 설명: warp 작업 0..n−1 을 그리드 전체 warp 에 배분 (전역 warp 번호 gw 부터 전체 warp 수 간격)
 *
 * 인수: - i: 작업 번호 변수 이름
 *       - n: 작업 수
 **************************************************/
#define FOR_WARP_TASKS(i, n) for (unsigned i = gw; i < (unsigned)(n); i += nw)

/**************************************************
 * 이름: FOR_BLOCK_TASKS_REV
 *
 * 설명: 블록 작업 0..n−1 을 뒤쪽 블록부터 배분 (블록 nb−1 이 작업 0). 앞쪽 블록이 맡는 warp 작업과 겹침을 줄임
 *       블록 전체가 같은 횟수로 반복하므로 안에서 __syncthreads 사용 가능
 *
 * 인수: - j: 작업 번호 변수 이름
 *       - n: 작업 수
 **************************************************/
#define FOR_BLOCK_TASKS_REV(j, n) for (unsigned j = nb - 1 - b; j < (unsigned)(n); j += nb)

/**************************************************
 * 이름: FOR_BLOCK_TASKS
 *
 * 설명: 블록 작업 0..n−1 을 앞쪽 블록부터 배분 (블록 b 가 작업 b, b+nb, …)
 *
 * 인수: - j: 작업 번호 변수 이름
 *       - n: 작업 수
 **************************************************/
#define FOR_BLOCK_TASKS(j, n) for (unsigned j = b; j < (unsigned)(n); j += nb)

namespace cp {
#ifdef COOP_R128
namespace r128 {
#endif

/**************************************************
 * 이름: keygen_kernel
 *
 * 설명: KeyGen 협력 커널 <<<nb, 128>>>
 *       P0 블록 0 이 시드 확장 → grid.sync 로 공유 → P1 ExpandA 56개 (warp 작업) ‖ ExpandS + η 패킹 + NTT(s1) 15개 (블록 작업)
 *       → grid.sync → P2 행 k 계산 (블록 작업 K개) → grid.sync → P3 블록 0 이 tr = H(pk)
 *
 * 인수: - w: KeyGen 작업 공간 (seed 입력, pk·sk 출력)
 **************************************************/
__global__ void __launch_bounds__(TK_TPB) keygen_kernel(kgm_ws *w) {
    cg::grid_group grid = cg::this_grid();
    __shared__ tk::smem sm;
    const unsigned t = threadIdx.x, b = blockIdx.x, nb = gridDim.x, warp = t >> 5;
    const unsigned gw = b * TK_WPB + warp, nw = nb * TK_WPB;
    PH_BEGIN(PH_F_EXPAND);
    TL_MARK(0);
    tk::block_init(&sm);
    kg_seed_shared(w, &sm, grid);
    FOR_WARP_TASKS(i, K * L) {
        const unsigned r = i / L, c = i % L;
        tk::w_poly_uniform(&w->mat[r].vec[c], sm.seed, (uint16_t)((r << 8) + c), &sm.st[warp], sm.buf[warp]);
    }
    __syncthreads();
    FOR_BLOCK_TASKS_REV(j, L + K) { tk::b_kg_expand_s(w, j, &sm); }
    TL_MARK(2);
    grid.sync();

    PH_ENTER(PH_F_ROWS);
    FOR_BLOCK_TASKS(k, K) { tk::b_kg_row(w, k, &sm); }
    TL_MARK(3);
    grid.sync();

    PH_ENTER(PH_F_TR);
    if (b == 0) { tk::b_kg_tr(w, &sm); }
    TL_MARK(4);
    PH_ENTER(PH_END);
}

/**************************************************
 * 이름: sign_kernel
 *
 * 설명: Sign 협력 커널 <<<nb, 128>>>. 시도 m개를 한 반복에서 동시에 계산
 *       P1 ExpandA 56개 + μ·ρ'' 해시 (warp 작업) ‖ sk 풀기 + NTT 23개 (블록 작업) → grid.sync
 *       반복 { L1 y 생성 + NTT (m·L개) → L2 행 계산 (m·K개) → L3 시도마다 블록 하나: c̃ 해시, SampleInBall, NTT(c)
 *              → L4 검사 (m·(L+K)개) → 판정 }  (각 단계 사이 grid.sync)
 *       통과한 시도 중 번호가 가장 빠른 것을 채택하므로 서명은 m 과 무관하게 같음. 채택이면 블록 0 이 서명 패킹
 *       판정 칸은 반복마다 번갈아 쓰는 2칸 (par)
 *
 * 인수: - w: Sign 작업 공간 (sk·msg·mlen 입력, sig·iters 출력)
 *       - tr: 시도별 작업 공간 m개
 *       - m: 동시 시도 수 (1..SG_SPEC_MAX, 1 이면 한 번에 하나씩 차례로 시도)
 **************************************************/
__global__ void __launch_bounds__(TK_TPB) sign_kernel(sgm_ws *w, sg_try *tr, int m) {
    cg::grid_group grid = cg::this_grid();
    __shared__ tk::smem sm;
    const unsigned t = threadIdx.x, b = blockIdx.x, nb = gridDim.x, warp = t >> 5;
    const unsigned gw = b * TK_WPB + warp, nw = nb * TK_WPB, um = (unsigned)m;
    PH_BEGIN(PH_F_SGPREP);
    TL_MARK(0);
    tk::block_init(&sm);

    FOR_WARP_TASKS(i, K * L + 1) {
        if (i < (unsigned)(K * L)) {
            const unsigned r = i / L, c = i % L;
            tk::w_poly_uniform(&w->mat[r].vec[c], w->sk, (uint16_t)((r << 8) + c), &sm.st[warp], sm.buf[warp]);
        } else {
            tk::w_sg_prepare(w, &sm.st[warp]);
        }
    }
    __syncthreads();
    FOR_BLOCK_TASKS_REV(tau, L + 2 * K) { tk::b_sg_unpack_ntt(w, tau, &sm); }
    TL_MARK(1);
    grid.sync();

    unsigned win = 0;
    int round = 0;
    for (;; ++round) {
        const int par = round & 1;
        if (b == 0 && t < um) {                            /* 스레드 t 가 시도 t 의 판정 칸 초기화 */
            tr[t].flag[par] = 0;
            for (int k = 0; k < K; ++k) { tr[t].nh_row[par][k] = 0; }
        }
        PH_ENTER(PH_F_Y);
        tk::b_sg_y_ntt(w, tr, b, nb, um * L, (unsigned)round * um, &sm);
        if (round == 0) { TL_MARK(2); }
        grid.sync();
        PH_ENTER(PH_F_SGROWS);
        FOR_BLOCK_TASKS(j, um * K) { tk::b_sg_row(w, &tr[j / K], j % K, &sm); }
        if (round == 0) { TL_MARK(3); }
        grid.sync();
        PH_ENTER(PH_F_CHAL);
        FOR_BLOCK_TASKS(j, um) { tk::b_sg_challenge(w, &tr[j], &sm); }
        if (round == 0) { TL_MARK(4); }
        grid.sync();
        PH_ENTER(PH_F_CHECK);
        FOR_BLOCK_TASKS(j, um * (L + K)) {                 /* 모든 시도의 z 검사부터. 두 번째 작업부터는 이미 탈락한 시도 생략 */
            sg_try *q = &tr[j % um];
            if (j >= nb && tk::b_sg_failed(q, par, &sm)) { continue; }
            tk::b_sg_check(w, q, j / um, par, &sm);
        }
        if (round == 0) { TL_MARK(5); }
        grid.sync();
        for (win = 0; win < um && !tk::b_sg_accept(&tr[win], par); ++win) { }
        if (win < um) { break; }
    }
    PH_ENTER(PH_F_PACK);
    if (b == 0) {
        tk::b_sg_pack(w, &tr[win], round & 1, &sm);
        if (t == 0) { w->iters = round * m + (int)win + 1; }
    }
    PH_ENTER(PH_END);
}

/**************************************************
 * 이름: verify_kernel
 *
 * 설명: Verify 협력 커널 <<<nb, 128>>>
 *       P0 블록 0 이 bad·result 초기화 → grid.sync
 *       P1 ExpandA 56개 + tr·μ 해시 + 힌트 해독 (warp 작업) ‖ z 풀기·검사 + NTT (L), t1 풀기 + NTT (K),
 *          SampleInBall + NTT(c) (1) (블록 작업) → grid.sync → P2 행 계산 (K개) → grid.sync → P3 블록 0 이 c̃' 비교
 *
 * 인수: - w: Verify 작업 공간 (pk·sig·msg·mlen 입력, result 출력)
 **************************************************/
__global__ void __launch_bounds__(TK_TPB) verify_kernel(vfm_ws *w) {
    cg::grid_group grid = cg::this_grid();
    __shared__ tk::smem sm;
    const unsigned t = threadIdx.x, b = blockIdx.x, nb = gridDim.x, warp = t >> 5;
    const unsigned gw = b * TK_WPB + warp, nw = nb * TK_WPB;
    PH_BEGIN(PH_F_INIT);
    TL_MARK(0);
    tk::block_init(&sm);
    if (b == 0 && t == 0) {
        w->bad = 0;
        w->result = -1;
    }
    TL_MARK(1);
    grid.sync();

    PH_ENTER(PH_F_VFPREP);
    FOR_WARP_TASKS(i, K * L + 2) {
        if (i < (unsigned)(K * L)) {
            const unsigned r = i / L, c = i % L;
            tk::w_poly_uniform(&w->mat[r].vec[c], w->pk, (uint16_t)((r << 8) + c), &sm.st[warp], sm.buf[warp]);
        } else if (i == (unsigned)(K * L)) {
            tk::w_vf_prepare(w, &sm.st[warp], sm.buf[warp]);
        } else {
            tk::w_vf_hint(w);
        }
    }
    __syncthreads();
    FOR_BLOCK_TASKS_REV(j, L + K + 1) {
        if (j < (unsigned)L) { tk::b_vf_z_ntt(w, j, &sm); }
        else if (j < (unsigned)(L + K)) { tk::b_vf_t1_ntt(w, j - L, &sm); }
        else { tk::b_vf_c_ntt(w, &sm); }
    }
    TL_MARK(2);
    grid.sync();

    PH_ENTER(PH_F_VFROWS);
    FOR_BLOCK_TASKS(k, K) { tk::b_vf_row(w, k, &sm); }
    TL_MARK(3);
    grid.sync();

    PH_ENTER(PH_F_VFCMP);
    if (b == 0) { tk::b_vf_final(w, &sm); }
    TL_MARK(4);
    PH_ENTER(PH_END);
}
#ifdef COOP_R128
} // namespace r128
#endif
} // namespace cp
