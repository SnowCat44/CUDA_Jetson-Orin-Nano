#include <cooperative_groups.h>
#include "proof.cuh"

namespace cg = cooperative_groups;

namespace cp {
#ifdef COOP_R128
namespace r128 {
#endif

/**************************************************
 * 이름: proof_scale_kernel
 *
 * 설명: 모든 블록이 종류 kind 의 일을 reps 번 반복. 블록마다 출력 위치가 달라 서로 간섭 없음 (블록 수 최대 64)
 *       reps = 0 이면 준비만 수행 (실행 비용 측정용)
 *
 * 인수: - w: Sign 작업 공간 (서명을 한 번 끝낸 상태)
 *       - tr: 시도별 작업 공간 SG_SPEC_MAX개 (서명을 한 번 끝낸 상태)
 *       - kind: 일의 종류 (PF_*)
 *       - reps: 반복 횟수
 *       - smid: 블록이 올라간 SM 번호 (블록마다 1칸)
 **************************************************/
__global__ void __launch_bounds__(TK_TPB) proof_scale_kernel(const sgm_ws *w, sg_try *tr, int kind, int reps, int *smid) {
    cg::grid_group grid = cg::this_grid();
    __shared__ tk::smem sm;
    const unsigned t = threadIdx.x, b = blockIdx.x, warp = t >> 5;
    if (t == 0) {
        int id;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
        smid[b] = id;
    }
    tk::block_init(&sm);
    grid.sync();
    for (int r = 0; r < reps; ++r) {
        if (kind == PF_ROW) {
            tk::b_sg_row(w, &tr[b / K], b % K, &sm);
        } else if (kind == PF_CHECK) {
            tk::b_sg_check(w, &tr[b / K], L + b % K, 0, &sm);
        } else if (kind == PF_EXPS) {
            if (warp == 0) { tk::w_poly_eta(&tr[b / L % SG_SPEC_MAX].z.vec[b % L], w->rhoprime, (uint16_t)b, &sm.st[0], sm.buf[0]); }
        } else {
            const unsigned i = b * TK_WPB + warp;             /* 최대 128개: 시도 8개 × (y, yhat, z) 21개 */
            sg_try *q = &tr[i / (3 * L) % SG_SPEC_MAX];
            const unsigned c = i % (3 * L);
            poly *p = c < L ? &q->y.vec[c] : c < 2 * L ? &q->yhat.vec[c - L] : &q->z.vec[c - 2 * L];
            tk::w_poly_uniform(p, w->sk, (uint16_t)i, &sm.st[warp], sm.buf[warp]);
        }
        __syncthreads();
    }
}

#ifdef COOP_R128
} // namespace r128
#endif
} // namespace cp
