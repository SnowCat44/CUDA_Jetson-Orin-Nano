/*
 * src/coop/seed_shared.cuh  ---  KeyGen 시드 공유 (coop.cu, compare.cu 에서 사용)
 */
#pragma once
#include <cooperative_groups.h>
#include "../tasks/tasks.cuh"
#include "../common/phase.cuh"

/**************************************************
 * 이름: kg_seed_shared
 *
 * 설명: 시드 해시 SHAKE256(seed ‖ K ‖ L) = ρ ‖ ρ' ‖ K 를 블록 0 만 계산해 pk·sk·rhoprime 에 기록
 *       grid.sync 뒤 모든 블록이 ρ 와 ρ' 를 자기 공유메모리로 복사. 반환 뒤 __syncthreads() 불필요
 *
 * 인수: - w: KeyGen 작업 공간 (seed 읽기, pk·sk·rhoprime 쓰기)
 *       - sm: 블록 공유메모리 (seed 의 ρ·ρ' 부분 쓰기)
 *       - grid: 그리드 동기화 객체
 **************************************************/
static __device__ __forceinline__ void kg_seed_shared(kgm_ws *w, tk::smem *sm, cooperative_groups::grid_group &grid) {
    const unsigned t = threadIdx.x;
    if (blockIdx.x == 0) {
        if (t < 32) { tk::w_kg_seed(w, sm); }
        __syncthreads();
        if (t < SEEDBYTES) {
            w->pk[t] = sm->seed[t];
            w->sk[t] = sm->seed[t];
            w->sk[SEEDBYTES + t] = sm->seed[SEEDBYTES + CRHBYTES + t];
        }
        if (t < CRHBYTES) { w->rhoprime[t] = sm->seed[SEEDBYTES + t]; }
    }
    TL_MARK(1);
    grid.sync();
    if (t < SEEDBYTES) { sm->seed[t] = __ldcg(&w->pk[t]); }
    if (t < CRHBYTES) { sm->seed[SEEDBYTES + t] = __ldcg(&w->rhoprime[t]); }
    __syncthreads();
}
