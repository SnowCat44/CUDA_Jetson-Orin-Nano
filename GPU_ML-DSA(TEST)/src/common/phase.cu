#include "phase.cuh"

#ifdef PHASE_TIMING
__device__ unsigned long long g_ph[PH_N];          /* 단계별 누적 시간 (ns) */
__device__ unsigned long long g_ph_last;           /* 직전 기록 시각 */
__device__ int g_ph_prev;                          /* 진행 중인 단계 */

/**************************************************
 * 이름: ph_now
 *
 * 설명: GPU 전역 시계 (%globaltimer, ns) 읽기
 *
 * 인수: 없음
 *
 * 현재 시각 (ns) 을 반환
 **************************************************/
__device__ static unsigned long long ph_now(void) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/**************************************************
 * 이름: ph_begin
 *
 * 설명: 측정 시작. 지금을 직전 기록 시각으로, slot 을 진행 중인 단계로 설정 (블록 0 스레드 0 만)
 *       커널 사이에서도 보이도록 원자 연산으로 읽고 씀
 *
 * 인수: - slot: 시작하는 단계 번호
 **************************************************/
__device__ void ph_begin(int slot) {
    if (blockIdx.x || threadIdx.x) { return; }
    atomicExch(&g_ph_last, ph_now());
    atomicExch(&g_ph_prev, slot);
}

/**************************************************
 * 이름: ph_enter
 *
 * 설명: 단계 전환. 진행 중이던 단계에 (지금 − 직전 기록 시각) 을 더하고 slot 을 새 단계로 설정
 *       (블록 0 스레드 0 만)
 *
 * 인수: - slot: 새로 시작하는 단계 번호 (PH_END 면 측정 종료)
 **************************************************/
__device__ void ph_enter(int slot) {
    if (blockIdx.x || threadIdx.x) { return; }
    const unsigned long long t = ph_now();
    const unsigned long long last = atomicExch(&g_ph_last, t);
    const int prev = atomicExch(&g_ph_prev, slot);
    atomicAdd(&g_ph[prev], t - last);
}

__device__ unsigned long long g_tl[TL_S][TL_B];    /* 블록별 시각 (ns) */

/**************************************************
 * 이름: tl_mark
 *
 * 설명: 블록의 모든 스레드가 도착한 시각을 칸 s 에 기록. 블록 전체가 함께 호출
 *
 * 인수: - s: 칸 번호 0..TL_S−1
 **************************************************/
__device__ void tl_mark(int s) {
    __syncthreads();
    if (threadIdx.x == 0) { g_tl[s][blockIdx.x] = ph_now(); }
}
#endif
