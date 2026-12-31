/*
 * src/common/phase.cuh  ---  단계별 시간 측정 (PHASE_TIMING 빌드 전용, make phase)
 *
 * 단계 = 커널 안 %globaltimer 기록 지점 사이 구간
 *   CDP           : 자식 커널 시작 ~ 다음 자식 커널 시작 (커널 사이 간격 포함)
 *   fused / coop  : grid.sync 다음 지점 ~ 다음 단계 시작 (가장 느린 블록을 기다리는 시간 포함)
 * 블록 0 스레드 0 만 기록. 같은 단계가 여러 번 나오면 (Sign 반복, ntt_vector 등) 누적
 * PHASE_TIMING 이 없으면 PH_BEGIN / PH_ENTER 는 빈 문장 (기본 bench 속도에 영향 없음)
 */
#ifndef MLDSA87_PHASE_CUH
#define MLDSA87_PHASE_CUH

/* 단계 번호 (이름은 bench 의 PH_NAME 과 같은 순서) */
enum ph_slot {
    PH_END = 0,                                                       /* 버림 칸 (마지막 기록) */
    /* CDP: 부모·자식 커널 */
    PH_PARENT, PH_KG_SEED, PH_EXPAND_A, PH_EXPAND_S, PH_KG_PACK, PH_KG_NTT, PH_KG_ROWS, PH_KG_TR,
    PH_SG_HASHPREP, PH_SG_UNPACK, PH_SG_ATTEMPT, PH_EXPAND_Y, PH_NTT_VEC, PH_SG_ROWS, PH_SG_HASHCH,
    PH_CHALLENGE, PH_SG_CHECKS, PH_SG_DECIDE, PH_SG_PACK,
    PH_VF_HASHPREP, PH_VF_UNPACK, PH_VF_NTT, PH_VF_ROWS, PH_VF_HASHCMP,
    /* fused / coop 공통 단계 */
    PH_F_INIT, PH_F_SEED, PH_F_EXPAND, PH_F_NTT, PH_F_ROWS, PH_F_TR,
    PH_F_SGPREP, PH_F_UNPACK, PH_F_Y, PH_F_SGROWS, PH_F_CHAL, PH_F_CHECK, PH_F_PACK,
    PH_F_VFPREP, PH_F_VFROWS, PH_F_VFCMP,
    PH_N
};

/* 블록별 시각 기록: 칸 0 = 커널 시작, 칸 s = s번째 구간의 일을 끝낸 시각 (Sign 반복은 첫 번째만) */
#define TL_S 8
#define TL_B 64

#ifdef PHASE_TIMING
extern __device__ unsigned long long g_ph[PH_N];
__device__ void ph_begin(int slot);
__device__ void ph_enter(int slot);
extern __device__ unsigned long long g_tl[TL_S][TL_B];
__device__ void tl_mark(int s);
#define PH_BEGIN(slot) ph_begin(slot)
#define PH_ENTER(slot) ph_enter(slot)
#define TL_MARK(s) tl_mark(s)
#else
#define PH_BEGIN(slot) ((void)0)
#define PH_ENTER(slot) ((void)0)
#define TL_MARK(s) ((void)0)
#endif

#endif
