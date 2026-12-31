/*
 * src/coop/proof.cuh  ---  블록 수 실험용 커널 (make proof 에서만 실행)
 *
 * 모든 블록에 같은 양의 일을 시키고 블록 수만 바꿈
 *   계산 장치에 빈자리가 있으면 블록을 늘려도 시간이 그대로, 꽉 차 있으면 블록 수에 비례해 증가
 */
#pragma once
#include <cuda_runtime.h>
#include "../tasks/tasks.cuh"

/* 블록 하나가 한 번에 하는 일 */
enum { PF_ROW = 0,                             /* Sign: A·y → INTT → HighBits → w1Encode (다항식 1개) */
       PF_CHECK,                               /* Sign: c·s2 → INTT → r0 검사 → c·t0 → INTT → 검사 → MakeHint (다항식 1개) */
       PF_EXPS,                                /* KeyGen: ExpandS 해시 1개 (warp 1개) */
       PF_EXPA,                                /* ExpandA 해시 4개 (warp 4개) */
       PF_N };

namespace cp {
__global__ void proof_scale_kernel(const sgm_ws *w, sg_try *tr, int kind, int reps, int *smid);

namespace r128 {
__global__ void proof_scale_kernel(const sgm_ws *w, sg_try *tr, int kind, int reps, int *smid);
} // namespace r128
} // namespace cp
