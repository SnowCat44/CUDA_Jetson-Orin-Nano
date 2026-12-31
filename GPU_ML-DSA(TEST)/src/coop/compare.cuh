/*
 * src/coop/compare.cuh  ---  KeyGen 비교 실험용 커널 (make kgcmp 에서만 실행)
 *
 * 기준은 cp::keygen_kernel (시드는 블록 0 이 계산해 공유, s1 은 만든 블록이 바로 NTT)
 *   kg_dup_kernel  : 시드를 블록마다 중복 계산 (이전 방식)
 *   kg_late_kernel : NTT(s1) 을 grid.sync 뒤의 별도 구간에서 계산
 */
#pragma once
#include <cuda_runtime.h>
#include "../tasks/tasks.cuh"

namespace cp {
__global__ void kg_dup_kernel(kgm_ws *w);
__global__ void kg_late_kernel(kgm_ws *w);

namespace r128 {
__global__ void kg_dup_kernel(kgm_ws *w);
__global__ void kg_late_kernel(kgm_ws *w);
} // namespace r128
} // namespace cp
