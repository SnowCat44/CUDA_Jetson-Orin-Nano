/*
 * src/coop/compare.cuh  ---  KeyGen 비교 실험용 커널 (make kgcmp 에서만 실행)
 *
 * 기준은 cp::keygen_kernel (시드는 블록마다 중복 계산, s1 은 만든 블록이 바로 NTT)
 *   kg_share_kernel : 시드 해시를 블록 0 만 계산하고 전역메모리로 공유
 *   kg_late_kernel  : NTT(s1) 을 grid.sync 뒤의 별도 구간에서 계산
 *   kg_both_kernel  : 위 두 가지를 모두 적용
 */
#pragma once
#include <cuda_runtime.h>
#include "../tasks/tasks.cuh"

namespace cp {
__global__ void kg_share_kernel(kgm_ws *w);
__global__ void kg_late_kernel(kgm_ws *w);
__global__ void kg_both_kernel(kgm_ws *w);

namespace r128 {
__global__ void kg_share_kernel(kgm_ws *w);
__global__ void kg_late_kernel(kgm_ws *w);
__global__ void kg_both_kernel(kgm_ws *w);
} // namespace r128
} // namespace cp
