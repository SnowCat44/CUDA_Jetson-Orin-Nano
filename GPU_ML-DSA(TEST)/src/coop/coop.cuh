/*
 * src/coop/coop.cuh  ---  협력 커널 1개 (CDP 없음)
 *
 * 호스트가 연산마다 cudaLaunchCooperativeKernel 로 커널 1개만 실행 (<<<nb, 128>>>)
 * 단계 사이는 grid.sync(), Sign 기각 반복은 커널 안 반복문
 * 작업 함수 (src/tasks): SHAKE 는 warp 단위 25-lane, NTT 계열은 블록 128스레드 협력
 * 한 단계 안에서 warp 작업 (SHAKE) 은 전체 warp 에, 블록 작업 (NTT) 은 뒤쪽 블록부터 배분
 * Sign 은 시도 m개를 동시에 계산하고 통과한 것 중 번호가 가장 빠른 시도를 채택 (서명은 m 과 무관)
 * 모든 블록이 동시에 GPU 에 올라가 있어야 하므로 nb 는 동시 상주 가능 수 이하
 *
 * 같은 커널이 두 벌 (src/tasks/variant.cuh 참고)
 *   cp::*_kernel       : 레지스터 제한 없음. 빠르지만 블록 수 상한이 낮음
 *   cp::r128::*_kernel : 레지스터 128개 제한. 약간 느리지만 블록 수 상한이 2배
 */
#pragma once
#include <cuda_runtime.h>
#include "../tasks/tasks.cuh"

namespace cp {
__global__ void keygen_kernel(kgm_ws *w);

__global__ void sign_kernel(sgm_ws *w, sg_try *tr, int m);

__global__ void verify_kernel(vfm_ws *w);

namespace r128 {
__global__ void keygen_kernel(kgm_ws *w);

__global__ void sign_kernel(sgm_ws *w, sg_try *tr, int m);

__global__ void verify_kernel(vfm_ws *w);
} // namespace r128
} // namespace cp
