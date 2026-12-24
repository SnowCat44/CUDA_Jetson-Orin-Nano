/*
 * src/fused/fused.cuh  ---  단일 커널 (협력 커널) ML-DSA-87
 */
#ifndef MLDSA87_FUSED_CUH
#define MLDSA87_FUSED_CUH

#include <cuda_runtime.h>
#include "../common/keygen.cuh"
#include "../common/sign.cuh"
#include "../common/verify.cuh"
#include "../common/phase.cuh"

#define MT_THREADS 256                         /* 블록당 스레드 수 */
#define MT_GROUPS  (MT_THREADS / 128)          /* 블록당 128스레드 묶음 수 = 2 */

/**************************************************
 * 이름: MT_FOR_TASKS
 *
 * 설명: 작업 0..n-1 을 128스레드 묶음에 배분하는 반복문
 *
 * 인수: - n: 작업 수
 *      - task: 작업 번호 변수 이름
 *      - act: 이 묶음의 작업 존재 여부 변수 이름
 **************************************************/
#define MT_FOR_TASKS(n, task, act)                                                       \
    for (unsigned int base_ = blockIdx.x * MT_GROUPS; base_ < (unsigned)(n);             \
         base_ += gridDim.x * MT_GROUPS)                                                 \
        for (unsigned int task = base_ + threadIdx.x / 128, once_ = 1; once_; once_ = 0) \
            for (bool act = task < (unsigned)(n); once_; once_ = 0)

namespace fused {
__global__ void keygen_kernel(kgm_ws *w);

__global__ void sign_kernel(sgm_ws *w);

__global__ void verify_kernel(vfm_ws *w);
} // namespace fused

#endif
