/*
 * bench/mldsa87_gpu.cu  ---  기준 (병렬화 전) 과 현재 커널을 같은 입력으로 실행해 정답 비교 + 시간 비교
 *
 * 사용: mldsa87_gpu <vectors.bin> [예열 횟수 = 3]
 * 구현 2개
 *   base : src/base 의 <<<1, 1>>> 커널 (병렬화 전 기준)
 *   main : src/main 의 커널 (현재 작업 중인 병렬화 버전)
 * 연산 (KeyGen / Sign / Verify) 마다
 *   1. 예열: 첫 입력으로 커널을 몇 번 실행 (시간·정답 비교에서 제외)
 *      → 커널 코드 적재, local memory 확보, GPU 클럭 상승 같은 첫 실행 비용을 측정에서 뺌
 *   2. 측정: 정답 벡터 수만큼 실행하며 커널 시간 (CUDA event) 합산, 결과를 정답과 비교
 * 출력: 구현별 커널 평균 (µs), 불일치 건수, base 대비 속도 향상 배수
 */
#include "../src/main/mldsa.cuh"
#include "../src/base/base.cuh"
#include "../tests/vectors.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

/* main 커널의 블록당 스레드 수: ExpandA 원소 K·L = 56 개를 스레드 하나씩, warp (32) 단위로 올림 → 64 */
#define THREADS (((K * L) + 31) / 32 * 32)

enum { OP_KG = 0, OP_SG, OP_VF, NOP };
enum { IM_BASE = 0, IM_MAIN, NIM };
static const char *OP_NAME[NOP] = { "KeyGen", "Sign", "Verify" };
static const char *IM_NAME[NIM] = { "base <<<1,1>>>", "main <<<1,64>>>" };

/**************************************************
 * 이름: CK
 *
 * 설명: CUDA API 호출 결과 확인. 실패하면 위치와 오류 메시지를 출력하고 종료
 *
 * 인수: - call: CUDA API 호출
 **************************************************/
#define CK(call)                                                                      \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

/* GPU 메모리 (두 구현이 같이 사용) */
static uint8_t *d_seed, *d_pk, *d_sk, *d_sig, *d_msg;
static size_t *d_siglen;
static int *d_ret;
static kg_ws *d_kg;                     /* main 커널 작업 공간 (KeyGen / Sign / Verify) */
static sg_ws *d_sg;
static vf_ws *d_vf;
static cudaEvent_t g_e0, g_e1;          /* 커널 시작·끝 시각 */

/**************************************************
 * 이름: set_key
 *
 * 설명: 연산에 필요한 키를 GPU 로 복사 (Sign: 비밀키 0, Verify: 공개키 0, KeyGen: 없음)
 *
 * 인수: - op: 연산 번호
 *       - v: 정답 벡터
 **************************************************/
static void set_key(int op, const vec_set *v) {
    if (op == OP_SG) { CK(cudaMemcpy(d_sk, vec_sk(v, 0), VEC_SKB, cudaMemcpyHostToDevice)); }
    if (op == OP_VF) { CK(cudaMemcpy(d_pk, vec_pk(v, 0), VEC_PKB, cudaMemcpyHostToDevice)); }
}

/**************************************************
 * 이름: upload
 *
 * 설명: i 번째 입력을 GPU 로 복사 (KeyGen: 시드 i / Sign: 메시지 i / Verify: 메시지 i + 정답 서명 i)
 *
 * 인수: - op: 연산 번호
 *       - v: 정답 벡터
 *       - i: 입력 번호
 **************************************************/
static void upload(int op, const vec_set *v, int i) {
    uint8_t buf[32];
    if (op == OP_KG) {
        vec_seed(i, buf);
        CK(cudaMemcpy(d_seed, buf, 32, cudaMemcpyHostToDevice));
    } else {
        vec_message(i, buf);
        CK(cudaMemcpy(d_msg, buf, VEC_MLEN, cudaMemcpyHostToDevice));
        if (op == OP_VF) { CK(cudaMemcpy(d_sig, vec_sig(v, i), VEC_SIGB, cudaMemcpyHostToDevice)); }
    }
}

/**************************************************
 * 이름: launch
 *
 * 설명: 구현 im 의 연산 op 커널 실행 (base: <<<1, 1>>>, main: <<<1, THREADS>>>)
 *       Sign·Verify 는 문맥 문자열 없음 (ctx = nullptr, ctxlen = 0)
 *
 * 인수: - im: 구현 번호
 *       - op: 연산 번호
 **************************************************/
static void launch(int im, int op) {
    if (im == IM_BASE) {
        if (op == OP_KG)      { keygen_base_kernel<<<1, 1>>>(d_seed, d_pk, d_sk); }
        else if (op == OP_SG) { sign_base_kernel<<<1, 1>>>(d_sig, d_siglen, d_msg, VEC_MLEN, nullptr, 0, d_sk, d_ret); }
        else                  { verify_base_kernel<<<1, 1>>>(d_sig, VEC_SIGB, d_msg, VEC_MLEN, nullptr, 0, d_pk, d_ret); }
    } else {
        if (op == OP_KG)      { keygen_kernel<<<1, THREADS>>>(d_seed, d_pk, d_sk, d_kg); }
        else if (op == OP_SG) { sign_kernel<<<1, THREADS>>>(d_sig, d_siglen, d_msg, VEC_MLEN, nullptr, 0, d_sk, d_sg, d_ret); }
        else                  { verify_kernel<<<1, THREADS>>>(d_sig, VEC_SIGB, d_msg, VEC_MLEN, nullptr, 0, d_pk, d_vf, d_ret); }
    }
}

/**************************************************
 * 이름: result_ok
 *
 * 설명: 커널 결과를 CPU 로 가져와 i 번째 정답과 비교
 *       KeyGen: pk·sk / Sign: 반환값 0 + 서명 / Verify: 반환값 0 (정답 서명이므로 유효해야 함)
 *
 * 인수: - op: 연산 번호
 *       - v: 정답 벡터
 *       - i: 입력 번호
 *
 * 정답과 같으면 1, 다르면 0 을 반환
 **************************************************/
static int result_ok(int op, const vec_set *v, int i) {
    static uint8_t pk[VEC_PKB], sk[VEC_SKB], sig[VEC_SIGB];
    int ret = -1;
    if (op == OP_KG) {
        CK(cudaMemcpy(pk, d_pk, VEC_PKB, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sk, d_sk, VEC_SKB, cudaMemcpyDeviceToHost));
        return !memcmp(pk, vec_pk(v, i), VEC_PKB) && !memcmp(sk, vec_sk(v, i), VEC_SKB);
    }
    CK(cudaMemcpy(&ret, d_ret, sizeof(int), cudaMemcpyDeviceToHost));
    if (op == OP_SG) {
        CK(cudaMemcpy(sig, d_sig, VEC_SIGB, cudaMemcpyDeviceToHost));
        return ret == 0 && !memcmp(sig, vec_sig(v, i), VEC_SIGB);
    }
    return ret == 0;
}

/**************************************************
 * 이름: measure
 *
 * 설명: 구현 im 의 연산 op 를 예열 후 정답 벡터 전부에 대해 실행
 *       예열: 입력 0 으로 warmup 회 실행 (시간·정답 비교 제외)
 *       측정: 입력마다 커널 앞뒤로 event 기록 → 커널 완료 대기 → 오류 확인 → 시간 합산 → 정답 비교
 *
 * 인수: - im: 구현 번호
 *       - op: 연산 번호
 *       - v: 정답 벡터
 *       - warmup: 예열 횟수
 *       - bad: 출력 불일치 건수
 *
 * 커널 평균 시간 (µs) 을 반환
 **************************************************/
static double measure(int im, int op, const vec_set *v, int warmup, int *bad) {
    const int n = (op == OP_KG) ? v->nseed : v->nmsg;
    double us = 0;
    *bad = 0;
    set_key(op, v);

    /* 1. 예열 */
    upload(op, v, 0);
    for (int w = 0; w < warmup; w++) { launch(im, op); }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());

    /* 2. 측정 */
    for (int i = 0; i < n; i++) {
        float ms = 0;
        upload(op, v, i);
        CK(cudaEventRecord(g_e0));
        launch(im, op);
        CK(cudaEventRecord(g_e1));
        CK(cudaEventSynchronize(g_e1));     /* 커널 완료 대기 */
        CK(cudaGetLastError());             /* 커널 실행 중 오류 확인 */
        CK(cudaEventElapsedTime(&ms, g_e0, g_e1));
        us += ms * 1000.0;
        *bad += !result_ok(op, v, i);
    }
    return us / n;
}

int main(int argc, char **argv) {
    vec_set v;
    if (argc < 2 || vec_read(argv[1], &v)) {
        fprintf(stderr, "사용: %s <vectors.bin> [예열 횟수]\n", argv[0]);
        return 1;
    }
    const int warmup = argc > 2 ? atoi(argv[2]) : 3;

    /* ---- GPU 메모리 할당 ---- */
    CK(cudaMalloc(&d_seed, 32));
    CK(cudaMalloc(&d_pk, VEC_PKB));
    CK(cudaMalloc(&d_sk, VEC_SKB));
    CK(cudaMalloc(&d_sig, VEC_SIGB));
    CK(cudaMalloc(&d_msg, VEC_MLEN));
    CK(cudaMalloc(&d_siglen, sizeof(size_t)));
    CK(cudaMalloc(&d_ret, sizeof(int)));
    CK(cudaMalloc(&d_kg, sizeof(kg_ws)));
    CK(cudaMalloc(&d_sg, sizeof(sg_ws)));
    CK(cudaMalloc(&d_vf, sizeof(vf_ws)));
    CK(cudaEventCreate(&g_e0));
    CK(cudaEventCreate(&g_e1));

    /* ---- 측정: 연산마다 base → main 순서 ---- */
    double us[NIM][NOP];
    int bad[NIM][NOP], total_bad = 0;
    for (int op = 0; op < NOP; op++) {
        for (int im = 0; im < NIM; im++) {
            us[im][op] = measure(im, op, &v, warmup, &bad[im][op]);
            total_bad += bad[im][op];
        }
    }

    /* ---- 출력 ---- */
    printf("ML-DSA-87 GPU 커널 평균 (us)  KeyGen %d건, Sign·Verify %d건, 예열 %d회\n", v.nseed, v.nmsg, warmup);
    printf("%-18s %12s %12s %12s\n", "", OP_NAME[0], OP_NAME[1], OP_NAME[2]);
    for (int im = 0; im < NIM; im++) {
        printf("%-18s %12.1f %12.1f %12.1f\n", IM_NAME[im], us[im][0], us[im][1], us[im][2]);
    }
    printf("%-18s %11.2fx %11.2fx %11.2fx\n", "속도 향상 (base/main)",
           us[IM_BASE][0] / us[IM_MAIN][0], us[IM_BASE][1] / us[IM_MAIN][1], us[IM_BASE][2] / us[IM_MAIN][2]);
    for (int im = 0; im < NIM; im++) {
        for (int op = 0; op < NOP; op++) {
            if (bad[im][op]) { printf("error: %s %s 정답과 불일치 %d건\n", IM_NAME[im], OP_NAME[op], bad[im][op]); }
        }
    }
    return total_bad != 0;
}
