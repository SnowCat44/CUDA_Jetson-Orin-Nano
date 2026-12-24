/* ML-DSA-87 GPU benchmark: 구현 3개 (CDP / fused = Single Kernel / coop = 협력 커널 + 25-lane SHAKE) 의 KeyGen / Sign / Verify 커널 평균
 * PHASE_TIMING 빌드 (make phase) 에서는 구현·연산마다 단계별 시간 표도 출력 */
#include "../src/parallel/parent.cuh"
#include "../src/fused/fused.cuh"
#include "../src/coop/coop.cuh"
#include "../tests/verify_cases.h"
#include "../tests/vectors.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

#define PKB  PQCLEAN_MLDSA87_CLEAN_CRYPTO_PUBLICKEYBYTES
#define SKB  PQCLEAN_MLDSA87_CLEAN_CRYPTO_SECRETKEYBYTES
#define SIGB PQCLEAN_MLDSA87_CLEAN_CRYPTO_BYTES

enum { OP_KG = 0, OP_SG, OP_VF, NOP };
enum { IM_CDP = 0, IM_FUSED, IM_COOP, NIM };
static const char *IM_NAME[NIM] = { "cdp", "fused", "coop" };
static const char *OP_NAME[NOP] = { "KeyGen", "Sign", "Verify" };

/* GPU 스트림과 작업 공간 (세 구현 공통) */
static cudaStream_t s0;
static kgm_ws *d_kg;
static sgm_ws *d_sg;
static vfm_ws *d_vf;
static int g_nb[NOP] = { 32, 16, 32 };                     /* coop 블록 수 (KeyGen, Sign, Verify) */
static bool g_r128[NOP];                                   /* coop: true = 레지스터 128개 제한 빌드 사용 */
static int g_nbf[NOP] = { 4, 8, 8 };                       /* fused 블록 수 (KeyGen, Sign, Verify) */

/* 키 설정 (Sign: sk, Verify: pk) */
static void set_key(int op, const vec_set *v) {
    if (op == OP_SG) { CK(cudaMemcpy(d_sg->sk, vec_sk(v, 0), SKB, cudaMemcpyHostToDevice)); }
    if (op == OP_VF) { CK(cudaMemcpy(d_vf->pk, vec_pk(v, 0), PKB, cudaMemcpyHostToDevice)); }
}

/* 입력 업로드 (KeyGen: 시드 / Sign: 메시지 / Verify: 서명 + 메시지) */
static void upload(int op, const uint8_t *seed, const uint8_t *msg, int mlen, const uint8_t *sig) {
    if (op == OP_KG) {
        CK(cudaMemcpy(d_kg->seed, seed, SEEDBYTES, cudaMemcpyHostToDevice));
    } else if (op == OP_SG) {
        CK(cudaMemcpy(d_sg->msg, msg, (size_t)mlen, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(&d_sg->mlen, &mlen, sizeof(int), cudaMemcpyHostToDevice));
    } else {
        CK(cudaMemcpy(d_vf->sig, sig, SIGB, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vf->msg, msg, (size_t)mlen, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(&d_vf->mlen, &mlen, sizeof(int), cudaMemcpyHostToDevice));
    }
}

/* 협력 커널 실행 (블록 nb 개 × threads) */
template <class W>
static void coop_launch(void (*kernel)(W *), W *w, int nb, int threads) {
    void *args[] = { (void *)&w };
    CK(cudaLaunchCooperativeKernel((void *)kernel, dim3(nb), dim3(threads), args, 0, s0));
}

/* 구현 im 으로 연산 op 실행 */
static void run(int im, int op) {
    if (im == IM_CDP) {
        if (op == OP_KG)      { cdp::keygen_parent<<<1, 1, 0, s0>>>(d_kg); }
        else if (op == OP_SG) { cdp::sign_parent<<<1, 1, 0, s0>>>(d_sg); }
        else                  { cdp::verify_parent<<<1, 1, 0, s0>>>(d_vf); }
    } else if (im == IM_FUSED) {
        if (op == OP_KG)      { coop_launch(fused::keygen_kernel, d_kg, g_nbf[op], MT_THREADS); }
        else if (op == OP_SG) { coop_launch(fused::sign_kernel, d_sg, g_nbf[op], MT_THREADS); }
        else                  { coop_launch(fused::verify_kernel, d_vf, g_nbf[op], MT_THREADS); }
    } else {
        const bool r = g_r128[op];
        if (op == OP_KG)      { coop_launch(r ? cp::r128::keygen_kernel : cp::keygen_kernel, d_kg, g_nb[op], TK_TPB); }
        else if (op == OP_SG) { coop_launch(r ? cp::r128::sign_kernel : cp::sign_kernel, d_sg, g_nb[op], TK_TPB); }
        else                  { coop_launch(r ? cp::r128::verify_kernel : cp::verify_kernel, d_vf, g_nb[op], TK_TPB); }
    }
}

/* 자식 커널 오류 확인 (커널 완료 후 호출, coop 은 항상 0) */
static void check_child_error(int op) {
    int error = 0;
    const int *p = op == OP_KG ? &d_kg->cdp_error : op == OP_SG ? &d_sg->cdp_error : &d_vf->cdp_error;
    CK(cudaMemcpy(&error, p, sizeof(error), cudaMemcpyDeviceToHost));
    CK(static_cast<cudaError_t>(error));
}

/* 결과 다운로드 후 정답 벡터와 비교 (KeyGen: pk + sk / Sign: 서명 / Verify: 통과 여부) */
static int output_ok(int op, const vec_set *v, int r) {
    static uint8_t pk[PKB], sk[SKB], sig[SIGB];
    int res = -1;
    check_child_error(op);
    if (op == OP_KG) {
        CK(cudaMemcpy(pk, d_kg->pk, PKB, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sk, d_kg->sk, SKB, cudaMemcpyDeviceToHost));
        return !memcmp(pk, vec_pk(v, 0), PKB) && !memcmp(sk, vec_sk(v, 0), SKB);
    }
    if (op == OP_SG) {
        CK(cudaMemcpy(sig, d_sg->sig, SIGB, cudaMemcpyDeviceToHost));
        return !memcmp(sig, vec_sig(v, 0, r), SIGB);
    }
    CK(cudaMemcpy(&res, &d_vf->result, sizeof(int), cudaMemcpyDeviceToHost));
    return res == 0;
}

/* 구현 im, 연산 op 를 n 회 측정 (워밍업 5회 제외). 커널 평균 µs 반환, 정답 불일치 수는 *bad, Sign 평균 반복 횟수는 *iters */
static double measure(int im, int op, const vec_set *v, int n, int *bad, double *iters) {
    uint8_t seed[SEEDBYTES], msg[VC_MLEN];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double sum = 0;
    long long it_sum = 0;
    *bad = 0;
    set_key(op, v);
    vec_seed(0, seed);
    for (int i = -5; i < n; i++) {
        const int r = (i + 5) % v->nmsg;
        vc_message(msg, r);
        upload(op, seed, msg, VC_MLEN, vec_sig(v, 0, r));
        CK(cudaEventRecord(e0, s0));
        run(im, op);
        CK(cudaEventRecord(e1, s0));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        const int ok = output_ok(op, v, r);
        if (i < 0) { continue; }                           /* 워밍업 */
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        sum += ms * 1000.0;
        *bad += !ok;
        if (op == OP_SG) {
            int it = 0;
            CK(cudaMemcpy(&it, &d_sg->iters, sizeof(int), cudaMemcpyDeviceToHost));
            it_sum += it;
        }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    *iters = (double)it_sum / n;
    return sum / n;
}

#ifdef PHASE_TIMING
/* 단계 이름 (src/common/phase.cuh 의 ph_slot 순서) */
static const char *PH_NAME[PH_N] = {
    "(end)",
    "parent (부모 커널)", "kg_seed", "expand_a", "expand_s", "kg_pack_secrets", "kg_ntt", "kg_rows", "kg_tr",
    "sg_hash_prepare", "sg_unpack", "sign_attempt", "expand_y", "ntt_vector", "sg_rows", "sg_hash_challenge",
    "challenge", "sg_checks", "sign_decide", "sg_pack",
    "vf_hash_prepare", "vf_unpack", "vf_ntt", "vf_rows", "vf_hash_compare",
    "초기화", "시드 확장", "확장 (ExpandA·ExpandS 등)", "NTT", "행 계산 (A·s1, INTT, t1·t0)", "tr = H(pk)",
    "준비 (ExpandA, μ·ρ'' 등)", "sk 풀기 + NTT", "y 생성 + NTT", "행 계산 (A·y, w1)", "c~ 해시 + SampleInBall + NTT(c)",
    "검사 (z, w0, 힌트) + 판정", "서명 패킹",
    "준비 (ExpandA, tr·μ, NTT 등)", "행 계산 (A·z − c·t1, w1')", "c~' 해시·비교" };

/* 단계 누적값 초기화 */
static void ph_reset(void) {
    static unsigned long long zero[PH_N];
    CK(cudaMemcpyToSymbol(g_ph, zero, sizeof zero));
}

/* 단계별 1회당 평균 (µs) 출력. 커널 평균과의 차이 = 첫 기록 전 (실행 지연 등) + 마지막 기록 후 */
static void ph_print(const char *impl, int op, int n, double kernel_us) {
    unsigned long long ph[PH_N];
    CK(cudaMemcpyFromSymbol(ph, g_ph, sizeof ph));
    double sum = 0;
    printf("\n[%s %s] 단계별 1회당 평균 (us)\n", impl, OP_NAME[op]);
    for (int i = 1; i < PH_N; i++) {
        if (!ph[i]) { continue; }
        const double us = ph[i] / 1000.0 / n;
        sum += us;
        printf("  %-40s %9.1f\n", PH_NAME[i], us);
    }
    printf("  %-40s %9.1f  (커널 평균 %.1f, 차이 %.1f = 첫 기록 전·마지막 기록 후)\n", "단계 합", sum, kernel_us, kernel_us - sum);
}
#endif

/* "a,b,c" 형식의 양의 정수 3개 변환 */
static bool parse3(const char *s, int *a) {
    char tail;
    return sscanf(s, "%d,%d,%d%c", &a[0], &a[1], &a[2], &tail) == 3 && a[0] > 0 && a[1] > 0 && a[2] > 0;
}

/* 블록 수 인자 변환: "a,b,c" (연산별) 또는 "a" (세 연산 공통) */
static bool parse_nb(const char *s, int *a) {
    char tail;
    int x;
    if (sscanf(s, "%d%c", &x, &tail) == 1 && x > 0) { a[0] = a[1] = a[2] = x; return true; }
    return parse3(s, a);
}

/* SM 하나에 동시에 올라가는 최대 블록 수 (레지스터·공유메모리·warp 수로 결정) */
template <class W>
static int max_blocks_per_sm(void (*kernel)(W *), int threads) {
    int n = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, 0));
    return n;
}

int main(int argc, char **argv) {
    int n[NOP] = { 200, 1000, 1000 };
    bool use[NIM] = { true, true, true };
    if (argc < 3 || strcmp(argv[1], "bench")) {
        fprintf(stderr, "사용: %s bench <벡터파일> [--multi=KG,SG,VF] [--nb=KG,SG,VF 또는 공통값 (coop 블록수)] [--nbf=KG,SG,VF (fused 블록수)] [--impl=cdp,fused,coop]\n", argv[0]);
        return 2;
    }
    for (int i = 3; i < argc; i++) {
        if (!strncmp(argv[i], "--multi=", 8) && parse3(argv[i] + 8, n)) { continue; }
        if (!strncmp(argv[i], "--nb=", 5) && parse_nb(argv[i] + 5, g_nb)) { continue; }
        if (!strncmp(argv[i], "--nbf=", 6) && parse3(argv[i] + 6, g_nbf)) { continue; }
        if (!strncmp(argv[i], "--impl=", 7)) {
            for (int m = 0; m < NIM; m++) { use[m] = strstr(argv[i] + 7, IM_NAME[m]) != nullptr; }
            continue;
        }
        fprintf(stderr, "알 수 없는 옵션: %s\n", argv[i]);
        return 2;
    }
    vec_set v;
    if (vec_read(argv[2], &v) || v.mlen != VC_MLEN) { fprintf(stderr, "벡터 파일을 읽을 수 없음: %s\n", argv[2]); return 1; }

    /* 협력 실행 지원 여부와 동시 상주 가능한 최대 블록 수 (넘으면 최대값으로 줄임) */
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    if ((use[IM_FUSED] || use[IM_COOP]) && !prop.cooperativeLaunch) {
        fprintf(stderr, "협력 실행(cooperative launch) 미지원 → fused, coop 제외\n");
        use[IM_FUSED] = use[IM_COOP] = false;
    }
    {
        const int sm = prop.multiProcessorCount;
        const int cap_f[NOP] = { sm * max_blocks_per_sm(fused::keygen_kernel, MT_THREADS),
                                 sm * max_blocks_per_sm(fused::sign_kernel, MT_THREADS),
                                 sm * max_blocks_per_sm(fused::verify_kernel, MT_THREADS) };
        const int cap[NOP] = { sm * max_blocks_per_sm(cp::keygen_kernel, TK_TPB),
                               sm * max_blocks_per_sm(cp::sign_kernel, TK_TPB),
                               sm * max_blocks_per_sm(cp::verify_kernel, TK_TPB) };
        const int cap_r[NOP] = { sm * max_blocks_per_sm(cp::r128::keygen_kernel, TK_TPB),
                                 sm * max_blocks_per_sm(cp::r128::sign_kernel, TK_TPB),
                                 sm * max_blocks_per_sm(cp::r128::verify_kernel, TK_TPB) };
        for (int op = 0; op < NOP; op++) {
            if (g_nbf[op] > cap_f[op]) { g_nbf[op] = cap_f[op]; }
            /* coop: 제한 없는 빌드로 충분하면 그것을, 블록 수가 상한을 넘으면 레지스터 제한 빌드 사용 */
            g_r128[op] = g_nb[op] > cap[op] && cap_r[op] > cap[op];
            const int lim = g_r128[op] ? cap_r[op] : cap[op];
            if (g_nb[op] > lim) {
                if (use[IM_COOP]) { printf("coop %s: 블록 %d개 → 상한 %d개로 줄임\n", OP_NAME[op], g_nb[op], lim); }
                g_nb[op] = lim;
            }
        }
        if (use[IM_COOP]) {
            printf("coop 빌드:");
            for (int op = 0; op < NOP; op++) { printf("  %s %d블록 (%s)", OP_NAME[op], g_nb[op], g_r128[op] ? "레지스터 제한" : "제한 없음"); }
            printf("\n");
        }
    }

    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaMalloc(&d_kg, sizeof(kgm_ws))); CK(cudaMalloc(&d_sg, sizeof(sgm_ws))); CK(cudaMalloc(&d_vf, sizeof(vfm_ws)));
    CK(cudaMemset(d_kg, 0, sizeof(kgm_ws))); CK(cudaMemset(d_sg, 0, sizeof(sgm_ws))); CK(cudaMemset(d_vf, 0, sizeof(vfm_ws)));

    double res[NIM][NOP + 1];                              /* 구현별 KeyGen, Sign, Verify, Sign 반복 */
    int total_bad = 0;
    for (int im = 0; im < NIM; im++) {
        if (!use[im]) { continue; }
        for (int op = 0; op < NOP; op++) {
            int bad;
            double it;
#ifdef PHASE_TIMING
            ph_reset();
#endif
            res[im][op] = measure(im, op, &v, n[op], &bad, &it);
#ifdef PHASE_TIMING
            {
                /* 단계 누적에는 워밍업 5회도 들어 있으므로 n + 5 로 나눔 */
                char nm[32];
                if (im == IM_COOP) { snprintf(nm, sizeof nm, "coop(nb=%d)", g_nb[op]); }
                else if (im == IM_FUSED) { snprintf(nm, sizeof nm, "fused(nb=%d)", g_nbf[op]); }
                else { snprintf(nm, sizeof nm, "cdp"); }
                ph_print(nm, op, n[op] + 5, res[im][op]);
            }
#endif
            if (op == OP_SG) { res[im][NOP] = it; }
            if (bad) { printf("error: %s %s 정답 벡터와 불일치 %d건\n", IM_NAME[im], OP_NAME[op], bad); }
            total_bad += bad;
        }
    }

    printf("\nML-DSA-87 GPU 커널 평균 (us), n = %d / %d / %d\n", n[0], n[1], n[2]);
    printf("%-16s %10s %10s %10s %10s\n", "impl", "KeyGen", "Sign", "Verify", "Sign 반복");
    for (int im = 0; im < NIM; im++) {
        if (!use[im]) { continue; }
        char name[32];
        if (im == IM_COOP) { snprintf(name, sizeof name, "coop(%d,%d,%d)", g_nb[0], g_nb[1], g_nb[2]); }
        else if (im == IM_FUSED) { snprintf(name, sizeof name, "fused(%d,%d,%d)", g_nbf[0], g_nbf[1], g_nbf[2]); }
        else { snprintf(name, sizeof name, "%s", IM_NAME[im]); }
        printf("%-16s %10.1f %10.1f %10.1f %10.2f\n", name, res[im][0], res[im][1], res[im][2], res[im][3]);
    }
    if (total_bad) { printf("error: 정답 벡터와 불일치 총 %d건 (위 시간 신뢰 불가)\n", total_bad); }
    return total_bad ? 1 : 0;
}
