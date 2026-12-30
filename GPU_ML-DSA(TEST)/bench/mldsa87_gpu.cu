/* ML-DSA-87 GPU benchmark: 구현 3개 (CDP / fused = Single Kernel / coop = 협력 커널 + 25-lane SHAKE) 의 KeyGen / Sign / Verify 커널 평균
 * PHASE_TIMING 빌드 (make phase) 에서는 구현·연산마다 단계별 시간 표도 출력 */
#include "../src/parallel/parent.cuh"
#include "../src/fused/fused.cuh"
#include "../src/coop/coop.cuh"
#include "../src/coop/compare.cuh"
#include "../tests/verify_cases.h"
#include "../tests/vectors.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <vector>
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
static sg_try *d_try;                                      /* coop Sign: 시도별 작업 공간 SG_SPEC_MAX개 */
static int g_spec = 6;                                     /* coop Sign: 동시 시도 수 */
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

/* 협력 커널 실행 (블록 nb 개 × threads). a 는 커널 인수 */
template <class... A>
static void coop_launch(void (*kernel)(A...), int nb, int threads, A... a) {
    void *args[] = { (void *)&a... };
    CK(cudaLaunchCooperativeKernel((void *)kernel, dim3(nb), dim3(threads), args, 0, s0));
}

/* 구현 im 으로 연산 op 실행 */
static void run(int im, int op) {
    if (im == IM_CDP) {
        if (op == OP_KG)      { cdp::keygen_parent<<<1, 1, 0, s0>>>(d_kg); }
        else if (op == OP_SG) { cdp::sign_parent<<<1, 1, 0, s0>>>(d_sg); }
        else                  { cdp::verify_parent<<<1, 1, 0, s0>>>(d_vf); }
    } else if (im == IM_FUSED) {
        if (op == OP_KG)      { coop_launch(fused::keygen_kernel, g_nbf[op], MT_THREADS, d_kg); }
        else if (op == OP_SG) { coop_launch(fused::sign_kernel, g_nbf[op], MT_THREADS, d_sg); }
        else                  { coop_launch(fused::verify_kernel, g_nbf[op], MT_THREADS, d_vf); }
    } else {
        const bool r = g_r128[op];
        if (op == OP_KG)      { coop_launch(r ? cp::r128::keygen_kernel : cp::keygen_kernel, g_nb[op], TK_TPB, d_kg); }
        else if (op == OP_SG) { coop_launch(r ? cp::r128::sign_kernel : cp::sign_kernel, g_nb[op], TK_TPB, d_sg, d_try, g_spec); }
        else                  { coop_launch(r ? cp::r128::verify_kernel : cp::verify_kernel, g_nb[op], TK_TPB, d_vf); }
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

#ifdef PHASE_TIMING
/* 단계 누적값 초기화 */
static void ph_reset(void) {
    static unsigned long long zero[PH_N];
    CK(cudaMemcpyToSymbol(g_ph, zero, sizeof zero));
}

#endif

#define WARMUP 50                                          /* 측정 전 예열 횟수 (평균과 단계 표에서 제외) */

/* 측정 결과 */
struct stat_t {
    double avg, p95;                                       /* 커널 시간 평균, 95% 지점 (us) */
    double tries, rounds;                                  /* Sign: 채택된 시도 번호 평균, 커널 안 반복 횟수 평균 */
    int bad;                                               /* 정답 불일치 수 */
};

/* 구현 im, 연산 op 를 n 회 측정 (예열 제외). spec 은 한 반복에서 계산하는 시도 수 (coop Sign 외에는 1) */
static stat_t measure(int im, int op, const vec_set *v, int n) {
    uint8_t seed[SEEDBYTES], msg[VC_MLEN];
    const int spec = im == IM_COOP && op == OP_SG ? g_spec : 1;
    std::vector<double> us;
    stat_t s = {};
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    set_key(op, v);
    vec_seed(0, seed);
    for (int i = -WARMUP; i < n; i++) {
#ifdef PHASE_TIMING
        if (i == 0) { ph_reset(); }
#endif
        const int r = (i + WARMUP) % v->nmsg;
        vc_message(msg, r);
        upload(op, seed, msg, VC_MLEN, vec_sig(v, 0, r));
        CK(cudaEventRecord(e0, s0));
        run(im, op);
        CK(cudaEventRecord(e1, s0));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        const int ok = output_ok(op, v, r);
        if (i < 0) { continue; }                           /* 예열 */
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        us.push_back(ms * 1000.0);
        s.avg += ms * 1000.0 / n;
        s.bad += !ok;
        if (op == OP_SG) {
            int it = 0;
            CK(cudaMemcpy(&it, &d_sg->iters, sizeof(int), cudaMemcpyDeviceToHost));
            s.tries += (double)it / n;
            s.rounds += (double)((it + spec - 1) / spec) / n;
        }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    std::sort(us.begin(), us.end());
    s.p95 = us[(size_t)(0.95 * (n - 1))];
    return s;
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

/* 동시 시도 수 변환 (1..SG_SPEC_MAX) */
static bool parse_spec(const char *s, int *a) {
    char tail;
    int x;
    if (sscanf(s, "%d%c", &x, &tail) != 1 || x < 1 || x > SG_SPEC_MAX) { return false; }
    *a = x;
    return true;
}

/* SM 하나에 동시에 올라가는 최대 블록 수 (레지스터·공유메모리·warp 수로 결정) */
template <class... A>
static int max_blocks_per_sm(void (*kernel)(A...), int threads) {
    int n = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, 0));
    return n;
}

/* coop 의 연산 op 에 블록 nb 개 요청. 제한 없는 빌드로 충분하면 그것을, 넘으면 레지스터 제한 빌드 선택. 상한을 넘으면 줄임 */
static void set_coop_blocks(int op, int nb, int sm) {
    const int cap = sm * (op == OP_KG ? max_blocks_per_sm(cp::keygen_kernel, TK_TPB)
                        : op == OP_SG ? max_blocks_per_sm(cp::sign_kernel, TK_TPB)
                                      : max_blocks_per_sm(cp::verify_kernel, TK_TPB));
    const int cap_r = sm * (op == OP_KG ? max_blocks_per_sm(cp::r128::keygen_kernel, TK_TPB)
                          : op == OP_SG ? max_blocks_per_sm(cp::r128::sign_kernel, TK_TPB)
                                        : max_blocks_per_sm(cp::r128::verify_kernel, TK_TPB));
    g_r128[op] = nb > cap && cap_r > cap;
    const int lim = g_r128[op] ? cap_r : cap;
    if (nb > lim) { printf("coop %s: 블록 %d개 → 상한 %d개로 줄임\n", OP_NAME[op], nb, lim); }
    g_nb[op] = nb > lim ? lim : nb;
}

/* coop Sign 을 블록 수 × 동시 시도 수 조합마다 n 회 측정해 표로 출력. 정답 불일치 수 반환 */
static int sweep_sign(const vec_set *v, int n, int sm) {
    static const int NBS[] = { 16, 24, 32 }, SPECS[] = { 1, 2, 3, 4, 5, 6, 8 };
    int bad = 0;
    printf("\ncoop Sign 커널 시간 (us), n = %d\n", n);
    printf("%8s %8s %10s %10s %10s %10s\n", "nb", "spec", "avg", "p95", "rounds", "tries");
    for (int nb : NBS) {
        set_coop_blocks(OP_SG, nb, sm);
        for (int sp : SPECS) {
            g_spec = sp;
            const stat_t s = measure(IM_COOP, OP_SG, v, n);
            printf("%8d %8d %10.1f %10.1f %10.2f %10.2f\n", g_nb[OP_SG], sp, s.avg, s.p95, s.rounds, s.tries);
            fflush(stdout);
            bad += s.bad;
        }
    }
    return bad;
}

/* KeyGen 네 방식을 한 번씩 돌아가며 n 회 측정 (회마다 시작 순서 변경). 정답 불일치 수 반환
 * diff 는 같은 회차의 기준과의 차이 평균, +- 는 그 95% 신뢰구간 */
static int compare_keygen(const vec_set *v, int n, int sm) {
    typedef void (*kg_fn)(kgm_ws *);
    enum { NV = 4 };
    static const char *NAME[NV] = { "current", "share_seed", "late_ntt", "both" };
    static const kg_fn FREE[NV] = { cp::keygen_kernel, cp::kg_share_kernel, cp::kg_late_kernel, cp::kg_both_kernel };
    static const kg_fn LIM[NV] = { cp::r128::keygen_kernel, cp::r128::kg_share_kernel, cp::r128::kg_late_kernel, cp::r128::kg_both_kernel };
    uint8_t seed[SEEDBYTES];
    cudaEvent_t e0, e1;
    int bad = 0;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    vec_seed(0, seed);
    printf("\nKeyGen 방식 비교 (us), 방식마다 n = %d\n", n);
    printf("  current: 지금 방식   share_seed: 시드를 블록 0 이 계산해 공유\n  late_ntt: NTT(s1) 을 grid.sync 뒤로   both: 둘 다\n");
    printf("%6s %-12s %10s %10s %10s %10s %8s\n", "nb", "variant", "avg", "median", "p95", "diff", "+-");
    for (int nb : { 32, 16 }) {
        const kg_fn *f = nb > sm * max_blocks_per_sm(FREE[0], TK_TPB) ? LIM : FREE;
        bool fit = true;
        for (int k = 0; k < NV; k++) { fit = fit && nb <= sm * max_blocks_per_sm(f[k], TK_TPB); }
        if (!fit) { printf("%6d 블록을 동시에 올릴 수 없어 건너뜀\n", nb); continue; }
        std::vector<double> us[NV];
        for (int i = -WARMUP; i < n; i++) {
            for (int q = 0; q < NV; q++) {
                const int k = (q + i + WARMUP) % NV;
                CK(cudaMemset(d_kg, 0, sizeof(kgm_ws)));   /* 앞 방식의 결과가 남아 정답으로 보이는 일 방지 */
                upload(OP_KG, seed, nullptr, 0, nullptr);
                CK(cudaEventRecord(e0, s0));
                coop_launch(f[k], nb, TK_TPB, d_kg);
                CK(cudaEventRecord(e1, s0));
                CK(cudaEventSynchronize(e1));
                CK(cudaGetLastError());
                const int ok = output_ok(OP_KG, v, 0);
                if (i < 0) { continue; }
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us[k].push_back(ms * 1000.0);
                bad += !ok;
            }
        }
        for (int k = 0; k < NV; k++) {
            double avg = 0, d = 0, d2 = 0;
            for (int i = 0; i < n; i++) {
                const double x = us[k][i] - us[0][i];
                avg += us[k][i] / n; d += x / n; d2 += x * x / n;
            }
            const double var = d2 - d * d;
            std::vector<double> s = us[k];
            std::sort(s.begin(), s.end());
            printf("%6d %-12s %10.1f %10.1f %10.1f %+10.1f %8.1f\n", nb, NAME[k], avg, s[n / 2], s[(size_t)(0.95 * (n - 1))], d,
                   1.96 * sqrt((var > 0 ? var : 0) / n));
        }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return bad;
}

int main(int argc, char **argv) {
    int n[NOP] = { 200, 1000, 1000 };
    bool use[NIM] = { true, true, true }, sweep = false;
    int kgcmp = 0;
    if (argc < 3 || strcmp(argv[1], "bench")) {
        fprintf(stderr, "사용: %s bench <벡터파일> [--multi=KG,SG,VF] [--nb=KG,SG,VF 또는 공통값 (coop 블록수)] [--nbf=KG,SG,VF (fused 블록수)] [--impl=cdp,fused,coop] [--spec=동시 시도 수] [--sweep] [--kgcmp=횟수]\n", argv[0]);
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
        if (!strncmp(argv[i], "--spec=", 7) && parse_spec(argv[i] + 7, &g_spec)) { continue; }
        if (!strcmp(argv[i], "--sweep")) { sweep = true; continue; }
        if (!strncmp(argv[i], "--kgcmp=", 8) && (kgcmp = atoi(argv[i] + 8)) > 1) { continue; }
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
        for (int op = 0; op < NOP; op++) {
            if (g_nbf[op] > cap_f[op]) { g_nbf[op] = cap_f[op]; }
            if (use[IM_COOP]) { set_coop_blocks(op, g_nb[op], sm); }
        }
        if (use[IM_COOP] && !sweep && !kgcmp) {
            printf("coop 빌드:");
            for (int op = 0; op < NOP; op++) { printf("  %s %d블록 (%s)", OP_NAME[op], g_nb[op], g_r128[op] ? "레지스터 제한" : "제한 없음"); }
            printf("  Sign 동시 시도 %d개\n", g_spec);
        }
    }

    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaMalloc(&d_kg, sizeof(kgm_ws))); CK(cudaMalloc(&d_sg, sizeof(sgm_ws))); CK(cudaMalloc(&d_vf, sizeof(vfm_ws)));
    CK(cudaMalloc(&d_try, SG_SPEC_MAX * sizeof(sg_try))); CK(cudaMemset(d_try, 0, SG_SPEC_MAX * sizeof(sg_try)));
    CK(cudaMemset(d_kg, 0, sizeof(kgm_ws))); CK(cudaMemset(d_sg, 0, sizeof(sgm_ws))); CK(cudaMemset(d_vf, 0, sizeof(vfm_ws)));

    if (kgcmp) {
        if (!use[IM_COOP]) { return 1; }
        const int bad = compare_keygen(&v, kgcmp, prop.multiProcessorCount);
        if (bad) { printf("error: 정답 벡터와 불일치 총 %d건 (위 시간 신뢰 불가)\n", bad); }
        return bad ? 1 : 0;
    }
    if (sweep) {
        if (!use[IM_COOP]) { return 1; }
        const int bad = sweep_sign(&v, n[OP_SG], prop.multiProcessorCount);
        if (bad) { printf("error: 정답 벡터와 불일치 총 %d건 (위 시간 신뢰 불가)\n", bad); }
        return bad ? 1 : 0;
    }

    stat_t res[NIM][NOP];
    int total_bad = 0;
    for (int im = 0; im < NIM; im++) {
        if (!use[im]) { continue; }
        for (int op = 0; op < NOP; op++) {
            res[im][op] = measure(im, op, &v, n[op]);
            const int bad = res[im][op].bad;
#ifdef PHASE_TIMING
            {
                char nm[48];
                if (im == IM_COOP) { snprintf(nm, sizeof nm, op == OP_SG ? "coop(nb=%d,spec=%d)" : "coop(nb=%d)", g_nb[op], g_spec); }
                else if (im == IM_FUSED) { snprintf(nm, sizeof nm, "fused(nb=%d)", g_nbf[op]); }
                else { snprintf(nm, sizeof nm, "cdp"); }
                ph_print(nm, op, n[op], res[im][op].avg);
            }
#endif
            if (bad) { printf("error: %s %s 정답 벡터와 불일치 %d건\n", IM_NAME[im], OP_NAME[op], bad); }
            total_bad += bad;
        }
    }

    printf("\nML-DSA-87 GPU 커널 평균 (us), n = %d / %d / %d\n", n[0], n[1], n[2]);
    printf("%-16s %10s %10s %10s %10s %10s %10s\n", "impl", "KeyGen", "Sign", "Verify", "Sign p95", "tries", "rounds");
    for (int im = 0; im < NIM; im++) {
        if (!use[im]) { continue; }
        char name[32];
        if (im == IM_COOP) { snprintf(name, sizeof name, "coop(%d,%d,%d)", g_nb[0], g_nb[1], g_nb[2]); }
        else if (im == IM_FUSED) { snprintf(name, sizeof name, "fused(%d,%d,%d)", g_nbf[0], g_nbf[1], g_nbf[2]); }
        else { snprintf(name, sizeof name, "%s", IM_NAME[im]); }
        printf("%-16s %10.1f %10.1f %10.1f %10.1f %10.2f %10.2f\n", name, res[im][OP_KG].avg, res[im][OP_SG].avg, res[im][OP_VF].avg,
               res[im][OP_SG].p95, res[im][OP_SG].tries, res[im][OP_SG].rounds);
    }
    if (total_bad) { printf("error: 정답 벡터와 불일치 총 %d건 (위 시간 신뢰 불가)\n", total_bad); }
    return total_bad ? 1 : 0;
}
