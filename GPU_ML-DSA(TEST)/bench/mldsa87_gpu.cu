/* ML-DSA-87 GPU benchmark: 구현 3개 (CDP / fused = Single Kernel / coop = 협력 커널 + 25-lane SHAKE) 의 KeyGen / Sign / Verify 커널 평균
 * PHASE_TIMING 빌드 (make phase) 에서는 구현·연산마다 단계별 시간 표도 출력 */
#include "../src/parallel/parent.cuh"
#include "../src/fused/fused.cuh"
#include "../src/coop/coop.cuh"
#include "../src/coop/compare.cuh"
#include "../src/coop/proof.cuh"
#include "../src/common/phase.cuh"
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

/* KeyGen 세 방식을 한 번씩 돌아가며 n 회 측정 (회마다 시작 순서 변경). 정답 불일치 수 반환
 * diff 는 같은 회차의 기준과의 차이 평균, +- 는 그 95% 신뢰구간 */
static int compare_keygen(const vec_set *v, int n, int sm) {
    typedef void (*kg_fn)(kgm_ws *);
    enum { NV = 3 };
    static const char *NAME[NV] = { "current", "dup_seed", "late_ntt" };
    static const kg_fn FREE[NV] = { cp::keygen_kernel, cp::kg_dup_kernel, cp::kg_late_kernel };
    static const kg_fn LIM[NV] = { cp::r128::keygen_kernel, cp::r128::kg_dup_kernel, cp::r128::kg_late_kernel };
    uint8_t seed[SEEDBYTES];
    cudaEvent_t e0, e1;
    int bad = 0;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    vec_seed(0, seed);
    printf("\nKeyGen 방식 비교 (us), 방식마다 n = %d\n", n);
    printf("  current: 시드를 블록 0 이 계산해 공유\n  dup_seed: 시드를 블록마다 중복 계산 (이전 방식)   late_ntt: NTT(s1) 을 grid.sync 뒤로\n");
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

/* coop 의 연산 op 를 빌드 (lim: 레지스터 제한) 와 블록 수를 지정해 실행 */
static void coop_run(int op, bool lim, int nb) {
    if (op == OP_KG)      { coop_launch(lim ? cp::r128::keygen_kernel : cp::keygen_kernel, nb, TK_TPB, d_kg); }
    else if (op == OP_SG) { coop_launch(lim ? cp::r128::sign_kernel : cp::sign_kernel, nb, TK_TPB, d_sg, d_try, g_spec); }
    else                  { coop_launch(lim ? cp::r128::verify_kernel : cp::verify_kernel, nb, TK_TPB, d_vf); }
}

/* 평균과 95% 신뢰구간 (+-) */
static void mean_ci(const std::vector<double> &x, double *m, double *ci) {
    double s = 0, s2 = 0;
    const double n = (double)x.size();
    for (double v : x) { s += v / n; }
    for (double v : x) { s2 += (v - s) * (v - s); }
    *m = s;
    *ci = n > 1 ? 1.96 * sqrt(s2 / (n - 1) / n) : 0;
}

/* r 번째 메시지로 입력 준비 */
static void proof_input(int op, const vec_set *v, int r) {
    uint8_t seed[SEEDBYTES], msg[VC_MLEN];
    vec_seed(0, seed);
    vc_message(msg, r);
    upload(op, seed, msg, VC_MLEN, vec_sig(v, 0, r));
}

/* 키 k, 메시지 r 로 Sign 한 번 실행. 커널 시간 (us) 반환, 서명이 정답과 다르면 *bad 증가 */
static double sign_once(const vec_set *v, int k, int r, bool lim, int nb, int tries, cudaEvent_t e0, cudaEvent_t e1, int *bad, int *rounds) {
    static uint8_t sig[SIGB];
    uint8_t msg[VC_MLEN];
    int it = 0;
    float ms = 0;
    vc_message(msg, r);
    CK(cudaMemcpy(d_sg->sk, vec_sk(v, k), SKB, cudaMemcpyHostToDevice));
    upload(OP_SG, nullptr, msg, VC_MLEN, nullptr);
    g_spec = tries;
    CK(cudaEventRecord(e0, s0));
    coop_run(OP_SG, lim, nb);
    CK(cudaEventRecord(e1, s0));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    CK(cudaMemcpy(sig, d_sg->sig, SIGB, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&it, &d_sg->iters, sizeof(int), cudaMemcpyDeviceToHost));
    *bad += memcmp(sig, vec_sig(v, k, r), SIGB) != 0;
    *rounds = (it + tries - 1) / tries;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1000.0;
}

/* Sign 설정 비교. 설정마다 키 전부 × 메시지 전부를 laps 바퀴 측정. 정답 불일치 수 반환
 *   연속: 한 설정으로 한 바퀴를 모두 돈 뒤 다음 설정 (바퀴마다 설정 순서를 뒤집음)
 *   번갈아: 메시지마다 모든 설정을 한 번씩 (메시지마다 시작 설정을 바꿈) */
static int sign_config(const vec_set *v, int laps) {
    enum { NC = 10 };
    static const int TRIES[NC / 2] = { 4, 5, 6, 7, 8 };
    const int nin = v->nkey * v->nmsg, base = 2;              /* 기준: 16블록, 시도 6개 */
    std::vector<double> seq[NC], alt[NC], lap[NC], rnd[NC];
    int bad = 0, rounds = 0;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto once = [&](int c, int x) {
        const bool lim = c >= NC / 2;
        return sign_once(v, x / v->nmsg, x % v->nmsg, lim, lim ? 32 : 16, TRIES[c % (NC / 2)], e0, e1, &bad, &rounds);
    };
    for (int l = 0; l < laps; l++) {
        for (int q = 0; q < NC; q++) {
            const int c = l % 2 ? NC - 1 - q : q;
            for (int i = 0; i < WARMUP; i++) { once(c, i % nin); }
            double s = 0;
            for (int x = 0; x < nin; x++) {
                const double us = once(c, x);
                seq[c].push_back(us);
                rnd[c].push_back(rounds);
                s += us / nin;
            }
            lap[c].push_back(s);
        }
        for (int x = 0; x < nin; x++) {
            for (int q = 0; q < NC; q++) {
                const int c = (q + x + l) % NC;
                alt[c].push_back(once(c, x));
            }
        }
    }
    printf("\ncoop Sign 설정 비교 (us), 키 %d개 x 메시지 %d개 x %d바퀴\n", v->nkey, v->nmsg, laps);
    printf("  16블록 = 레지스터 제한 없음, 32블록 = 레지스터 제한\n");
    printf("  seq: 같은 설정만 연속 실행   alt: 설정을 번갈아 실행\n");
    printf("  diff: 같은 입력에서 16블록 try 6 과의 차이 (+- 는 95%% 신뢰구간)   laps: 연속 실행의 바퀴별 평균\n");
    printf("%4s %4s %7s %9s %16s %9s %16s %9s   %s\n", "nb", "try", "rounds", "seq", "diff", "alt", "diff", "seq p95", "laps");
    for (int c = 0; c < NC; c++) {
        double ms, ma, mr, ci, d1, c1, d2, c2;
        std::vector<double> a, b, s = seq[c];
        for (size_t i = 0; i < seq[c].size(); i++) { a.push_back(seq[c][i] - seq[base][i]); b.push_back(alt[c][i] - alt[base][i]); }
        mean_ci(seq[c], &ms, &ci); mean_ci(alt[c], &ma, &ci); mean_ci(rnd[c], &mr, &ci);
        mean_ci(a, &d1, &c1); mean_ci(b, &d2, &c2);
        std::sort(s.begin(), s.end());
        printf("%4d %4d %7.2f %9.1f %+9.1f +-%4.1f %9.1f %+9.1f +-%4.1f %9.1f  ", c >= NC / 2 ? 32 : 16, TRIES[c % (NC / 2)], mr, ms, d1, c1, ma, d2, c2,
               s[(size_t)(0.95 * (s.size() - 1))]);
        for (double x : lap[c]) { printf(" %.1f", x); }
        printf("\n");
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return bad;
}

#ifndef PHASE_TIMING
/* 실험 1: 전체 시간. 레지스터만 바꾼 효과와 블록만 바꾼 효과를 나눠 측정 (세 설정을 번갈아 실행) */
static int proof_total(const vec_set *v, int n) {
    enum { NS = 3 };
    static const bool LIM[NS] = { false, true, true };
    static const int NBS[NS] = { 16, 16, 32 };
    int bad = 0;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    printf("\n[실험 1] 전체 시간 (us), n = %d, Sign 동시 시도 %d개\n", n, g_spec);
    printf("  A = 16블록 제한 없음   B = 16블록 레지스터 제한   C = 32블록 레지스터 제한\n");
    printf("  B-A = 레지스터만 바꾼 효과   C-B = 블록만 바꾼 효과   (+- 는 95%% 신뢰구간)\n");
    printf("%-8s %8s %8s %8s %16s %16s %16s\n", "op", "A", "B", "C", "B-A", "C-B", "C-A");
    for (int op = 0; op < NOP; op++) {
        std::vector<double> us[NS], d1, d2, d3;
        set_key(op, v);
        for (int i = -WARMUP; i < n; i++) {
            double cur[NS];
            const int r = (i + WARMUP) % v->nmsg;
            for (int q = 0; q < NS; q++) {
                const int k = (q + i + WARMUP) % NS;
                proof_input(op, v, r);
                CK(cudaEventRecord(e0, s0));
                coop_run(op, LIM[k], NBS[k]);
                CK(cudaEventRecord(e1, s0));
                CK(cudaEventSynchronize(e1));
                CK(cudaGetLastError());
                bad += !output_ok(op, v, r);
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                cur[k] = ms * 1000.0;
            }
            if (i < 0) { continue; }
            for (int k = 0; k < NS; k++) { us[k].push_back(cur[k]); }
            d1.push_back(cur[1] - cur[0]); d2.push_back(cur[2] - cur[1]); d3.push_back(cur[2] - cur[0]);
        }
        double m[NS], c, a1, c1, a2, c2, a3, c3;
        for (int k = 0; k < NS; k++) { mean_ci(us[k], &m[k], &c); }
        mean_ci(d1, &a1, &c1); mean_ci(d2, &a2, &c2); mean_ci(d3, &a3, &c3);
        printf("%-8s %8.1f %8.1f %8.1f %+9.1f +-%4.1f %+9.1f +-%4.1f %+9.1f +-%4.1f\n", OP_NAME[op], m[0], m[1], m[2], a1, c1, a2, c2, a3, c3);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return bad;
}

/* 실험 2: 블록마다 같은 양의 일을 시키고 블록 수만 늘림. (반복 REPS 회 시간 - 반복 0 회 시간) / REPS */
static void proof_scale(const vec_set *v, int n, int sm) {
    enum { NN = 4, REPS = 20 };
    static const int NBS[NN] = { 8, 16, 24, 32 };
    static const char *KIND[PF_N] = { "Sign A*y->w1", "Sign c*s2->Hint", "ExpandS x1", "ExpandA x4" };
    static const int WARPS[PF_N] = { 4, 4, 1, 4 };
    int *d_id, id[NN][TL_B];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaMalloc(&d_id, TL_B * sizeof(int)));
    /* 작업 공간 8칸을 실제 값으로 채움 */
    const int spec = g_spec;
    set_key(OP_SG, v); proof_input(OP_SG, v, 0);
    g_spec = SG_SPEC_MAX; coop_run(OP_SG, false, 16); CK(cudaStreamSynchronize(s0)); g_spec = spec;
    printf("\n[실험 2] 블록마다 같은 일을 1번 하는 시간 (us), 레지스터 제한 빌드, n = %d\n", n);
    printf("  32/16 이 1.0 에 가까우면 16블록에서 빈자리가 있음, 2.0 에 가까우면 16블록에서 이미 꽉 참\n");
    printf("%-18s %6s %8s %8s %8s %8s %8s %8s\n", "work", "warps", "nb=8", "nb=16", "nb=24", "nb=32", "16/8", "32/16");
    for (int kind = 0; kind < PF_N; kind++) {
        double t[NN];
        std::vector<double> d[NN];
        for (int i = -10; i < n; i++) {
            for (int q = 0; q < NN; q++) {
                const int k = (q + i + 12) % NN;
                double us[2];
                for (int h = 0; h < 2; h++) {
                    CK(cudaEventRecord(e0, s0));
                    coop_launch(cp::r128::proof_scale_kernel, NBS[k], TK_TPB, (const sgm_ws *)d_sg, d_try, kind, h ? (int)REPS : 0, d_id);
                    CK(cudaEventRecord(e1, s0));
                    CK(cudaEventSynchronize(e1));
                    CK(cudaGetLastError());
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    us[h] = ms * 1000.0;
                }
                if (i >= 0) { d[k].push_back((us[1] - us[0]) / REPS); }
                if (i == n - 1 && kind == 0) { CK(cudaMemcpy(id[k], d_id, NBS[k] * sizeof(int), cudaMemcpyDeviceToHost)); }
            }
        }
        double ci;
        for (int k = 0; k < NN; k++) { mean_ci(d[k], &t[k], &ci); }
        printf("%-18s %6d %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f\n", KIND[kind], WARPS[kind], t[0], t[1], t[2], t[3], t[1] / t[0], t[3] / t[1]);
    }
    printf("  SM 하나에 올라간 블록 수 (SM %d개):", sm);
    for (int k = 0; k < NN; k++) {
        std::vector<int> c(256, 0);
        for (int b = 0; b < NBS[k]; b++) { c[id[k][b] & 255]++; }
        int used = 0, lo = 1 << 30, hi = 0;
        for (int x : c) { if (x) { used++; lo = x < lo ? x : lo; hi = x > hi ? x : hi; } }
        printf("  nb=%d: SM %d개에 %d~%d블록", NBS[k], used, lo, hi);
    }
    printf("\n");
    cudaFree(d_id);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}
#else
/* 실험 3·4: 구간별 시간과 가장 늦게 끝난 블록. 구간 시간 = 앞 구간의 마지막 블록이 끝난 때 ~ 이 구간의 마지막 블록이 끝난 때 */
static int proof_timeline(const vec_set *v, int n, int sm) {
    static const char *STAGE[NOP][TL_S] = {
        { "", "H(seed)", "ExpandA + ExpandS->NTT", "A*s1 -> t1,t0", "H(pk)" },
        { "", "ExpandA + H + NTT(sk)", "ExpandMask -> NTT(y)", "A*y -> w1Encode", "H(mu,w1) -> NTT(c)", "check (z,r0,ct0,hint)" },
        { "", "init", "ExpandA + H + NTT", "A*z-c*t1 -> w1'", "H(mu,w1') compare" } };
    static const int NBS[NOP][4] = { { 16, 28, 29, 32 }, { 16, 32, 0, 0 }, { 16, 30, 31, 32 } };
    static unsigned long long tl[TL_S][TL_B];
    int bad = 0;
    printf("\n[실험 3·4] 구간별 시간과 가장 늦은 블록 (모두 레지스터 제한 빌드, n = %d, Sign 은 첫 번째 반복)\n", n);
    printf("  time: 구간 시간 (us)   last: 가장 자주 마지막으로 끝난 블록 번호 (그 비율)\n");
    printf("  2nd: 마지막 블록과 두 번째로 늦은 블록의 차이 (us)   busy: 구간 시간 중 블록이 일한 비율의 평균\n");
    for (int op = 0; op < NOP; op++) {
        set_key(op, v);
        for (int q = 0; q < 4 && NBS[op][q]; q++) {
            const int nb = NBS[op][q];
            const int per = max_blocks_per_sm(cp::r128::keygen_kernel, TK_TPB);
            if (nb > sm * per) { continue; }
            std::vector<double> dur[TL_S], gap[TL_S], busy[TL_S];
            std::vector<int> cnt[TL_S];
            for (auto &c : cnt) { c.assign(TL_B, 0); }
            for (int i = -WARMUP; i < n; i++) {
                const int r = (i + WARMUP) % v->nmsg;
                proof_input(op, v, r);
                coop_run(op, true, nb);
                CK(cudaStreamSynchronize(s0));
                CK(cudaGetLastError());
                bad += !output_ok(op, v, r);
                if (i < 0) { continue; }
                CK(cudaMemcpyFromSymbol(tl, g_tl, sizeof tl));
                unsigned long long from = tl[0][0];
                for (int b = 1; b < nb; b++) { from = tl[0][b] < from ? tl[0][b] : from; }
                for (int s = 1; s < TL_S && STAGE[op][s]; s++) {
                    int last = 0;
                    unsigned long long second = 0;
                    double w = 0;
                    for (int b = 1; b < nb; b++) { if (tl[s][b] > tl[s][last]) { last = b; } }
                    const unsigned long long end = tl[s][last];
                    for (int b = 0; b < nb; b++) {
                        if (b != last && tl[s][b] > second) { second = tl[s][b]; }
                        w += end > from && tl[s][b] > from ? (double)(tl[s][b] - from) / (double)(end - from) / nb : 0;
                    }
                    dur[s].push_back((double)(end - from) / 1000.0);
                    gap[s].push_back((double)(end - second) / 1000.0);
                    busy[s].push_back(w);
                    cnt[s][last]++;
                    from = end;
                }
            }
            printf("\n  %s %d블록\n    %-26s %9s %7s %14s %8s %7s\n", OP_NAME[op], nb, "stage", "time", "+-", "last", "2nd", "busy");
            for (int s = 1; s < TL_S && STAGE[op][s]; s++) {
                double m, ci, g, x, bz;
                mean_ci(dur[s], &m, &ci); mean_ci(gap[s], &g, &x); mean_ci(busy[s], &bz, &x);
                const int l = (int)(std::max_element(cnt[s].begin(), cnt[s].end()) - cnt[s].begin());
                printf("    %-26s %9.1f %7.2f %7d (%3.0f%%) %8.1f %6.0f%%\n", STAGE[op][s], m, ci, l, 100.0 * cnt[s][l] / n, g, 100.0 * bz);
            }
        }
    }
    return bad;
}
#endif

int main(int argc, char **argv) {
    int n[NOP] = { 200, 1000, 1000 };
    bool use[NIM] = { true, true, true }, sweep = false;
    int kgcmp = 0, proof = 0, signcfg = 0;
    if (argc < 3 || strcmp(argv[1], "bench")) {
        fprintf(stderr, "사용: %s bench <벡터파일> [--multi=KG,SG,VF] [--nb=KG,SG,VF 또는 공통값 (coop 블록수)] [--nbf=KG,SG,VF (fused 블록수)] [--impl=cdp,fused,coop] [--spec=동시 시도 수] [--sweep] [--kgcmp=횟수] [--proof=횟수] [--signcfg=바퀴]\n", argv[0]);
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
        if (!strncmp(argv[i], "--signcfg=", 10) && (signcfg = atoi(argv[i] + 10)) > 0) { continue; }
        if (!strncmp(argv[i], "--proof=", 8) && (proof = atoi(argv[i] + 8)) > 1) { continue; }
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
        if (use[IM_COOP] && !sweep && !kgcmp && !proof && !signcfg) {
            printf("coop 빌드:");
            for (int op = 0; op < NOP; op++) { printf("  %s %d블록 (%s)", OP_NAME[op], g_nb[op], g_r128[op] ? "레지스터 제한" : "제한 없음"); }
            printf("  Sign 동시 시도 %d개\n", g_spec);
        }
    }

    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaMalloc(&d_kg, sizeof(kgm_ws))); CK(cudaMalloc(&d_sg, sizeof(sgm_ws))); CK(cudaMalloc(&d_vf, sizeof(vfm_ws)));
    CK(cudaMalloc(&d_try, SG_SPEC_MAX * sizeof(sg_try))); CK(cudaMemset(d_try, 0, SG_SPEC_MAX * sizeof(sg_try)));
    CK(cudaMemset(d_kg, 0, sizeof(kgm_ws))); CK(cudaMemset(d_sg, 0, sizeof(sgm_ws))); CK(cudaMemset(d_vf, 0, sizeof(vfm_ws)));

    if (signcfg) {
        if (!use[IM_COOP]) { return 1; }
        if (32 > prop.multiProcessorCount * max_blocks_per_sm(cp::r128::sign_kernel, TK_TPB)) { printf("32블록을 동시에 올릴 수 없음\n"); return 1; }
        const int bad = sign_config(&v, signcfg);
        if (bad) { printf("error: 정답 벡터와 불일치 총 %d건 (위 시간 신뢰 불가)\n", bad); }
        return bad ? 1 : 0;
    }
    if (proof) {
        if (!use[IM_COOP]) { return 1; }
#ifndef PHASE_TIMING
        const int bad = proof_total(&v, proof);
        proof_scale(&v, proof / 5 > 2 ? proof / 5 : 2, prop.multiProcessorCount);
#else
        const int bad = proof_timeline(&v, proof, prop.multiProcessorCount);
#endif
        if (bad) { printf("error: 정답 벡터와 불일치 총 %d건 (위 시간 신뢰 불가)\n", bad); }
        return bad ? 1 : 0;
    }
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
