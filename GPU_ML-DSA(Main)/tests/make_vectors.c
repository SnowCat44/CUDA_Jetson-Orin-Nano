#include "sign.h"
#include "vectors.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

static const uint8_t *g_next = NULL;    /* NULL 이 아니면 다음 randombytes 호출이 이 32바이트를 돌려줌 */

/**************************************************
 * 이름: PQCLEAN_randombytes
 *
 * 설명: PQClean 이 호출하는 난수 함수의 대체
 *
 * 인수: - out: 출력 버퍼
 *       - n: 바이트 수
 *
 * 항상 0 (성공) 을 반환
 **************************************************/
int PQCLEAN_randombytes(uint8_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) { out[i] = g_next ? g_next[i % 32] : 0; }
    g_next = NULL;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "사용: %s <출력파일> [시드 수] [메시지 수]\n", argv[0]);
        return 2;
    }
    vec_set v;
    v.nseed = argc > 2 ? atoi(argv[2]) : 20;
    v.nmsg = argc > 3 ? atoi(argv[3]) : 100;
    if (v.nseed < 1 || v.nmsg < 1 || vec_alloc(&v)) {
        fprintf(stderr, "시드 수와 메시지 수는 1 이상\n");
        return 2;
    }

    /* KeyGen: 시드 s 를 randombytes 로 넘겨서 키 생성 */
    for (int s = 0; s < v.nseed; s++) {
        uint8_t seed[32];
        vec_seed(s, seed);
        g_next = seed;
        PQCLEAN_MLDSA87_CLEAN_crypto_sign_keypair(vec_pk(&v, s), vec_sk(&v, s));
    }

    /* Sign: 키 0 으로 메시지마다 서명 */
    for (int r = 0; r < v.nmsg; r++) {
        uint8_t m[VEC_MLEN];
        size_t siglen;
        vec_message(r, m);
        PQCLEAN_MLDSA87_CLEAN_crypto_sign_signature(vec_sig(&v, r), &siglen, m, VEC_MLEN, vec_sk(&v, 0));
    }

    if (vec_write(argv[1], &v)) {
        fprintf(stderr, "파일을 쓸 수 없음: %s\n", argv[1]);
        return 1;
    }
    printf("[make_vectors] %s: KeyGen %d건, Sign %d건\n", argv[1], v.nseed, v.nmsg);
    return 0;
}
