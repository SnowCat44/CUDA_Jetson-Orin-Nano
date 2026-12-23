#ifndef MLDSA87_VECTORS_H
#define MLDSA87_VECTORS_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define VEC_PKB  2592                   /* 공개키 크기 */
#define VEC_SKB  4896                   /* 비밀키 크기 */
#define VEC_SIGB 4627                   /* 서명 크기 */
#define VEC_MLEN 32                     /* 메시지 길이 */

/* 정답 벡터 묶음 */
typedef struct {
    int nseed, nmsg;                    /* 시드 수, 메시지 수 */
    uint8_t *pk, *sk;                   /* [nseed][VEC_PKB], [nseed][VEC_SKB] */
    uint8_t *sig;                       /* [nmsg][VEC_SIGB] */
} vec_set;

/**************************************************
 * 이름: vec_seed
 *
 * 설명: 시드 번호 s 의 32바이트 시드 생성
 *
 * 인수: - s: 시드 번호
 *      - seed: 출력 시드 (32바이트)
 **************************************************/
static inline void vec_seed(int s, uint8_t seed[32]) {
    for (int i = 0; i < 32; i++) { seed[i] = (uint8_t)(s * 37 + i * 11 + 5); }
}

/**************************************************
 * 이름: vec_message
 *
 * 설명: 메시지 번호 r 의 32바이트 메시지 생성 (고정 규칙)
 *
 * 인수: - r: 메시지 번호
 *      - m: 출력 메시지 (VEC_MLEN 바이트)
 **************************************************/
static inline void vec_message(int r, uint8_t m[VEC_MLEN]) {
    for (int i = 0; i < VEC_MLEN; i++) { m[i] = (uint8_t)(r * 13 + i * 3 + 1); }
}

/* s 번째 pk, sk, r 번째 서명의 위치 */
static inline uint8_t *vec_pk(const vec_set *v, int s) { return v->pk + (size_t)s * VEC_PKB; }
static inline uint8_t *vec_sk(const vec_set *v, int s) { return v->sk + (size_t)s * VEC_SKB; }
static inline uint8_t *vec_sig(const vec_set *v, int r) { return v->sig + (size_t)r * VEC_SIGB; }

/**************************************************
 * 이름: vec_alloc
 *
 * 설명: nseed, nmsg 에 맞춰 pk·sk·서명 배열 할당
 *
 * 인수: - v: 정답 벡터 묶음
 *
 * 성공이면 0, 실패면 1 을 반환
 **************************************************/
static inline int vec_alloc(vec_set *v) {
    v->pk = (uint8_t *)malloc((size_t)v->nseed * VEC_PKB);
    v->sk = (uint8_t *)malloc((size_t)v->nseed * VEC_SKB);
    v->sig = (uint8_t *)malloc((size_t)v->nmsg * VEC_SIGB);
    return !(v->pk && v->sk && v->sig);
}

/**************************************************
 * 이름: vec_write
 *
 * 설명: 정답 벡터를 파일에 저장
 *
 * 인수: - path: 파일 경로
 *      - v: 정답 벡터 묶음
 *
 * 성공이면 0, 실패면 1 을 반환
 **************************************************/
static inline int vec_write(const char *path, const vec_set *v) {
    FILE *f = fopen(path, "wb");
    if (!f) { return 1; }
    int hdr[2] = { v->nseed, v->nmsg };
    fwrite(hdr, sizeof(int), 2, f);
    fwrite(v->pk, 1, (size_t)v->nseed * VEC_PKB, f);
    fwrite(v->sk, 1, (size_t)v->nseed * VEC_SKB, f);
    fwrite(v->sig, 1, (size_t)v->nmsg * VEC_SIGB, f);
    fclose(f);
    return 0;
}

/**************************************************
 * 이름: vec_read
 *
 * 설명: 파일에서 정답 벡터 읽기
 *
 * 인수: - path: 파일 경로
 *      - v: 출력 정답 벡터 묶음
 *
 * 성공이면 0, 실패면 1 을 반환
 **************************************************/
static inline int vec_read(const char *path, vec_set *v) {
    FILE *f = fopen(path, "rb");
    if (!f) { return 1; }
    int hdr[2];
    int ok = fread(hdr, sizeof(int), 2, f) == 2 && hdr[0] > 0 && hdr[1] > 0;
    if (ok) {
        v->nseed = hdr[0];
        v->nmsg = hdr[1];
        ok = !vec_alloc(v)
          && fread(v->pk, 1, (size_t)v->nseed * VEC_PKB, f) == (size_t)v->nseed * VEC_PKB
          && fread(v->sk, 1, (size_t)v->nseed * VEC_SKB, f) == (size_t)v->nseed * VEC_SKB
          && fread(v->sig, 1, (size_t)v->nmsg * VEC_SIGB, f) == (size_t)v->nmsg * VEC_SIGB;
    }
    fclose(f);
    return !ok;
}

#endif
