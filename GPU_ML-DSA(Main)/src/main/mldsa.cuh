#ifndef MLDSA87_MAIN_CUH
#define MLDSA87_MAIN_CUH

#include <stddef.h>
#include <stdint.h>
#include "polyvec.cuh"

/* KeyGen 작업 공간 */
typedef struct {
    polyvecl mat[K];
    polyvecl s1, s1hat;
    polyveck s2, t1, t0;
} kg_ws;

/* Sign 작업 공간 */
typedef struct {
    polyvecl mat[K];
    polyvecl s1, y, z;
    polyveck t0, s2, w1, w0, h;
    poly cp;
} sg_ws;

/* Verify 작업 공간 */
typedef struct {
    polyvecl mat[K];
    polyvecl z;
    polyveck t1, w1, h;
    poly cp;
} vf_ws;


__global__ void keygen_kernel(const uint8_t *seed, uint8_t *pk, uint8_t *sk, kg_ws *w);

__global__ void sign_kernel(uint8_t *sig,
        size_t *siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *sk,
        sg_ws *w,
        int *ret);
        
__global__ void verify_kernel(const uint8_t *sig,
        size_t siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *pk,
        vf_ws *w,
        int *ret);


#endif