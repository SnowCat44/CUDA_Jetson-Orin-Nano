#ifndef MLDSA87_MAIN_CUH
#define MLDSA87_MAIN_CUH

#include <stddef.h>
#include <stdint.h>
#include "polyvec.cuh"

__global__ void keygen_kernel(const uint8_t *seed, uint8_t *pk, uint8_t *sk, polyvecl *mat);

__global__ void sign_kernel(uint8_t *sig,
        size_t *siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *sk,
        polyvecl *mat,
        int *ret);
        
__global__ void verify_kernel(const uint8_t *sig,
        size_t siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *pk,
        polyvecl *mat,
        int *ret);


#endif