#ifndef MLDSA87_BASE_CUH
#define MLDSA87_BASE_CUH

#include <stddef.h>
#include <stdint.h>

__global__ void keygen_base_kernel(const uint8_t *seed, uint8_t *pk, uint8_t *sk);

__global__ void sign_base_kernel(uint8_t *sig,
        size_t *siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *sk,
        int *ret);

__global__ void verify_base_kernel(const uint8_t *sig,
        size_t siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *pk,
        int *ret);

        
#endif
