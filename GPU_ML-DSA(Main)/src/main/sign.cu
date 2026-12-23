#include "fips202.cuh"
#include "packing.cuh"
#include "params.h"
#include "poly.cuh"
#include "polyvec.cuh"
// #include "randombytes.h"
#include "symmetric.cuh"
#include "mldsa.cuh"
#include <stdint.h>

__global__ void sign_kernel(uint8_t *sig,
        size_t *siglen,
        const uint8_t *m,
        size_t mlen,
        const uint8_t *ctx,
        size_t ctxlen,
        const uint8_t *sk,
        sg_ws *w,
        int *ret) // return values: 0 = success, -1 = error
{
    const unsigned int t = threadIdx.x;

    unsigned int n;
    uint8_t seedbuf[2 * SEEDBYTES + TRBYTES + RNDBYTES + 2 * CRHBYTES];
    uint8_t *rho, *tr, *key, *mu, *rhoprime, *rnd;
    uint16_t nonce = 0;
    polyvecl *mat = w->mat;
    polyvecl &s1 = w->s1, &y = w->y, &z = w->z;
    polyveck &t0 = w->t0, &s2 = w->s2, &w1 = w->w1, &w0 = w->w0, &h = w->h;
    poly &cp = w->cp;
    shake256incctx state;

    if (t < K * L) {
        const unsigned int r = t / L, c = t % L;
        /* rho 대신 sk 사용 */
        PQCLEAN_MLDSA87_CLEAN_poly_uniform(&mat[r].vec[c], sk, (uint16_t)((r << 8) + c));
    }
    __syncthreads();
    if (t != 0) { return; }

    if (ctxlen > 255) {
        *ret = -1;
        return;
    }

    rho = seedbuf;
    tr = rho + SEEDBYTES;
    key = tr + TRBYTES;
    rnd = key + SEEDBYTES;
    mu = rnd + RNDBYTES;
    rhoprime = mu + CRHBYTES;
    PQCLEAN_MLDSA87_CLEAN_unpack_sk(rho, tr, key, &t0, &s1, &s2, sk);

    /* Compute mu = CRH(tr, 0, ctxlen, ctx, msg) */
    mu[0] = 0;
    mu[1] = (uint8_t)ctxlen;
    shake256_inc_init(&state);
    shake256_inc_absorb(&state, tr, TRBYTES);
    shake256_inc_absorb(&state, mu, 2);
    shake256_inc_absorb(&state, ctx, ctxlen);
    shake256_inc_absorb(&state, m, mlen);
    shake256_inc_finalize(&state);
    shake256_inc_squeeze(mu, CRHBYTES, &state);
    shake256_inc_ctx_release(&state);

    /* randombytes(rnd, RNDBYTES); 대신 rnd = 0 */
    for (int i = 0; i < RNDBYTES; ++i) { rnd[i] = 0; }
    shake256(rhoprime, CRHBYTES, key, SEEDBYTES + RNDBYTES + CRHBYTES);

    /* Expand matrix and transform vectors */
    PQCLEAN_MLDSA87_CLEAN_polyvecl_ntt(&s1);
    PQCLEAN_MLDSA87_CLEAN_polyveck_ntt(&s2);
    PQCLEAN_MLDSA87_CLEAN_polyveck_ntt(&t0);

rej:
    /* Sample intermediate vector y */
    PQCLEAN_MLDSA87_CLEAN_polyvecl_uniform_gamma1(&y, rhoprime, nonce++);

    /* Matrix-vector multiplication */
    z = y;
    PQCLEAN_MLDSA87_CLEAN_polyvecl_ntt(&z);
    PQCLEAN_MLDSA87_CLEAN_polyvec_matrix_pointwise_montgomery(&w1, mat, &z);
    PQCLEAN_MLDSA87_CLEAN_polyveck_reduce(&w1);
    PQCLEAN_MLDSA87_CLEAN_polyveck_invntt_tomont(&w1);

    /* Decompose w and call the random oracle */
    PQCLEAN_MLDSA87_CLEAN_polyveck_caddq(&w1);
    PQCLEAN_MLDSA87_CLEAN_polyveck_decompose(&w1, &w0, &w1);
    PQCLEAN_MLDSA87_CLEAN_polyveck_pack_w1(sig, &w1);

    shake256_inc_init(&state);
    shake256_inc_absorb(&state, mu, CRHBYTES);
    shake256_inc_absorb(&state, sig, K * POLYW1_PACKEDBYTES);
    shake256_inc_finalize(&state);
    shake256_inc_squeeze(sig, CTILDEBYTES, &state);
    shake256_inc_ctx_release(&state);
    PQCLEAN_MLDSA87_CLEAN_poly_challenge(&cp, sig);
    PQCLEAN_MLDSA87_CLEAN_poly_ntt(&cp);

    /* Compute z, reject if it reveals secret */
    PQCLEAN_MLDSA87_CLEAN_polyvecl_pointwise_poly_montgomery(&z, &cp, &s1);
    PQCLEAN_MLDSA87_CLEAN_polyvecl_invntt_tomont(&z);
    PQCLEAN_MLDSA87_CLEAN_polyvecl_add(&z, &z, &y);
    PQCLEAN_MLDSA87_CLEAN_polyvecl_reduce(&z);
    if (PQCLEAN_MLDSA87_CLEAN_polyvecl_chknorm(&z, GAMMA1 - BETA)) {
        goto rej;
    }

    /* Check that subtracting cs2 does not change high bits of w and low bits
     * do not reveal secret information */
    PQCLEAN_MLDSA87_CLEAN_polyveck_pointwise_poly_montgomery(&h, &cp, &s2);
    PQCLEAN_MLDSA87_CLEAN_polyveck_invntt_tomont(&h);
    PQCLEAN_MLDSA87_CLEAN_polyveck_sub(&w0, &w0, &h);
    PQCLEAN_MLDSA87_CLEAN_polyveck_reduce(&w0);
    if (PQCLEAN_MLDSA87_CLEAN_polyveck_chknorm(&w0, GAMMA2 - BETA)) {
        goto rej;
    }

    /* Compute hints for w1 */
    PQCLEAN_MLDSA87_CLEAN_polyveck_pointwise_poly_montgomery(&h, &cp, &t0);
    PQCLEAN_MLDSA87_CLEAN_polyveck_invntt_tomont(&h);
    PQCLEAN_MLDSA87_CLEAN_polyveck_reduce(&h);
    if (PQCLEAN_MLDSA87_CLEAN_polyveck_chknorm(&h, GAMMA2)) {
        goto rej;
    }

    PQCLEAN_MLDSA87_CLEAN_polyveck_add(&w0, &w0, &h);
    n = PQCLEAN_MLDSA87_CLEAN_polyveck_make_hint(&h, &w0, &w1);
    if (n > OMEGA) {
        goto rej;
    }

    /* Write signature */
    PQCLEAN_MLDSA87_CLEAN_pack_sig(sig, sig, &z, &h);
    *siglen = PQCLEAN_MLDSA87_CLEAN_CRYPTO_BYTES;
    *ret = 0;
}