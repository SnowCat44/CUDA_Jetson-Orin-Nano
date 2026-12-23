#include "fips202.cuh"
#include "packing.cuh"
#include "params.h"
#include "poly.cuh"
#include "polyvec.cuh"
// #include "randombytes.h"
#include "symmetric.cuh"
#include "mldsa.cuh"
#include <stdint.h>

__global__ void keygen_kernel(const uint8_t *seed, uint8_t *pk, uint8_t *sk, kg_ws *w)
{
    const unsigned int t = threadIdx.x;

    __shared__ uint8_t seedbuf[2 * SEEDBYTES + CRHBYTES];
    uint8_t tr[TRBYTES];
    const uint8_t *rho, *rhoprime, *key;
    polyvecl *mat = w->mat;
    polyvecl &s1 = w->s1, &s1hat = w->s1hat;
    polyveck &s2 = w->s2, &t1 = w->t1, &t0 = w->t0;

    /* randombytes(seedbuf, SEEDBYTES); 대체 - 입력 시드 사용 */
    if (t == 0) {
        for (int i = 0; i < SEEDBYTES; ++i) { seedbuf[i] = seed[i]; }
        seedbuf[SEEDBYTES + 0] = K;
        seedbuf[SEEDBYTES + 1] = L;
        shake256(seedbuf, 2 * SEEDBYTES + CRHBYTES, seedbuf, SEEDBYTES + 2);
    }
    __syncthreads(); // 0번 thread가 rho를 다 만들 때까지 대기
    rho = seedbuf;
    rhoprime = rho + SEEDBYTES;
    key = rhoprime + CRHBYTES;

    //expand_a
    /* Expand matrix */
    if (t < K * L) {              // 스레드 0~55: ExpandA
        const unsigned int r = t / L, c = t % L;
        PQCLEAN_MLDSA87_CLEAN_poly_uniform(&mat[r].vec[c], rho, (uint16_t)((r << 8) + c));
    }
    //expand s 
    /* Sample short vectors s1 and s2 */
    else if (t < K * L + L + K) { // 스레드 56~70: ExpandS
        const unsigned int j = t - K * L;
        poly *p = (j < L) ? &s1.vec[j] : &s2.vec[j - L];
        PQCLEAN_MLDSA87_CLEAN_poly_uniform_eta(p, rhoprime, (uint16_t)j);
    }
    __syncthreads();
    if (t != 0) { return; } // 0번 thread를 제외한 나머지 thread는 종료
    
    /* Matrix-vector multiplication */
    s1hat = s1;
    PQCLEAN_MLDSA87_CLEAN_polyvecl_ntt(&s1hat);
    PQCLEAN_MLDSA87_CLEAN_polyvec_matrix_pointwise_montgomery(&t1,  mat, &s1hat);
    PQCLEAN_MLDSA87_CLEAN_polyveck_reduce(&t1);
    PQCLEAN_MLDSA87_CLEAN_polyveck_invntt_tomont(&t1);

    /* Add error vector s2 */
    PQCLEAN_MLDSA87_CLEAN_polyveck_add(&t1, &t1, &s2);

    /* Extract t1 and write public key */
    PQCLEAN_MLDSA87_CLEAN_polyveck_caddq(&t1);
    PQCLEAN_MLDSA87_CLEAN_polyveck_power2round(&t1, &t0, &t1);
    PQCLEAN_MLDSA87_CLEAN_pack_pk(pk, rho, &t1);

    /* Compute H(rho, t1) and write secret key */
    shake256(tr, TRBYTES, pk, PQCLEAN_MLDSA87_CLEAN_CRYPTO_PUBLICKEYBYTES);
    PQCLEAN_MLDSA87_CLEAN_pack_sk(sk, rho, tr, key, &t0, &s1, &s2);
}