
#include <stdint.h>
#include <cuda_runtime.h>

typedef struct {
    uint64_t X, Y, Z;
} JacPtD;

__device__ __forceinline__ uint64_t addmod_d(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

__device__ __forceinline__ uint64_t submod_d(uint64_t a, uint64_t b, uint64_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

__device__ __forceinline__ uint64_t mont_mul_d(uint64_t a, uint64_t b, uint64_t p, uint64_t p_inv) {
    uint64_t t_lo  = a * b;
    uint64_t t_hi  = __umul64hi(a, b);
    uint64_t m     = t_lo * p_inv;
    uint64_t mp_hi = __umul64hi(m, p);
    uint64_t carry = (t_lo != 0ULL) ? 1ULL : 0ULL;
    uint64_t u     = t_hi + mp_hi + carry;
    return (u >= p) ? (u - p) : u;
}

__device__ __forceinline__ JacPtD jac_double_d(JacPtD P, uint64_t a_m, uint64_t p, uint64_t p_inv, uint64_t r1) {
    if (P.Z == 0 || P.Y == 0) return {0, r1, 0};
    uint64_t XX   = mont_mul_d(P.X, P.X, p, p_inv);
    uint64_t YY   = mont_mul_d(P.Y, P.Y, p, p_inv);
    uint64_t YYYY = mont_mul_d(YY, YY, p, p_inv);
    uint64_t ZZ   = mont_mul_d(P.Z, P.Z, p, p_inv);
    uint64_t ZZZZ = mont_mul_d(ZZ, ZZ, p, p_inv);

    uint64_t XYY  = mont_mul_d(P.X, YY, p, p_inv);
    uint64_t S2   = addmod_d(XYY, XYY, p);
    uint64_t S    = addmod_d(S2, S2, p);
    uint64_t M    = addmod_d(addmod_d(XX, addmod_d(XX, XX, p), p), mont_mul_d(a_m, ZZZZ, p, p_inv), p);
    uint64_t X3   = submod_d(mont_mul_d(M, M, p, p_inv), addmod_d(S, S, p), p);

    uint64_t Y4_2 = addmod_d(YYYY, YYYY, p);
    uint64_t Y4_4 = addmod_d(Y4_2, Y4_2, p);
    uint64_t Y4_8 = addmod_d(Y4_4, Y4_4, p);
    uint64_t Y3   = submod_d(mont_mul_d(M, submod_d(S, X3, p), p, p_inv), Y4_8, p);
    uint64_t YZ   = mont_mul_d(P.Y, P.Z, p, p_inv);
    uint64_t Z3   = addmod_d(YZ, YZ, p);
    return {X3, Y3, Z3};
}

__device__ __forceinline__ JacPtD jac_add_mixed_d(JacPtD P, uint64_t r1, uint64_t a_m, uint64_t p, uint64_t p_inv) {
    if (P.Z == 0) return {r1, r1, r1};
    uint64_t Z1Z1 = mont_mul_d(P.Z, P.Z, p, p_inv);
    uint64_t U2   = mont_mul_d(r1, Z1Z1, p, p_inv);
    uint64_t S2   = mont_mul_d(r1, mont_mul_d(P.Z, Z1Z1, p, p_inv), p, p_inv);
    uint64_t H    = submod_d(U2, P.X, p);
    uint64_t R    = submod_d(S2, P.Y, p);
    if (H == 0) {
        if (R == 0) return jac_double_d(P, a_m, p, p_inv, r1);
        return {0, r1, 0};
    }
    uint64_t HH  = mont_mul_d(H, H, p, p_inv);
    uint64_t HHH = mont_mul_d(H, HH, p, p_inv);
    uint64_t V   = mont_mul_d(P.X, HH, p, p_inv);
    uint64_t X3  = submod_d(submod_d(mont_mul_d(R, R, p, p_inv), HHH, p), addmod_d(V, V, p), p);
    uint64_t Y3  = submod_d(mont_mul_d(R, submod_d(V, X3, p), p, p_inv), mont_mul_d(P.Y, HHH, p, p_inv), p);
    uint64_t Z3  = mont_mul_d(P.Z, H, p, p_inv);
    return {X3, Y3, Z3};
}

__device__ JacPtD jac_mul_one_d(uint64_t k, uint64_t a_m, uint64_t p, uint64_t p_inv, uint64_t r1) {
    JacPtD R = {0, r1, 0};
    if (k == 0) return R;
    int top = 63 - __clzll((long long)k);
    for (int i = top; i >= 0; i--) {
        R = jac_double_d(R, a_m, p, p_inv, r1);
        if ((k >> i) & 1ULL) R = jac_add_mixed_d(R, r1, a_m, p, p_inv);
    }
    return R;
}

__global__ void scan_cm_kernel(
    uint64_t p, uint64_t p_inv, uint64_t r1, uint64_t r2,
    uint64_t inv4_m, uint64_t c27_m, uint64_t t,
    uint64_t half_p, uint64_t start_u, uint64_t count_u,
    uint64_t *out_a, int32_t *out_flags, int32_t *out_cnt, int32_t max_out
) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count_u) return;

    uint64_t u = start_u + idx;
    if (u > half_p) u -= half_p;

    uint64_t u_m  = mont_mul_d(u, r2, p, p_inv);
    uint64_t u2_m = mont_mul_d(u_m, u_m, p, p_inv);
    uint64_t sum  = addmod_d(u2_m, c27_m, p);
    uint64_t neg  = (sum == 0) ? 0 : (p - sum);
    uint64_t a_m  = mont_mul_d(neg, inv4_m, p, p_inv);
    if (a_m == 0) return;

    JacPtD Q1 = jac_mul_one_d(p + 1, a_m, p, p_inv, r1);
    JacPtD Q2 = jac_mul_one_d(t,     a_m, p, p_inv, r1);

    int32_t flags = 0;
    if (Q1.Z == 0 && Q2.Z == 0) {
        flags = 3;
    } else if (Q1.Z != 0 && Q2.Z != 0) {
        uint64_t z1_2 = mont_mul_d(Q1.Z, Q1.Z, p, p_inv);
        uint64_t z2_2 = mont_mul_d(Q2.Z, Q2.Z, p, p_inv);
        if (mont_mul_d(Q1.X, z2_2, p, p_inv) != mont_mul_d(Q2.X, z1_2, p, p_inv)) return;
        uint64_t lhs = mont_mul_d(Q1.Y, mont_mul_d(z2_2, Q2.Z, p, p_inv), p, p_inv);
        uint64_t rhs = mont_mul_d(Q2.Y, mont_mul_d(z1_2, Q1.Z, p, p_inv), p, p_inv);
        if (lhs == rhs) flags |= 1;
        if (addmod_d(lhs, rhs, p) == 0) flags |= 2;
    }
    if (!flags) return;

    int32_t pos = atomicAdd(out_cnt, 1);
    if (pos < max_out) {
        out_a[pos]     = mont_mul_d(a_m, 1ULL, p, p_inv);
        out_flags[pos] = flags;
    }
}

static uint64_t host_invmod(uint64_t a, uint64_t p) {
    int64_t t = 0, newt = 1, r = (int64_t)p, newr = (int64_t)(a % p);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (t < 0) t += (int64_t)p;
    return (uint64_t)t;
}

static uint64_t *d_out_a = NULL;
static int32_t  *d_out_f = NULL;
static int32_t  *d_cnt   = NULL;

extern "C" int32_t gpu_scan_chunk(
    uint64_t p, uint64_t t, uint64_t start_u, uint64_t count_u,
    uint64_t *out_a, int32_t *out_flags, int32_t max_out
) {
    if (d_cnt == NULL) {
        cudaMalloc(&d_out_a, 64 * sizeof(uint64_t));
        cudaMalloc(&d_out_f, 64 * sizeof(int32_t));
        cudaMalloc(&d_cnt,   sizeof(int32_t));
    }
    int32_t zero = 0;
    cudaMemcpy(d_cnt, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);

    uint64_t inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2ULL - p * inv;
    uint64_t p_inv  = 0ULL - inv;
    uint64_t r1     = (uint64_t)(((__uint128_t)1 << 64) % p);
    uint64_t r2     = (uint64_t)(((__uint128_t)r1 * r1) % p);
    uint64_t inv4_m = (uint64_t)(((__uint128_t)host_invmod(4, p) * r1) % p);
    uint64_t c27_m  = (uint64_t)(((__uint128_t)(27 % p) * r1) % p);
    uint64_t half_p = (p - 1) >> 1;

    int threads = 256;
    int blocks  = (int)((count_u + threads - 1) / threads);
    if (max_out > 64) max_out = 64;

    scan_cm_kernel<<<blocks, threads>>>(
        p, p_inv, r1, r2, inv4_m, c27_m, t, half_p, start_u, count_u,
        d_out_a, d_out_f, d_cnt, max_out
    );
    cudaDeviceSynchronize();

    int32_t h_cnt = 0;
    cudaMemcpy(&h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    int32_t n_copy = (h_cnt > max_out) ? max_out : h_cnt;
    if (n_copy > 0) {
        cudaMemcpy(out_a,     d_out_a, (size_t)n_copy * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(out_flags, d_out_f, (size_t)n_copy * sizeof(int32_t),  cudaMemcpyDeviceToHost);
    }
    return n_copy;
}
