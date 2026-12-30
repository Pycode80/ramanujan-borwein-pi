
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

typedef struct {
    uint64_t X, Y, Z;
} JacPt;

typedef struct {
    uint64_t p;
    uint64_t p_inv;
    uint64_t r1;
    uint64_t r2;
} MontCtx;

typedef int32_t (*GpuScanFn)(
    uint64_t p, uint64_t t, uint64_t start_u, uint64_t count_u,
    uint64_t *out_a, int32_t *out_flags, int32_t max_out
);

/* ================= Arithmétique modulaire 64 bits (p impair < 2^62) ================= */

static inline uint64_t addmod(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

static inline uint64_t submod(uint64_t a, uint64_t b, uint64_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

static inline uint64_t mulmod(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((__uint128_t)a * b) % p);
}

static inline MontCtx mont_init(uint64_t p) {
    uint64_t inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2ULL - p * inv;
    uint64_t r1 = (uint64_t)(((__uint128_t)1 << 64) % p);
    uint64_t r2 = (uint64_t)(((__uint128_t)r1 * r1) % p);
    return (MontCtx){p, 0ULL - inv, r1, r2};
}

static inline uint64_t mont_mul(uint64_t a, uint64_t b, const MontCtx *mc) {
    __uint128_t t = (__uint128_t)a * b;
    uint64_t m = (uint64_t)t * mc->p_inv;
    uint64_t u = (uint64_t)((t + (__uint128_t)m * mc->p) >> 64);
    return (u >= mc->p) ? (u - mc->p) : u;
}

static inline uint64_t mont_to(uint64_t x, const MontCtx *mc) { return mont_mul(x, mc->r2, mc); }
static inline uint64_t mont_from(uint64_t x, const MontCtx *mc) { return mont_mul(x, 1ULL, mc); }

static uint64_t powmod(uint64_t base, uint64_t exp, uint64_t p) {
    uint64_t res = 1;
    base %= p;
    while (exp > 0) {
        if (exp & 1ULL) res = mulmod(res, base, p);
        base = mulmod(base, base, p);
        exp >>= 1;
    }
    return res;
}

static uint64_t invmod(uint64_t a, uint64_t p) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)p, newr = (int64_t)(a % p);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r != 1) return 0;
    if (t < 0) t += (int64_t)p;
    return (uint64_t)t;
}

static inline uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b != 0) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static uint64_t sqrtmod(uint64_t n, uint64_t p) {
    n %= p;
    if (n == 0) return 0;
    if (powmod(n, (p - 1) >> 1, p) != 1) return UINT64_MAX;
    if ((p & 3ULL) == 3ULL) return powmod(n, (p + 1) >> 2, p);

    uint64_t q = p - 1; int s = 0;
    while ((q & 1ULL) == 0) { q >>= 1; s++; }
    uint64_t z = 2;
    while (powmod(z, (p - 1) >> 1, p) != p - 1) z++;

    int m = s;
    uint64_t c = powmod(z, q, p);
    uint64_t t = powmod(n, q, p);
    uint64_t r = powmod(n, (q + 1) >> 1, p);
    while (t != 1) {
        int i = 1;
        uint64_t tmp = mulmod(t, t, p);
        while (tmp != 1) { tmp = mulmod(tmp, tmp, p); i++; }
        uint64_t b = powmod(c, 1ULL << (m - i - 1), p);
        uint64_t b2 = mulmod(b, b, p);
        m = i; c = b2; t = mulmod(t, b2, p); r = mulmod(r, b, p);
    }
    return r;
}

/* ================= h(-D) et somme exacte sum(1/a) ================= */

uint64_t class_stats_c(uint64_t D, double *sum_inv_a_out) {
    uint64_t limit = (uint64_t)sqrt((double)(D / 3));
    while (3ULL * (limit + 1) * (limit + 1) <= D) limit++;
    while (limit > 0 && 3ULL * limit * limit > D) limit--;

    uint64_t h = 0;
    double sum_inv_a = 0.0;

    #pragma omp parallel for reduction(+:h, sum_inv_a) schedule(dynamic, 64)
    for (uint64_t a = 1; a <= limit; a++) {
        int64_t b_start = -(int64_t)a + 1;
        if (((b_start - (int64_t)(D & 1ULL)) & 1) != 0) b_start++;
        uint64_t four_a = 4 * a;
        uint64_t local_cnt = 0;
        for (int64_t b = b_start; b <= (int64_t)a; b += 2) {
            uint64_t abs_b = (uint64_t)(b < 0 ? -b : b);
            __uint128_t num = (__uint128_t)abs_b * abs_b + D;
            if (num % four_a != 0) continue;
            uint64_t c = (uint64_t)(num / four_a);
            if (c < a) continue;
            if ((a == c || abs_b == a) && b < 0) continue;
            if (gcd64(a, gcd64(abs_b, c)) == 1) local_cnt++;
        }
        if (local_cnt > 0) {
            h += local_cnt;
            sum_inv_a += (double)local_cnt / (double)a;
        }
    }
    *sum_inv_a_out = sum_inv_a;
    return h;
}

/* ================= Courbes elliptiques (jacobiennes + Montgomery) ================= */

static inline JacPt jac_double_m(JacPt P, uint64_t a_m, const MontCtx *mc) {
    uint64_t p = mc->p;
    if (P.Z == 0 || P.Y == 0) return (JacPt){0, mc->r1, 0};

    uint64_t XX   = mont_mul(P.X, P.X, mc);
    uint64_t YY   = mont_mul(P.Y, P.Y, mc);
    uint64_t YYYY = mont_mul(YY, YY, mc);
    uint64_t ZZ   = mont_mul(P.Z, P.Z, mc);
    uint64_t ZZZZ = mont_mul(ZZ, ZZ, mc);

    uint64_t XYY  = mont_mul(P.X, YY, mc);
    uint64_t S2   = addmod(XYY, XYY, p);
    uint64_t S    = addmod(S2, S2, p);
    uint64_t M    = addmod(addmod(XX, addmod(XX, XX, p), p), mont_mul(a_m, ZZZZ, mc), p);
    uint64_t X3   = submod(mont_mul(M, M, mc), addmod(S, S, p), p);

    uint64_t Y4_2 = addmod(YYYY, YYYY, p);
    uint64_t Y4_4 = addmod(Y4_2, Y4_2, p);
    uint64_t Y4_8 = addmod(Y4_4, Y4_4, p);
    uint64_t Y3   = submod(mont_mul(M, submod(S, X3, p), mc), Y4_8, p);
    uint64_t YZ   = mont_mul(P.Y, P.Z, mc);
    uint64_t Z3   = addmod(YZ, YZ, p);
    return (JacPt){X3, Y3, Z3};
}

static inline JacPt jac_add_mixed_m(JacPt P, uint64_t x2_m, uint64_t y2_m,
                                    uint64_t a_m, const MontCtx *mc) {
    uint64_t p = mc->p;
    if (P.Z == 0) return (JacPt){x2_m, y2_m, mc->r1};

    uint64_t Z1Z1 = mont_mul(P.Z, P.Z, mc);
    uint64_t U2   = mont_mul(x2_m, Z1Z1, mc);
    uint64_t S2   = mont_mul(y2_m, mont_mul(P.Z, Z1Z1, mc), mc);
    uint64_t H    = submod(U2, P.X, p);
    uint64_t R    = submod(S2, P.Y, p);
    if (H == 0) {
        if (R == 0) return jac_double_m(P, a_m, mc);
        return (JacPt){0, mc->r1, 0};
    }

    uint64_t HH  = mont_mul(H, H, mc);
    uint64_t HHH = mont_mul(H, HH, mc);
    uint64_t V   = mont_mul(P.X, HH, mc);
    uint64_t X3  = submod(submod(mont_mul(R, R, mc), HHH, p), addmod(V, V, p), p);
    uint64_t Y3  = submod(mont_mul(R, submod(V, X3, p), mc), mont_mul(P.Y, HHH, mc), p);
    uint64_t Z3  = mont_mul(P.Z, H, mc);
    return (JacPt){X3, Y3, Z3};
}

static JacPt jac_mul_m(uint64_t k, uint64_t px_m, uint64_t py_m,
                       uint64_t a_m, const MontCtx *mc) {
    JacPt R = {0, mc->r1, 0};
    if (k == 0) return R;
    int top = 63 - __builtin_clzll(k);
    for (int i = top; i >= 0; i--) {
        R = jac_double_m(R, a_m, mc);
        if ((k >> i) & 1ULL) R = jac_add_mixed_m(R, px_m, py_m, a_m, mc);
    }
    return R;
}

static inline uint64_t curve_j_c(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t a3 = mulmod(a, mulmod(a, a, p), p);
    uint64_t num = mulmod(4, a3, p);
    uint64_t den = addmod(num, mulmod(27, mulmod(b, b, p), p), p);
    if (den == 0) return UINT64_MAX;
    return mulmod(1728 % p, mulmod(num, invmod(den, p), p), p);
}

static void random_point_c(uint64_t a, uint64_t b, uint64_t p, uint64_t *rng,
                           uint64_t *ox, uint64_t *oy) {
    while (1) {
        uint64_t x = xorshift64(rng) % p;
        uint64_t rhs = addmod(addmod(mulmod(x, mulmod(x, x, p), p), mulmod(a, x, p), p), b, p);
        uint64_t y = sqrtmod(rhs, p);
        if (y != UINT64_MAX) { *ox = x; *oy = y; return; }
    }
}

static int has_three_2torsion(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t r0 = 1, r1 = 0, r2 = 0;
    uint64_t b0 = 0, b1 = 1, b2 = 0;
    uint64_t e = p;
    while (e > 0) {
        if (e & 1ULL) {
            uint64_t t0 = mulmod(r0, b0, p);
            uint64_t t1 = addmod(mulmod(r0, b1, p), mulmod(r1, b0, p), p);
            uint64_t t2 = addmod(addmod(mulmod(r0, b2, p), mulmod(r1, b1, p), p), mulmod(r2, b0, p), p);
            uint64_t t3 = addmod(mulmod(r1, b2, p), mulmod(r2, b1, p), p);
            uint64_t t4 = mulmod(r2, b2, p);
            t2 = submod(t2, mulmod(a, t4, p), p);
            t1 = submod(t1, mulmod(b, t4, p), p);
            t1 = submod(t1, mulmod(a, t3, p), p);
            t0 = submod(t0, mulmod(b, t3, p), p);
            r0 = t0; r1 = t1; r2 = t2;
        }
        uint64_t t0 = mulmod(b0, b0, p);
        uint64_t t1 = mulmod(2, mulmod(b0, b1, p), p);
        uint64_t t2 = addmod(mulmod(2, mulmod(b0, b2, p), p), mulmod(b1, b1, p), p);
        uint64_t t3 = mulmod(2, mulmod(b1, b2, p), p);
        uint64_t t4 = mulmod(b2, b2, p);
        t2 = submod(t2, mulmod(a, t4, p), p);
        t1 = submod(t1, mulmod(b, t4, p), p);
        t1 = submod(t1, mulmod(a, t3, p), p);
        t0 = submod(t0, mulmod(b, t3, p), p);
        b0 = t0; b1 = t1; b2 = t2;
        e >>= 1;
    }
    return (r0 == 0 && r1 == 1 && r2 == 0);
}

static int verify_order_c(uint64_t a, uint64_t b, const MontCtx *mc, uint64_t N,
                          const uint64_t *fq, const uint32_t *fe, int n_fac, uint64_t *rng) {
    uint64_t p = mc->p;
    if (p < 2500) {
        uint64_t cnt = 1;
        for (uint64_t x = 0; x < p; x++) {
            uint64_t rhs = addmod(addmod(mulmod(x, mulmod(x, x, p), p), mulmod(a, x, p), p), b, p);
            if (rhs == 0) cnt += 1;
            else if (powmod(rhs, (p - 1) >> 1, p) == 1) cnt += 2;
        }
        return cnt == N;
    }
    uint64_t a_m = mont_to(a, mc);
    uint64_t bound = 4 * (uint64_t)sqrt((double)p) + 4;
    uint64_t lcm_ord = 1;
    for (int trial = 0; trial < 10; trial++) {
        uint64_t px, py;
        random_point_c(a, b, p, rng, &px, &py);
        uint64_t px_m = mont_to(px, mc), py_m = mont_to(py, mc);
        if (jac_mul_m(N, px_m, py_m, a_m, mc).Z != 0) return 0;
        uint64_t m = N;
        for (int f = 0; f < n_fac; f++) {
            uint64_t q = fq[f];
            for (uint32_t e = 0; e < fe[f]; e++) {
                if (jac_mul_m(m / q, px_m, py_m, a_m, mc).Z == 0) m /= q;
                else break;
            }
        }
        uint64_t g = gcd64(lcm_ord, m);
        __uint128_t nxt = (__uint128_t)(lcm_ord / g) * m;
        if (nxt > bound) return 1;
        lcm_ord = (uint64_t)nxt;
    }
    return 0;
}

static int accept_candidate(
    uint64_t a, int32_t flags, const MontCtx *mc, uint64_t t, uint64_t v, int32_t target_sign,
    uint64_t nr2, uint64_t nr3,
    const uint64_t *fm_q, const uint32_t *fm_e, int nm_fac,
    const uint64_t *fp_q, const uint32_t *fp_e, int np_fac,
    uint64_t *rng, uint64_t *out_a, uint64_t *out_b
) {
    uint64_t p = mc->p;
    uint64_t b = p - a;
    uint64_t N_minus = p + 1 - t;
    uint64_t N_plus  = p + 1 + t;
    uint64_t ca = 0, cb = 0;
    int ok = 0;

    if ((flags & 1) && verify_order_c(a, b, mc, N_minus, fm_q, fm_e, nm_fac, rng)) {
        if (target_sign < 0) { ca = a; cb = b; }
        else { ca = mulmod(a, nr2, p); cb = mulmod(b, nr3, p); }
        ok = 1;
    } else if ((flags & 2) && verify_order_c(a, b, mc, N_plus, fp_q, fp_e, np_fac, rng)) {
        if (target_sign > 0) { ca = a; cb = b; }
        else { ca = mulmod(a, nr2, p); cb = mulmod(b, nr3, p); }
        ok = 1;
    }
    if (!ok) return 0;
    if (v == 2 && !has_three_2torsion(ca, cb, p)) return 0;

    uint64_t j0 = curve_j_c(ca, cb, p);
    if (j0 == UINT64_MAX || j0 == 0 || j0 == (1728 % p)) return 0;
    *out_a = ca;
    *out_b = cb;
    return 1;
}

static int find_cm_curve_c(const MontCtx *mc, uint64_t t, uint64_t v, int32_t target_sign,
                           GpuScanFn gpu_fn,
                           const uint64_t *fm_q, const uint32_t *fm_e, int nm_fac,
                           const uint64_t *fp_q, const uint32_t *fp_e, int np_fac,
                           uint64_t *rng, uint64_t *out_a, uint64_t *out_b) {
    uint64_t p = mc->p;
    uint64_t nr = 2;
    while (powmod(nr, (p - 1) >> 1, p) != p - 1) nr++;
    uint64_t nr2 = mulmod(nr, nr, p);
    uint64_t nr3 = mulmod(nr2, nr, p);

    uint64_t half_p  = (p - 1) >> 1;
    uint64_t start_u = 1 + (xorshift64(rng) % half_p);

    /* Voie GPU CUDA (si disponible et p > 200 000) */
    if (gpu_fn != NULL && p > 200000ULL) {
        uint64_t cand_a[64];
        int32_t  cand_f[64];
        uint64_t chunk = 262144ULL;
        uint64_t done = 0;
        while (done < half_p) {
            uint64_t cnt_u = half_p - done;
            if (cnt_u > chunk) cnt_u = chunk;
            uint64_t cur_u = start_u + done;
            if (cur_u > half_p) cur_u -= half_p;
            int32_t n_hits = gpu_fn(p, t, cur_u, cnt_u, cand_a, cand_f, 64);
            if (n_hits > 64) n_hits = 64;
            for (int32_t i = 0; i < n_hits; i++) {
                if (accept_candidate(cand_a[i], cand_f[i], mc, t, v, target_sign,
                                     nr2, nr3, fm_q, fm_e, nm_fac, fp_q, fp_e, np_fac,
                                     rng, out_a, out_b)) {
                    return 1;
                }
            }
            done += cnt_u;
        }
        return 0;
    }

    /* Voie CPU avec paramétrisation a = -(u^2 + 27)/4 mod p (2x moins de courbes) */
    uint64_t inv4_m = mont_to(invmod(4, p), mc);
    uint64_t c27_m  = mont_to(27 % p, mc);
    uint64_t one_m  = mc->r1;

    for (uint64_t step = 0; step < half_p; step++) {
        uint64_t u = start_u + step;
        if (u > half_p) u -= half_p;
        uint64_t u_m  = mont_to(u, mc);
        uint64_t u2_m = mont_mul(u_m, u_m, mc);
        uint64_t sum  = addmod(u2_m, c27_m, p);
        uint64_t neg  = (sum == 0) ? 0 : (p - sum);
        uint64_t a_m  = mont_mul(neg, inv4_m, mc);
        if (a_m == 0) continue;

        JacPt Q1 = jac_mul_m(p + 1, one_m, one_m, a_m, mc);
        JacPt Q2 = jac_mul_m(t,     one_m, one_m, a_m, mc);

        int32_t flags = 0;
        if (Q1.Z == 0 && Q2.Z == 0) {
            flags = 3;
        } else if (Q1.Z != 0 && Q2.Z != 0) {
            uint64_t z1_2 = mont_mul(Q1.Z, Q1.Z, mc);
            uint64_t z2_2 = mont_mul(Q2.Z, Q2.Z, mc);
            if (mont_mul(Q1.X, z2_2, mc) != mont_mul(Q2.X, z1_2, mc)) continue;
            uint64_t lhs = mont_mul(Q1.Y, mont_mul(z2_2, Q2.Z, mc), mc);
            uint64_t rhs = mont_mul(Q2.Y, mont_mul(z1_2, Q1.Z, mc), mc);
            if (lhs == rhs) flags |= 1;
            if (addmod(lhs, rhs, p) == 0) flags |= 2;
        }
        if (!flags) continue;

        uint64_t a = mont_from(a_m, mc);
        if (accept_candidate(a, flags, mc, t, v, target_sign,
                             nr2, nr3, fm_q, fm_e, nm_fac, fp_q, fp_e, np_fac,
                             rng, out_a, out_b)) {
            return 1;
        }
    }
    return 0;
}

/* ================= Étape de Vélu via point de l-torsion rationnel ================= */

static int velu_step_rational(uint64_t a, uint64_t b, const MontCtx *mc, uint64_t N,
                              uint64_t ell, uint64_t *rng,
                              uint64_t *na, uint64_t *nb, uint64_t *s_step) {
    uint64_t p = mc->p;
    if (N % ell != 0) return 0;
    uint64_t cofac = N / ell;
    uint64_t a_m = mont_to(a, mc);
    uint64_t qx = 0, qy = 0;
    int found = 0;

    for (int tries = 0; tries < 64; tries++) {
        uint64_t px, py;
        random_point_c(a, b, p, rng, &px, &py);
        JacPt JQ = jac_mul_m(cofac, mont_to(px, mc), mont_to(py, mc), a_m, mc);
        if (JQ.Z != 0) {
            uint64_t jx  = mont_from(JQ.X, mc);
            uint64_t jy  = mont_from(JQ.Y, mc);
            uint64_t jz  = mont_from(JQ.Z, mc);
            uint64_t zi  = invmod(jz, p);
            uint64_t zi2 = mulmod(zi, zi, p);
            uint64_t zi3 = mulmod(zi2, zi, p);
            qx = mulmod(jx, zi2, p);
            qy = mulmod(jy, zi3, p);
            found = 1;
            break;
        }
    }
    if (!found) return 0;

    uint64_t d = (ell - 1) >> 1;
    uint64_t cx = qx, cy = qy;
    uint64_t p1 = 0, p2 = 0, p3 = 0;

    for (uint64_t m = 1; m <= d; m++) {
        p1 = addmod(p1, cx, p);
        uint64_t x2 = mulmod(cx, cx, p);
        p2 = addmod(p2, x2, p);
        p3 = addmod(p3, mulmod(x2, cx, p), p);

        if (m < d) {
            uint64_t lam;
            if (cx == qx) {
                uint64_t denom = addmod(cy, cy, p);
                if (denom == 0) return 0;
                lam = mulmod(addmod(mulmod(3, x2, p), a, p), invmod(denom, p), p);
            } else {
                lam = mulmod(submod(qy, cy, p), invmod(submod(qx, cx, p), p), p);
            }
            uint64_t nx = submod(submod(mulmod(lam, lam, p), cx, p), qx, p);
            uint64_t ny = submod(mulmod(lam, submod(cx, nx, p), p), cy, p);
            cx = nx; cy = ny;
        }
    }

    *s_step = addmod(p1, p1, p);
    uint64_t t_velu = addmod(mulmod(6, p2, p), mulmod(ell - 1, a, p), p);
    uint64_t w_velu = addmod(
        addmod(mulmod(10, p3, p), mulmod(6, mulmod(a, p1, p), p), p),
        mulmod(2 * (ell - 1), b, p), p
    );
    *na = submod(a, mulmod(5, t_velu, p), p);
    *nb = submod(b, mulmod(7, w_velu, p), p);
    return 1;
}

static int32_t ht_find_or_insert(uint64_t *keys, int32_t *vals, uint32_t mask,
                                 uint64_t j, int32_t new_val) {
    uint64_t k = j + 1;
    uint32_t slot = (uint32_t)((k * 11400714819323198485ULL) >> 32) & mask;
    while (keys[slot] != 0) {
        if (keys[slot] == k) return vals[slot];
        slot = (slot + 1) & mask;
    }
    if (new_val >= 0) { keys[slot] = k; vals[slot] = new_val; }
    return -1;
}

/* ================= Construction H_p et U_p à partir de (a0, b0) ================= */

static int finish_one_prime(
    uint64_t D, int32_t h, uint64_t p, uint64_t t, int32_t target_sign, int32_t use_gamma2,
    uint64_t a0, uint64_t b0,
    const uint64_t *gens, int32_t n_gens,
    uint64_t *H_out, uint64_t *U_out
) {
    MontCtx mc = mont_init(p);
    uint64_t rng = p ^ (t * 0x517cc1b727220a95ULL) ^ 0x94d049bb133111ebULL;
    if (rng == 0) rng = 1;

    uint64_t N = (target_sign < 0) ? (p + 1 - t) : (p + 1 + t);
    uint64_t j1728 = 1728 % p;

    uint32_t cap = 64;
    while (cap < (uint32_t)(4 * h)) cap <<= 1;
    uint32_t mask = cap - 1;

    uint64_t *ht_k   = (uint64_t *)calloc(cap, sizeof(uint64_t));
    int32_t  *ht_v   = (int32_t  *)malloc(cap * sizeof(int32_t));
    uint64_t *j_arr  = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *a_arr  = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *b_arr  = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *s2_arr = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *rm_arr = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *um_arr = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    uint64_t *cyc_s  = (uint64_t *)malloc((size_t)h * sizeof(uint64_t));
    int32_t  *cyc_i  = (int32_t  *)malloc((size_t)h * sizeof(int32_t));
    uint8_t  *s2_ok  = (uint8_t  *)calloc((size_t)h, sizeof(uint8_t));
    int32_t  *queue  = (int32_t  *)malloc((size_t)h * sizeof(int32_t));

    int success = 0;
    if (!ht_k || !ht_v || !j_arr || !a_arr || !b_arr || !s2_arr ||
        !rm_arr || !um_arr || !cyc_s || !cyc_i || !s2_ok || !queue) {
        goto cleanup;
    }

    uint64_t j0 = curve_j_c(a0, b0, p);
    j_arr[0] = j0; a_arr[0] = a0; b_arr[0] = b0;
    ht_find_or_insert(ht_k, ht_v, mask, j0, 0);

    if (n_gens == 1) {
        uint64_t ell = gens[0];
        uint64_t ca = a0, cb = b0;
        for (int32_t k = 0; k < h; k++) {
            uint64_t na, nb, s_step;
            if (!velu_step_rational(ca, cb, &mc, N, ell, &rng, &na, &nb, &s_step)) goto cleanup;
            if (na == 0 || nb == 0) goto cleanup;
            uint64_t nj = curve_j_c(na, nb, p);
            if (nj == UINT64_MAX || nj == 0 || nj == j1728) goto cleanup;

            cyc_s[k] = s_step;
            ca = na; cb = nb;

            if (k + 1 < h) {
                if (ht_find_or_insert(ht_k, ht_v, mask, nj, k + 1) != -1) goto cleanup;
                j_arr[k + 1] = nj; a_arr[k + 1] = na; b_arr[k + 1] = nb;
            } else {
                if (nj != j0) goto cleanup;
            }
        }

        uint64_t inv_ba = invmod(mulmod(b0, ca, p), p);
        if (inv_ba == 0) goto cleanup;
        uint64_t alpha_sq = mulmod(mulmod(a0, cb, p), inv_ba, p);
        uint64_t denom = submod(alpha_sq, powmod(ell, (uint64_t)h, p), p);
        if (denom == 0) goto cleanup;

        uint64_t S = 0;
        for (int32_t k = 0; k < h; k++) S = addmod(mulmod(ell, S, p), cyc_s[k], p);
        for (int32_t k = 0; k < h; k++) {
            uint64_t inv_d = invmod(mulmod(3, mulmod(b_arr[k], denom, p), p), p);
            if (inv_d == 0) goto cleanup;
            s2_arr[k] = mulmod(mulmod(2, a_arr[k], p), mulmod(S, inv_d, p), p);
            S = addmod(mulmod(ell, S, p), mulmod(denom, cyc_s[k], p), p);
        }
    } else {
        int32_t count = 1;
        for (int32_t g = 0; g < n_gens && count < h; g++) {
            uint64_t ell = gens[g];
            int32_t head = 0, tail = count;
            for (int32_t i = 0; i < count; i++) queue[i] = i;

            while (head < tail && count < h) {
                int32_t idx = queue[head++];
                uint64_t na, nb, dummy_s;
                if (!velu_step_rational(a_arr[idx], b_arr[idx], &mc, N, ell, &rng, &na, &nb, &dummy_s))
                    goto cleanup;
                if (na == 0 || nb == 0) goto cleanup;
                uint64_t nj = curve_j_c(na, nb, p);
                if (nj == UINT64_MAX || nj == 0 || nj == j1728) goto cleanup;

                if (ht_find_or_insert(ht_k, ht_v, mask, nj, count) == -1) {
                    j_arr[count] = nj; a_arr[count] = na; b_arr[count] = nb;
                    queue[tail++] = count;
                    count++;
                }
            }
        }
        if (count != h) goto cleanup;

        uint64_t ell = gens[0];
        for (int32_t start = 0; start < h; start++) {
            if (s2_ok[start]) continue;
            uint64_t sa = a_arr[start], sb = b_arr[start], sj = j_arr[start];
            uint64_t ca = sa, cb = sb;
            int32_t r = 0;

            while (1) {
                if (r >= h) goto cleanup;
                uint64_t cj = curve_j_c(ca, cb, p);
                int32_t idx = ht_find_or_insert(ht_k, ht_v, mask, cj, -1);
                if (idx < 0) goto cleanup;
                cyc_i[r] = idx; a_arr[idx] = ca; b_arr[idx] = cb;

                uint64_t na, nb, s_step;
                if (!velu_step_rational(ca, cb, &mc, N, ell, &rng, &na, &nb, &s_step)) goto cleanup;
                if (na == 0 || nb == 0) goto cleanup;
                cyc_s[r] = s_step; ca = na; cb = nb; r++;
                if (curve_j_c(ca, cb, p) == sj) break;
            }

            uint64_t inv_ba = invmod(mulmod(sb, ca, p), p);
            if (inv_ba == 0) goto cleanup;
            uint64_t alpha_sq = mulmod(mulmod(sa, cb, p), inv_ba, p);
            uint64_t denom = submod(alpha_sq, powmod(ell, (uint64_t)r, p), p);
            if (denom == 0) goto cleanup;

            uint64_t S = 0;
            for (int32_t k = 0; k < r; k++) S = addmod(mulmod(ell, S, p), cyc_s[k], p);
            for (int32_t k = 0; k < r; k++) {
                int32_t idx = cyc_i[k];
                uint64_t inv_d = invmod(mulmod(3, mulmod(b_arr[idx], denom, p), p), p);
                if (inv_d == 0) goto cleanup;
                s2_arr[idx] = mulmod(mulmod(2, a_arr[idx], p), mulmod(S, inv_d, p), p);
                s2_ok[idx] = 1;
                S = addmod(mulmod(ell, S, p), mulmod(denom, cyc_s[k], p), p);
            }
        }
    }

    uint64_t six_D = mulmod(6, D % p, p);
    uint64_t cbrt_exp = (uint64_t)((((__uint128_t)2 * p) - 1) / 3);
    for (int32_t k = 0; k < h; k++) {
        uint64_t jk = j_arr[k];
        uint64_t uk = mulmod(six_D, mulmod(submod(j1728, jk, p), submod(1, s2_arr[k], p), p), p);
        uint64_t rk = use_gamma2 ? powmod(jk, cbrt_exp, p) : jk;
        rm_arr[k] = mont_to(rk, &mc);
        um_arr[k] = mont_to(uk, &mc);
    }

    H_out[0] = mc.r1;
    for (int32_t k = 0; k < h; k++) {
        uint64_t rm = rm_arr[k];
        H_out[k + 1] = mc.r1;
        for (int32_t i = k; i >= 1; i--) {
            H_out[i] = submod(H_out[i - 1], mont_mul(rm, H_out[i], &mc), p);
        }
        H_out[0] = submod(0, mont_mul(rm, H_out[0], &mc), p);
    }

    memset(U_out, 0, (size_t)h * sizeof(uint64_t));
    for (int32_t k = 0; k < h; k++) {
        uint64_t rm = rm_arr[k];
        uint64_t um = um_arr[k];
        uint64_t cur = mc.r1;
        U_out[h - 1] = addmod(U_out[h - 1], um, p);
        for (int32_t i = h - 2; i >= 0; i--) {
            cur = addmod(H_out[i + 1], mont_mul(rm, cur, &mc), p);
            U_out[i] = addmod(U_out[i], mont_mul(um, cur, &mc), p);
        }
    }

    for (int32_t i = 0; i <= h; i++) H_out[i] = mont_from(H_out[i], &mc);
    for (int32_t i = 0; i <  h; i++) U_out[i] = mont_from(U_out[i], &mc);
    success = 1;

cleanup:
    free(ht_k); free(ht_v); free(j_arr); free(a_arr); free(b_arr);
    free(s2_arr); free(rm_arr); free(um_arr); free(cyc_s);
    free(cyc_i); free(s2_ok); free(queue);
    return success;
}

void process_batch_c(
    uint64_t D, int32_t n_primes, int32_t h, uint64_t v, int32_t use_gamma2,
    void *gpu_fn_raw,
    const uint64_t *gens, int32_t n_gens,
    const uint64_t *p_arr, const uint64_t *t_arr,
    const uint64_t *ell_arr, const int32_t *sign_arr,
    const int32_t  *fm_off, const uint64_t *fm_q, const uint32_t *fm_e,
    const int32_t  *fp_off, const uint64_t *fp_q, const uint32_t *fp_e,
    uint64_t *H_batch, uint64_t *U_batch, int32_t *ok_batch
) {
    GpuScanFn gpu_fn = (GpuScanFn)gpu_fn_raw;
    uint64_t *a0_arr = (uint64_t *)calloc((size_t)n_primes, sizeof(uint64_t));
    uint64_t *b0_arr = (uint64_t *)calloc((size_t)n_primes, sizeof(uint64_t));
    int32_t  *found  = (int32_t  *)calloc((size_t)n_primes, sizeof(int32_t));

    if (gpu_fn != NULL) {
        /* Phase 1 (GPU) : chaque premier sature les cœurs CUDA sans contention */
        for (int32_t idx = 0; idx < n_primes; idx++) {
            MontCtx mc = mont_init(p_arr[idx]);
            uint64_t rng = p_arr[idx] ^ (t_arr[idx] * 0x9e3779b97f4a7c15ULL) ^ 0xd1b54a32d192ed03ULL;
            if (rng == 0) rng = 1;
            found[idx] = find_cm_curve_c(
                &mc, t_arr[idx], v, sign_arr[idx], gpu_fn,
                fm_q + fm_off[idx], fm_e + fm_off[idx], fm_off[idx + 1] - fm_off[idx],
                fp_q + fp_off[idx], fp_e + fp_off[idx], fp_off[idx + 1] - fp_off[idx],
                &rng, &a0_arr[idx], &b0_arr[idx]
            );
        }
    } else {
        /* Phase 1 (CPU OpenMP) */
        #pragma omp parallel for schedule(dynamic)
        for (int32_t idx = 0; idx < n_primes; idx++) {
            MontCtx mc = mont_init(p_arr[idx]);
            uint64_t rng = p_arr[idx] ^ (t_arr[idx] * 0x9e3779b97f4a7c15ULL) ^ 0xd1b54a32d192ed03ULL;
            if (rng == 0) rng = 1;
            found[idx] = find_cm_curve_c(
                &mc, t_arr[idx], v, sign_arr[idx], NULL,
                fm_q + fm_off[idx], fm_e + fm_off[idx], fm_off[idx + 1] - fm_off[idx],
                fp_q + fp_off[idx], fp_e + fp_off[idx], fp_off[idx + 1] - fp_off[idx],
                &rng, &a0_arr[idx], &b0_arr[idx]
            );
        }
    }

    /* Phase 2 (CPU OpenMP) : Vélu + cohomologie H^1_dR + polynômes H_p et U_p */
    #pragma omp parallel for schedule(dynamic)
    for (int32_t idx = 0; idx < n_primes; idx++) {
        if (!found[idx]) { ok_batch[idx] = 0; continue; }
        uint64_t local_ell = ell_arr[idx];
        const uint64_t *use_gens = (n_gens == 0) ? &local_ell : gens;
        int32_t use_ngens = (n_gens == 0) ? 1 : n_gens;
        ok_batch[idx] = finish_one_prime(
            D, h, p_arr[idx], t_arr[idx], sign_arr[idx], use_gamma2,
            a0_arr[idx], b0_arr[idx], use_gens, use_ngens,
            H_batch + (size_t)idx * (size_t)(h + 1),
            U_batch + (size_t)idx * (size_t)h
        );
    }

    free(a0_arr); free(b0_arr); free(found);
}
