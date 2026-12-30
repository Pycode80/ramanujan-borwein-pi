#!/usr/bin/env python3
"""
Non-circular verification of the Ramanujan-Borwein series for D = 1 062 350 083
using the unconditionally certified polynomials H_{-D}^{gamma_2}(X) and U_{-D}(X).
"""

import argparse
import gzip
import hashlib
import math
import os
import sys
import time
import urllib.request
import gmpy2
from gmpy2 import mpz, mpfr

sys.set_int_max_str_digits(0)

D_DEFAULT = 1_062_350_083
EXPECTED_SHA256 = {
    "H": "8261fa54c08f871d9a6be873699e58c7e6f14a5ce6fd0b5a86dcc403a737558e",
    "U": "4056eb00c0ea29c10588f684e046b3a20d297ab988ffc4c70947f8db172aa28a",
}


def _ctx(prec: int):
    return gmpy2.context(gmpy2.get_context(), precision=prec)


def load_verified_poly(path: str, label: str, expected_sha: str | None) -> list[mpz]:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and digest != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {label}: got {digest}, expected {expected_sha}")
    coeffs = [mpz(line) for line in raw.decode("ascii").splitlines()]
    print(f"Loaded {label} from {path} (deg={len(coeffs) - 1}, SHA-256 verified: {digest[:16]}...)")
    return coeffs


def download_if_missing(path: str, url: str) -> None:
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    print(f"Downloading {url} -> {path} ...")
    urllib.request.urlretrieve(url, path)


def _prep_truncation(coeffs: list[mpz], b_y: int, B_abs: int) -> tuple[int, list[int]]:
    deg = len(coeffs) - 1
    thresh = -B_abs - 128
    mags = [
        (coeffs[m].bit_length() - m * b_y) if coeffs[m] != 0 else -10**18
        for m in range(deg + 1)
    ]
    M = 0
    for m in range(deg, -1, -1):
        if mags[m] >= thresh:
            M = m
            break
    eff_mag = [0] * (M + 1)
    cur = -10**18
    for m in range(M, -1, -1):
        if mags[m] > cur:
            cur = mags[m]
        eff_mag[m] = cur
    return M, eff_mag


def eval_poly_adaptive(coeffs: list[mpz], y: mpfr, b_y: int, B_abs: int) -> tuple[mpfr, int]:
    M, eff_mag = _prep_truncation(coeffs, b_y, B_abs)
    if M == 0:
        p0 = max(128, eff_mag[0] + B_abs + 160)
        return mpfr(coeffs[0], p0), 1

    if M < 24:
        p_init = max(128, eff_mag[M] + B_abs + 160)
        acc = mpfr(coeffs[M], p_init)
        for m in range(M - 1, -1, -1):
            p_m = max(128, eff_mag[m] + B_abs + 160)
            with _ctx(p_m):
                acc = mpfr(acc, p_m) * mpfr(y, p_m) + coeffs[m]
        return acc, M + 1

    s = max(2, math.isqrt(M))
    y_pow: list[mpfr | None] = [None] * (s + 1)
    for j in range(1, s + 1):
        p_j = max(128, eff_mag[min(j, M)] + B_abs + 192)
        if j == 1:
            y_pow[1] = mpfr(y, p_j)
        else:
            with _ctx(p_j):
                y_pow[j] = mpfr(y_pow[j - 1], p_j) * mpfr(y_pow[1], p_j)

    n_blocks = M // s + 1
    acc = mpfr(0)
    for k in range(n_blocks - 1, -1, -1):
        base = k * s
        end = min(M, base + s - 1)
        p_blk = max(128, eff_mag[base] + B_abs + 160)
        with _ctx(p_blk):
            blk = mpfr(coeffs[base], p_blk)
            for j in range(1, end - base + 1):
                c = coeffs[base + j]
                if c != 0:
                    p_t = max(128, eff_mag[base + j] + B_abs + 160)
                    with _ctx(p_t):
                        term = mpfr(y_pow[j], p_t) * c
                    blk += term
            if k < n_blocks - 1:
                p_mul = max(128, eff_mag[base + s] + B_abs + 160)
                with _ctx(p_mul):
                    prod = mpfr(acc, p_mul) * mpfr(y_pow[s], p_mul)
                acc = prod + blk
            else:
                acc = blk
    return acc, M + 1


def compute_pi_non_circular(H: list[mpz], U: list[mpz], D: int, n_terms: int) -> None:
    H_rev = list(reversed(H))
    dH_rev = [mpz(m) * H_rev[m] for m in range(1, len(H_rev))]
    U_rev = list(reversed(U))

    digits_per_term = math.pi * math.sqrt(D) / math.log(10) - math.log10(1728)
    target_dps = int(math.ceil(digits_per_term * n_terms)) + 120
    target_bits = int(math.ceil(target_dps * math.log2(10))) + 192
    b_term = max(1, int(math.floor(digits_per_term * math.log2(10))))

    t0 = time.perf_counter()

    # 1. Initial Viète estimate y_0 = -1 / c_{h-1} (100% pi-free)
    c_lead = H_rev[1]
    b_y = max(1, c_lead.bit_length() - 2)
    init_bits = min(target_bits, max(256, b_y))
    with _ctx(init_bits):
        y = mpfr(-1) / mpfr(c_lead)
    b_y = max(1, int(math.floor(-float(gmpy2.log2(abs(y))))))

    newton_iters = 0
    M_H_max = 0
    for _ in range(30):
        val, m_used = eval_poly_adaptive(H_rev, y, b_y, init_bits)
        M_H_max = max(M_H_max, m_used)
        dval, _ = eval_poly_adaptive(dH_rev, y, b_y, max(128, init_bits - b_y))
        newton_iters += 1
        with _ctx(init_bits):
            step = val / dval
            y = mpfr(y, init_bits) - step
            if abs(step) <= gmpy2.div_2exp(abs(y), init_bits // 2 + 16):
                break

    # 2. Newton-Raphson precision doubling
    cur_bits = init_bits
    while cur_bits < target_bits:
        prev_bits = cur_bits
        cur_bits = min(target_bits, prev_bits * 2 - 256)
        for _ in range(2):
            val, m_used = eval_poly_adaptive(H_rev, y, b_y, cur_bits)
            M_H_max = max(M_H_max, m_used)
            dval, _ = eval_poly_adaptive(dH_rev, y, b_y, max(128, cur_bits - prev_bits - b_y + 128))
            newton_iters += 1
            with _ctx(cur_bits):
                step = val / dval
                y = mpfr(y, cur_bits) - step
                if abs(step) <= gmpy2.div_2exp(abs(y), cur_bits // 2 - 32):
                    break
    t_newt = time.perf_counter() - t0

    # 3. Reciprocal constants A_tilde, B_tilde
    t1 = time.perf_counter()
    b_u0 = U_rev[0].bit_length()
    dH_final, _ = eval_poly_adaptive(dH_rev, y, b_y, max(128, target_bits - b_y))
    U_final, M_U = eval_poly_adaptive(U_rev, y, b_y, max(128, target_bits - b_u0))
    with _ctx(target_bits):
        y = mpfr(y, target_bits)
        inv_J = y * y * y
        u = U_final / (-y * dH_final)
        B_tilde = gmpy2.sqrt(mpz(D) * (mpfr(1) - mpz(1728) * inv_J))
        A_tilde = (-inv_J * u) / (mpz(36) * B_tilde)
    t_const = time.perf_counter() - t1

    # 4. Adaptive-precision series summation
    t2 = time.perf_counter()
    with _ctx(target_bits):
        total = +A_tilde
        coeff = mpfr(1, target_bits)

    for n in range(1, n_terms):
        p_n = max(128, target_bits - n * b_term + 192)
        num = mpz(8) * (6 * n - 5) * (6 * n - 3) * (6 * n - 1)
        den = mpz(n) ** 3
        with _ctx(p_n):
            coeff = (mpfr(coeff, p_n) * num / den) * mpfr(inv_J, p_n)
            term = (mpfr(A_tilde, p_n) + mpfr(B_tilde, p_n) * n) * coeff
        with _ctx(target_bits):
            total += term

    with _ctx(target_bits):
        pi_est = mpfr(1) / total
    t_sum = time.perf_counter() - t2
    t_tot = t_newt + t_const + t_sum

    # Independent verification against MPFR const_pi()
    with _ctx(target_bits):
        pi_ref = gmpy2.const_pi()
        err = abs(pi_est - pi_ref)
        exact_digits = float(-gmpy2.log10(err)) if err > 0 else float(target_dps)

    print(f"\n=== Non-circular evaluation (D = {D:,}, n = {n_terms} terms) ===".replace(",", " "))
    print(f"  Truncation      : {M_H_max}/{len(H_rev)} coeffs of H | {M_U}/{len(U_rev)} coeffs of U")
    print(f"  Newton ({newton_iters} it.) : {t_newt * 1000:8.2f} ms")
    print(f"  Constants A~,B~ : {t_const * 1000:8.2f} ms")
    print(f"  Summation       : {t_sum * 1000:8.2f} ms")
    print(f"  Total (pi-free) : {t_tot * 1000:8.2f} ms")
    print(f"  Verified digits : {exact_digits:,.2f}".replace(",", " "))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the certified D=1062350083 series for 1/pi.")
    parser.add_argument("--terms", type=int, default=6, help="Number of series terms (23 -> >1M digits).")
    parser.add_argument("--H", default="data/H_1062350083.txt.gz", help="Path to H_1062350083.txt.gz")
    parser.add_argument("--U", default="data/U_1062350083.txt.gz", help="Path to U_1062350083.txt.gz")
    parser.add_argument(
        "--release-base-url",
        default=None,
        help="Optional GitHub Release base URL to auto-download missing files.",
    )
    args = parser.parse_args()

    if args.release_base_url:
        base = args.release_base_url.rstrip("/")
        download_if_missing(args.H, f"{base}/H_1062350083.txt.gz")
        download_if_missing(args.U, f"{base}/U_1062350083.txt.gz")

    H = load_verified_poly(args.H, "H", EXPECTED_SHA256["H"])
    U = load_verified_poly(args.U, "U", EXPECTED_SHA256["U"])
    compute_pi_non_circular(H, U, D_DEFAULT, args.terms)


if __name__ == "__main__":
    main()
