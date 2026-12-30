# Non-Circular Algebraic Construction of High-Convergence Ramanujan–Borwein Series for 1/π
[![DOI](https://zenodo.org/badge/github/1517899089.svg)](https://doi.org/10.5281/zenodo.25787793)

Code, unconditionally certified polynomials, and LaTeX preprint accompanying the paper:

> **Non-Circular Algebraic Construction and Fast Reciprocal Evaluation of High-Convergence Ramanujan–Borwein Series for $1/\pi$**  
> Illiès Aknazzay (December 2026)

## Highlights

- **+44,466.85 decimal digits per term** from the fundamental imaginary quadratic discriminant $D = 1\,062\,350\,083$ ($h(-D) = 1978$, independently verified by exhaustive enumeration of reduced binary quadratic forms).
- **100% non-circular algebraic construction:** extracts both the Weber class polynomial $H_{-D}^{\gamma_2}(X) \in \mathbb{Z}[X]$ and the integral companion polynomial $U_{-D}(X) \in 3\mathbb{Z}[X]$ via rational $\ell$-torsion Vélu cycles and finite-field de Rham cohomology $H^1_{\mathrm{dR}}(E/\mathbb{F}_p)$ — with zero rational reconstruction and zero dependence on $\pi$ or $\mathbb{C}$.
- **Unconditionally certified CRT reconstruction:** $6\,064$ primes ($p_{\max} = 5\,076\,882\,653$, $\log_2 M \ge 183\,113\text{ bits}$) computed in **185.52 s** on a single NVIDIA A100 GPU, exceeding the proved analytic height bounds $\log_2(2B_H) = 84\,326\text{ bits}$ and $\log_2(2B_U) = 182\,828\text{ bits}$ by $+98\,787$ and $+285\text{ bits}$, respectively.
- **Over 1,000,000 exact digits of $\pi$ in 23 terms (2.33 s):** using a reciprocal reformulation in $y = \gamma_2^{-1}$ that exploits the $14\,543.68$-digit spectral gap to truncate degree-$1978$ polynomial evaluations to $M_H \ll h$ terms ($203\times$ speedup over full-degree Horner).

## Benchmarks ($D = 1\,062\,350\,083$)

Measured on Intel Xeon @ 2.20 GHz (12 logical cores) with `gmpy2 2.3.2` / `GMP 6.3.0` / `MPFR 4.2.2`:

| Terms $n$ | Exact digits of $\pi$ | Coeffs used ($M_H / 1979$) | Ours (ms) | MPFR uncached (ms) | Chudnovsky BS (ms) | $n_{\text{Chud}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 44,462.50 | 5 | 13.72 | 12.72 | 10.47 | 3,137 |
| 2 | 88,929.45 | 8 | 36.51 | 36.38 | 24.93 | 6,273 |
| 6 | 266,797.06 | 20 | 238.03 | 187.15 | 100.76 | 18,815 |
| 12 | 533,598.32 | 38 | 723.12 | 430.18 | 229.06 | 37,628 |
| 23 | 1,022,733.84 | 71 | 2,331.53 | 968.60 | 504.87 | 72,119 |

## Certified Polynomial Artifacts (Release `v1.0.0`)

Because the exact degree-$1978$ integer polynomials total ~70 MB compressed, they are hosted as [GitHub Release `v1.0.0`](https://github.com/Pycode80/ramanujan-borwein-pi/releases/tag/v1.0.0) assets rather than inside the Git tree.

| File | Degree | Compressed size | Uncompressed SHA-256 (newline-separated decimal coefficients) |
| :--- | ---: | ---: | :--- |
| `H_1062350083.txt.gz` | 1978 | 20.96 MB | `8261fa54c08f871d9a6be873699e58c7e6f14a5ce6fd0b5a86dcc403a737558e` |
| `U_1062350083.txt.gz` | 1977 | 48.49 MB | `4056eb00c0ea29c10588f684e046b3a20d297ab988ffc4c70947f8db172aa28a` |

## Quickstart: Independent Verification

```bash
git clone [https://github.com/](https://github.com/)Pycode80/ramanujan-borwein-pi.git
cd ramanujan-borwein-pi
pip install -r requirements.txt

# Auto-download certified polynomials from Release v1.0.0, verify SHA-256, and compute >1M digits of pi in 23 terms:
python src/verify_pi.py \
  --terms 23 \
  --release-base-url [https://github.com/](https://github.com/)Pycode80/ramanujan-borwein-pi/releases/download/v1.0.0


@misc{Aknazzay2026,
  author       = {Illi\`es Aknazzay},
  title        = {Non-Circular Algebraic Construction and Fast Reciprocal Evaluation of High-Convergence Ramanujan--Borwein Series for $1/\pi$},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25787793},
  howpublished = {\url{https://github.com/Pycode80/ramanujan-borwein-pi}}
}
