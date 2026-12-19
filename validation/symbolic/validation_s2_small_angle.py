#!/usr/bin/env python3
"""
Symbolic Validation: SI Lemma S2 — Small-angle Distance Expansion

Validates that for small generators u, v with norm <= ε:
    d_geo(exp(u), exp(v))^2 = 4||u - v||^2 + O(ε^4)

This is the local flatness statement used throughout the paper: at sufficiently
small angles, quaternion geometry agrees with the flat quadratic form up to
fourth-order error.

Reference: docs/tex/si_rgat_paper.tex, Lemma S2 (both editions).
"""
import sympy as sp
from sympy import Symbol, symbols, simplify, cos, sin, acos, sqrt, series

def test_small_angle_expansion():
    print("=" * 65)
    print("  SI LEMMA S2: SMALL-ANGLE DISTANCE EXPANSION")
    print("=" * 65)

    # Introduce a scalar t so the small-angle regime becomes a Taylor expansion
    # around t = 0 in the Lie algebra coordinates.
    t = Symbol('t', real=True) # Scaling parameter (represents epsilon)

    # Generator coordinates in the Lie algebra.
    u1, u2, u3 = symbols('u1 u2 u3', real=True)
    v1, v2, v3 = symbols('v1 v2 v3', real=True)

    # Leading Euclidean term predicted by the lemma.
    euclidean_dist_sq = (u1 - v1)**2 + (u2 - v2)**2 + (u3 - v3)**2

    print("\n[1/3] Defining Rotor Exponentials...")

    # Exponential map for a pure-vector quaternion.
    def quat_exp(vx, vy, vz, scale):
        # Apply the small-angle scale inside the exponential.
        vx, vy, vz = vx*scale, vy*scale, vz*scale
        theta_sq = vx**2 + vy**2 + vz**2
        theta = sqrt(theta_sq)

        w = cos(theta)
        s = sin(theta) / theta # sinc(theta)

        # SymPy handles the theta -> 0 limit when the series is expanded.
        return (w, s*vx, s*vy, s*vz)

    # Rotor-valued curves q(t) = exp(tu), k(t) = exp(tv).
    q = quat_exp(u1, u2, u3, t)
    k = quat_exp(v1, v2, v3, t)

    print("   q(t) = exp(t*u)")
    print("   k(t) = exp(t*v)")

    print("\n[2/3] Computing Geodesic Distance Expansion...")

    # The geodesic distance depends on the quaternion inner product.
    inner = sum(a*b for a, b in zip(q, k))

    # Near t = 0 the inner product stays close to 1, so the absolute value does
    # not affect the local expansion.
    s_series = series(inner, t, 0, 5).removeO()
    print(f"   <q, k> approx = {s_series}")

    # Expand in the scalar defect before substituting six coordinates.
    # z = 1 - <q,k> starts at t², so the omitted z³ terms start at t⁶.
    # The square removes the branch singularity at z = 0.
    z = Symbol('z', nonnegative=True)
    defect = sp.Poly((1 - s_series).expand(), t)
    assert defect.nth(0) == defect.nth(1) == 0
    kernel = series(4 * acos(1 - z)**2, z, 0, 3).removeO()
    composed = sp.Poly(kernel.subs(z, defect.as_expr()), t)
    d_geo_expansion = sum(composed.nth(i) * t**i for i in range(5))

    print(f"   d_geo^2 expansion = {d_geo_expansion}")

    print("\n[3/3] Verifying S2 Identity...")

    # Flat reference model after scaling by t.
    target_euclidean = 4 * t**2 * euclidean_dist_sq

    diff = (d_geo_expansion - target_euclidean).expand()
    print(f"   Difference (d_geo^2 - 4||u-v||^2) = {diff}")

    # An O(t^4) remainder means every coefficient below degree 4 vanishes.
    residual = sp.Poly(diff, t)
    coeffs = [residual.nth(i) for i in range(4)]

    if all(simplify(c) == 0 for c in coeffs):
        print("   SUCCESS: Leading terms match. Error is O(t^4).")
        print("   d_geo(q, k)^2 = 4||u-v||^2 + O(ε^4) confirmed.")
    else:
        print("   FAILURE: Lower order terms found in difference.")
        print(f"   Coeffs [0-3]: {coeffs}")
        assert False, "Expansion mismatch"

    print("\n" + "=" * 65)
    print("  LEMMA S2 VALIDATION COMPLETE")
    print("=" * 65)

if __name__ == "__main__":
    test_small_angle_expansion()
