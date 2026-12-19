import RGAT.Theory.Foundations.Bridge
import RGAT.Theory.Foundations.Diffusion
import RGAT.Theory.Foundations.Alignment.Definitions
import Mathlib.Analysis.Normed.Algebra.QuaternionExponential

/-! The revised article and supplement use two equivalent realizations of the
projective score. Identify the ambient spherical and tangent formulas on
actual quaternion exponentials, before applying either the exact bridge or
a change of gauge. These forward identities also hold at a tie between lifts. -/

namespace RGAT.Theory.Foundations.Spin
open NormedSpace
open scoped Quaternion RealInnerProductSpace
open RGAT.Theory.Foundations.Prerequisites.Gibbs

/-- The scalar coefficient of the imaginary part extends at zero because
the zero vector annihilates that coefficient.
helper-proof
Ledger: Theory.Foundations.Spin.exp_sinc
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem exp_sinc (u : ℍ) (hu : u.re = 0) :
    exp u = ↑(Real.cos ‖u‖) + Real.sinc ‖u‖ • u := by
  rw [Quaternion.exp_of_re_eq_zero u hu]
  by_cases h : u = 0
  · simp [h]
  · rw [Real.sinc_of_ne_zero (norm_ne_zero_iff.mpr h)]

/-- The scalar rotor formula is exactly the spherical inner product of
the two Hamilton exponentials. No log-coordinate inversion is required.
helper-proof
Ledger: Theory.Foundations.Spin.exp_inner
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem exp_inner (u v : ℍ) (hu : u.re = 0) (hv : v.re = 0) :
    ⟪exp u,exp v⟫ = Bridge.rotorDot u v := by
  rw [exp_sinc u hu, exp_sinc v hv, Bridge.rotorDot, inner_add_left,
    inner_add_right, inner_add_right, real_inner_smul_left, real_inner_smul_left,
    real_inner_smul_right, real_inner_smul_right]
  simp [Quaternion.inner_def, hu, hv]
  ring

/-- Commuting diagram from imaginary generators through the group to
the projective energy used in Gibbs attention.
helper-proof
Ledger: Theory.Foundations.Spin.exp_distance
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
theorem exp_distance (u v : ℍ) (hu : u.re = 0) (hv : v.re = 0) :
    Alignment.distance (exp u) (exp v) = Bridge.distance u v := by
  rw [Alignment.distance, exp_inner u v hu hv, Bridge.distance]

variable {I : Type} [Fintype I]

/-- Exact transport on Spin(3) in both directions. The equality includes zero
generators, both spherical lifts and pairs on opposite sides of the cut.
helper-proof
Ledger: Theory.Foundations.Spin.exp_bridge
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
theorem exp_bridge (T τ : ℝ) (u : ℍ) (k : I → ℍ)
    (hu : u.re = 0) (hk : ∀ i, (k i).re = 0) :
    let g := fun i => -Alignment.distance (exp u) (exp (k i)) ^ 2 / (2*T)
    let x := fun i => ⟪u,k i⟫ / τ
    let b := fun i => Bridge.adjustment T τ u (k i)
    mass g = mass (fun i => x i + b i) ∧ mass (fun i => g i - b i) = mass x := by
  dsimp only
  simp_rw [fun i => exp_distance u (k i) hu (hk i)]
  exact Bridge.exactBridge T τ u k

/-- Left multiplication by a unit quaternion preserves the actual rotation
angle, via real polarization and multiplicativity of the quaternion norm.
helper-proof
Ledger: Theory.Foundations.Spin.left_gauge
Paper: docs/tex/si_rgat_paper.tex#thm:gauge-equiv
-/
theorem left_gauge (g q k : ℍ) (hg : ‖g‖ = 1) :
    Alignment.distance (g*q) (g*k) = Alignment.distance q k := by
  have hi : ⟪g*q,g*k⟫ = ⟪q,k⟫ := by
    rw [real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two,
      real_inner_eq_norm_add_mul_self_sub_norm_mul_self_sub_norm_mul_self_div_two,
      ← mul_add]
    simp only [norm_mul, hg, one_mul]
  rw [Alignment.distance, hi, Alignment.distance]

/-- S9 on the natural Spin(3) action with any linear representation on values.
The output identity holds independently of the norm of the value action.
helper-proof
Ledger: Theory.Foundations.Spin.read_gauge
Paper: docs/tex/si_rgat_paper.tex#thm:gauge-equiv
-/
theorem read_gauge {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g q : ℍ) (hg : ‖g‖ = 1) (k : I → ℍ) (v : I → V) (L : V →ₗ[ℝ] V) (τ : ℝ) :
    Diffusion.read (fun i => -Alignment.distance (g*q) (g*k i) ^ 2 / (2*τ))
        (fun i => L (v i)) =
      L (Diffusion.read (fun i => -Alignment.distance q (k i) ^ 2 / (2*τ)) v) := by
  simp only [fun i => left_gauge g q (k i) hg, Diffusion.read, map_sum, map_smul]

end RGAT.Theory.Foundations.Spin
