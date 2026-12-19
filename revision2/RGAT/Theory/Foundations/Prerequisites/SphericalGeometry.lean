import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Tactic.FieldSimp

/-! SI S10–S11. Oriented first variations on a hemisphere and the local choice of lift. -/

noncomputable section
namespace RGAT.Theory.Foundations.Prerequisites.SphericalGeometry
open Real Filter
open scoped RealInnerProductSpace Topology
variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {q : ℝ → V} {v r : V} {t : ℝ}

/-- Half the square of twice the spherical angle.
helper-proof
paper-definition
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.energy
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
def energy (q r : V) : ℝ := 2 * arccos ⟪q,r⟫ ^ 2

/-- The oriented log map including the diagonal, where the projected vector vanishes.
helper-proof
paper-definition
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.sphericalLog
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
def sphericalLog (q r : V) : V :=
  (arccos ⟪q,r⟫ / sin (arccos ⟪q,r⟫)) • (r - ⟪q,r⟫ • q)

/-- Jordan's inequality controls squared angle by the dot-product deficit.
helper-proof
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.angle_bound
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem angle_bound {u : ℝ} (h : |u| ≤ 1) :
    2 * arccos u ^ 2 ≤ π ^ 2 * (1 - u) := by
  let a := arccos u / 2
  have ha : 0 ≤ a := div_nonneg (arccos_nonneg _) (by norm_num)
  have hj := Real.mul_le_sin ha (by unfold a; linarith [arccos_le_pi u])
  have hl : arccos u ≤ π * sin a := by
    rw [div_mul_eq_mul_div, div_le_iff₀ pi_pos] at hj
    unfold a at *
    linarith
  have hc : cos (2 * a) = u := by
    rw [show 2*a = arccos u by unfold a; ring]
    exact cos_arccos (abs_le.mp h).1 (abs_le.mp h).2
  rw [cos_two_mul] at hc
  have hs : 1 - u = 2 * sin a ^ 2 := by nlinarith [sin_sq_add_cos_sq a]
  rw [hs]
  nlinarith [pow_le_pow_left₀ (arccos_nonneg _) hl 2]

/-- A unit-speed constraint is unnecessary, since every unit curve has tangent velocity.
helper-proof
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.tangent_velocity
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem tangent_velocity (hq : ∀ x, ‖q x‖ = 1) (hd : HasDerivAt q v t) :
    ⟪v,q t⟫ = 0 := by
  have d := hd.inner ℝ hd
  have hz : HasDerivAt (fun x => ⟪q x, q x⟫) 0 t := by
    simpa only [real_inner_self_eq_norm_sq, hq, one_pow] using (hasDerivAt_const t (1:ℝ))
  have e := d.unique hz
  rw [real_inner_comm v] at e
  linarith

/-- The log map belongs to the tangent space.
helper-proof
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.log_tangent
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem log_tangent {x : V} (hx : ‖x‖ = 1) (y : V) : ⟪x, sphericalLog x y⟫ = 0 := by
  simp [sphericalLog, inner_smul_right, inner_sub_right, hx]

/-- Along a curve touching the unit upper bound the squared angle has zero derivative.
helper-proof
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.diagonal
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem diagonal {u : ℝ → ℝ} (hu : ∀ x, |u x| ≤ 1) (he : u t = 1)
    (hd : HasDerivAt u 0 t) : HasDerivAt (fun x => 2 * arccos (u x)^2) 0 t := by
  rw [hasDerivAt_iff_isLittleO] at hd ⊢
  refine Asymptotics.IsBigO.trans_isLittleO (Asymptotics.IsBigO.of_bound (π ^ 2) ?_) hd
  apply Eventually.of_forall
  intro x
  simp only [he, arccos_one, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
    mul_zero, smul_zero, sub_zero, Real.norm_eq_abs]
  rw [abs_of_nonneg (by positivity : 0 ≤ 2 * arccos (u x)^2),
    abs_of_nonpos (sub_nonpos.mpr (abs_le.mp (hu x)).2), neg_sub]
  exact angle_bound (hu x)

/-- Oriented first variation for every unit curve away from the antipode.
paper-proof
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.energy_derivative
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem energy_derivative (hq : ∀ x, ‖q x‖ = 1) (hd : HasDerivAt q v t)
    (hr : ‖r‖ = 1) (hcut : -1 < ⟪q t,r⟫) :
    HasDerivAt (fun x => energy (q x) r) ⟪v, (-4:ℝ) • sphericalLog (q t) r⟫ t := by
  have hu (x : ℝ) : |⟪q x,r⟫| ≤ 1 := by
    simpa [hq, hr] using abs_real_inner_div_norm_mul_norm_le_one (q x) r
  have du : HasDerivAt (fun x => ⟪q x,r⟫) ⟪v,r⟫ t := by
    simpa using hd.inner ℝ (hasDerivAt_const t r)
  by_cases he : ⟪q t,r⟫ = 1
  · have eq : q t = r := by
      apply sub_eq_zero.mp
      apply norm_eq_zero.mp
      have e := real_inner_eq_norm_mul_self_add_norm_mul_self_sub_norm_sub_mul_self_div_two (q t) r
      rw [he,hq,hr] at e
      nlinarith
    subst r
    rw [tangent_velocity hq hd] at du
    rw [show ⟪v, (-4:ℝ) • sphericalLog (q t) (q t)⟫ = 0 by
      simp [sphericalLog, hr]]
    exact diagonal hu he du
  · convert (((hasDerivAt_arccos hcut.ne' he).comp t du).pow 2).const_mul 2 using 1
    simp [sphericalLog, inner_smul_right, inner_sub_right, tangent_velocity hq hd,
      sin_arccos]
    ring

/-- A fixed nearest lift agrees locally with the projective energy away
from the sign seam. The equality transfers first variations along the curve.
helper-proof
Ledger: Theory.Foundations.Prerequisites.SphericalGeometry.projective_lift
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem projective_lift (hd : ContinuousAt q t) (h : ⟪q t,r⟫ ≠ 0) :
    (fun x => 2 * arccos |⟪q x,r⟫| ^ 2) =ᶠ[𝓝 t]
      (fun x => energy (q x) (if 0 < ⟪q t,r⟫ then r else -r)) := by
  have hc : ContinuousAt (fun x => ⟪q x,r⟫) t := hd.inner continuousAt_const
  rcases lt_or_gt_of_ne h with hn | hp
  · filter_upwards [hc.eventually (gt_mem_nhds hn)] with x hx
    simp only [energy, if_neg hn.not_gt, inner_neg_right, abs_of_neg (show ⟪q x,r⟫ < 0 from hx)]
  · filter_upwards [hc.eventually (lt_mem_nhds hp)] with x hx
    simp only [energy, if_pos hp, abs_of_pos (show 0 < ⟪q x,r⟫ from hx)]

end RGAT.Theory.Foundations.Prerequisites.SphericalGeometry
