import RGAT.Theory.Foundations.Alignment.Definitions
import RGAT.Theory.Foundations.Prerequisites.SphericalGeometry
import Mathlib.Tactic.Module

/-! S1, S10 and S11 of the revised Supplementary Information.
The absolute dot defines the global objective. The differential and flow
choose the positive representative on one open hemisphere. -/
noncomputable section
namespace RGAT.Theory.Foundations.Alignment
open Real Filter RGAT.Theory.Foundations.Prerequisites.SphericalGeometry
open scoped RealInnerProductSpace Topology
variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {x y r u : V} {a t : ℝ}

/-- S1. Physical angle is invariant under either independent sign flip.
paper-proof
Ledger: Theory.Foundations.Alignment.sign_invariance
Paper: docs/tex/si_rgat_paper.tex#lem:sign-invariance
-/
theorem sign_invariance (q k : V) :
    distance (-q) k = distance q k ∧ distance q (-k) = distance q k := by
  simp [distance, inner_neg_left, inner_neg_right]

/-- Unit vectors attaining inner product one coincide.
helper-proof
Ledger: Theory.Foundations.Alignment.unit_eq
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem unit_eq (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (h : ⟪x,y⟫ = 1) : x = y := by
  apply sub_eq_zero.mp
  apply norm_eq_zero.mp
  nlinarith [norm_sub_sq_real x y]

/-- The two representatives of the target have vanishing objective.
helper-proof
Ledger: Theory.Foundations.Alignment.zero_iff
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem zero_iff (hx : ‖x‖ = 1) (hr : ‖r‖ = 1) :
    objective x r = 0 ↔ x = r ∨ x = -r := by
  have bound : |⟪x,r⟫| ≤ 1 := by simpa [hx,hr] using abs_real_inner_le_norm x r
  constructor
  · intro h
    unfold objective distance at h
    have hz : arccos |⟪x,r⟫| = 0 := by nlinarith
    have he := le_antisymm bound (arccos_eq_zero.mp hz)
    rcases le_total 0 ⟪x,r⟫ with hp | hn
    · left
      exact unit_eq hx hr ((abs_of_nonneg hp).symm.trans he)
    · right
      exact unit_eq hx (by simpa using hr)
        (by rw [inner_neg_right, ← abs_of_nonpos hn]; exact he)
  · rintro (rfl | rfl)
    · simp [objective, distance, hr]
    · simp [objective, distance, hr, inner_neg_left]

/-- S10. The set of unit minimizers is one projective point.
helper-proof
Ledger: Theory.Foundations.Alignment.minimizers
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem minimizers (hx : ‖x‖ = 1) (hr : ‖r‖ = 1) :
    IsMinOn (fun q => objective q r) {q : V | ‖q‖ = 1} x ↔ x = r ∨ x = -r := by
  rw [isMinOn_iff, ← zero_iff hx hr]
  have hn (z : V) : 0 ≤ objective z r := by unfold objective; positivity
  constructor
  · intro h
    exact le_antisymm ((h r hr).trans_eq ((zero_iff hr hr).mpr (Or.inl rfl))) (hn _)
  · intro h z _
    exact h.trans_le (hn _)

/-- S10. The projected gradient represents every unit-curve first variation
on the positive chart, including the coincidence point.
paper-proof
Ledger: Theory.Foundations.Alignment.alignment_gradient
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
-/
theorem alignment_gradient {q : ℝ → V} {v : V} (hq : ∀ s, ‖q s‖ = 1)
    (hd : HasDerivAt q v t) (hr : ‖r‖ = 1) (hp : 0 < ⟪q t,r⟫) :
    ⟪q t, (-4:ℝ) • sphericalLog (q t) r⟫ = 0 ∧
    HasDerivAt (fun s => objective (q s) r) ⟪v, (-4:ℝ) • sphericalLog (q t) r⟫ t := by
  refine ⟨by rw [inner_smul_right, log_tangent (hq t), mul_zero], ?_⟩
  apply (energy_derivative hq hd hr (by linarith)).congr_of_eventuallyEq
  have h := projective_lift hd.continuousAt hp.ne'
  rw [if_pos hp] at h
  filter_upwards [h] with s hs
  change 2 * arccos |⟪q s,r⟫| ^ 2 = energy (q s) r at hs
  unfold objective distance
  rw [← hs]
  ring

/-- Resolve the starting angle into its target and orthogonal components.
The endpoint case permits a zero transverse vector.
helper-proof
Ledger: Theory.Foundations.Alignment.frame
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem frame (hx : ‖x‖ = 1) (hr : ‖r‖ = 1) (hp : 0 < ⟪x,r⟫) :
    ∃ u : V, ⟪u,r⟫ = 0 ∧ (‖u‖ = 1 ∨ arccos ⟪x,r⟫ = 0) ∧
      arc r u (arccos ⟪x,r⟫) = x := by
  let b := arccos ⟪x,r⟫
  have hc : cos b = ⟪x,r⟫ := cos_arccos (by linarith) (real_inner_le_one_of_norm_eq_one hx hr)
  rcases (arccos_nonneg ⟪x,r⟫).eq_or_lt with h | h
  · have e : x = r := unit_eq hx hr (by rw [← hc, show b = 0 from h.symm, cos_zero])
    exact ⟨0, by simp, Or.inr h.symm, by simp [arc, e, hr]⟩
  have hs : 0 < sin b := sin_pos_of_pos_of_lt_pi h (arccos_lt_pi.mpr (by linarith))
  refine ⟨(sin b)⁻¹ • (x - cos b • r), ?_, Or.inl ?_, ?_⟩
  · simp [real_inner_smul_left, inner_sub_left, hr, hc]
  · have hn : ‖x - cos b • r‖ = sin b := by
      have eq := norm_sub_sq_real x (cos b • r)
      rw [inner_smul_right, norm_smul, hr, hx, mul_one, Real.norm_eq_abs, sq_abs, ← hc] at eq
      nlinarith [sin_sq_add_cos_sq b, norm_nonneg (x - cos b • r)]
    rw [norm_smul, hn, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hs), inv_mul_cancel₀ hs.ne']
  · change cos b • r + sin b • ((sin b)⁻¹ • (x - cos b • r)) = x
    rw [smul_smul, mul_inv_cancel₀ hs.ne', one_smul, add_sub_cancel]

/-- The phase solves the scalar decay equation exactly.
helper-proof
Ledger: Theory.Foundations.Alignment.phase_deriv
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem phase_deriv (a t : ℝ) : HasDerivAt (phase a) (-4 * phase a t) t := by
  convert ((hasDerivAt_id' t).const_mul (-4)).exp.const_mul a using 1
  unfold phase
  ring

/-- The positive hemisphere is invariant under phase decay.
helper-proof
Ledger: Theory.Foundations.Alignment.phase_bounds
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem phase_bounds (ha : 0 ≤ a) (hb : a < π / 2) (ht : 0 ≤ t) :
    0 ≤ phase a t ∧ phase a t ≤ a ∧ 0 < cos (phase a t) := by
  have hn : 0 ≤ phase a t := mul_nonneg ha (exp_pos _).le
  have h : phase a t ≤ a := mul_le_of_le_one_right ha (exp_le_one_iff.mpr (by linarith))
  exact ⟨hn, h, cos_pos_of_mem_Ioo ⟨by linarith [pi_pos], h.trans_lt hb⟩⟩

/-- The great-circle trajectory is a solution of the negative-gradient ODE.
helper-proof
Ledger: Theory.Foundations.Alignment.arc_derivative
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem arc_derivative (hr : ‖r‖ = 1) (hu : ⟪u,r⟫ = 0)
    (ha : 0 ≤ a) (hb : a < π / 2) (ht : 0 ≤ t) :
    HasDerivAt (fun s => arc r u (phase a s))
      ((4:ℝ) • sphericalLog (arc r u (phase a t)) r) t := by
  obtain ⟨hn,hle,hp⟩ := phase_bounds ha hb ht
  have he : ⟪arc r u (phase a t),r⟫ = cos (phase a t) := by
    simp [arc, inner_add_left, real_inner_smul_left, hr, hu]
  have hd := phase_deriv a t
  convert (hd.cos.smul_const r).add (hd.sin.smul_const u) using 1
  rw [sphericalLog, he, arccos_cos hn (by linarith)]
  unfold arc
  rcases hn.eq_or_lt with hz | hz
  · simp [← hz]
  have hs := sin_pos_of_pos_of_lt_pi hz (by linarith)
  generalize phase a t = b at *
  have key : r - cos b • (cos b • r + sin b • u) =
      sin b • (sin b • r - cos b • u) := by
    calc
      _ = (1 - cos b ^ 2) • r - (cos b * sin b) • u := by module
      _ = _ := by rw [show 1 - cos b^2 = sin b^2 by linarith [sin_sq_add_cos_sq b]]; module
  rw [key, smul_smul (b / sin b), div_mul_cancel₀ _ hs.ne']
  module

/-- The closed-form solution reaches its chosen lift in the limit.
helper-proof
Ledger: Theory.Foundations.Alignment.arc_limit
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem arc_limit (a : ℝ) (r u : V) :
    Tendsto (fun t => arc r u (phase a t)) atTop (𝓝 r) := by
  have hd : Tendsto (fun t : ℝ => -4 * t) atTop atBot :=
    (tendsto_const_mul_atBot_of_neg (by norm_num : (-4:ℝ) < 0)).mpr tendsto_id
  have hp : Tendsto (phase a) atTop (𝓝 0) := by
    simpa only [phase, mul_zero, Function.comp_def] using
      (tendsto_exp_atBot.comp hd).const_mul a
  simpa [arc, Function.comp_def] using (((continuous_cos.tendsto 0).comp hp).smul (tendsto_const_nhds (x := r))).add
    (((continuous_sin.tendsto 0).comp hp).smul (tendsto_const_nhds (x := u)))

/-- Orthonormal great circles are locally distance preserving for the round metric.
helper-proof
Ledger: Theory.Foundations.Alignment.arc_inner
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem arc_inner (hr : ‖r‖ = 1) (hu : ‖u‖ = 1) (ho : ⟪u,r⟫ = 0) (a b : ℝ) :
    ⟪arc r u a, arc r u b⟫ = cos (a-b) := by
  simp [arc, inner_add_left, inner_add_right, real_inner_smul_left, inner_smul_right,
    hr, hu, ho, show ⟪r,u⟫ = 0 from (real_inner_comm u r).trans ho, cos_sub]
  ring

/-- S11. For every initial query in the positive hemisphere a negative-gradient
trajectory exists for all nonnegative time. It stays on the sphere, follows the
short great-circle arc at exponentially shrinking angle and converges to its lift.
paper-proof
Ledger: Theory.Foundations.Alignment.alignment_flow
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem alignment_flow (hx : ‖x‖ = 1) (hr : ‖r‖ = 1) (hp : 0 < ⟪x,r⟫) :
    ∃ u : V, ⟪u,r⟫ = 0 ∧ (‖u‖ = 1 ∨ x = r) ∧
      let a := arccos ⟪x,r⟫
      let q := fun t => arc r u (phase a t)
      q 0 = x ∧ Tendsto q atTop (𝓝 r) ∧
      ∀ t, 0 ≤ t → ‖q t‖ = 1 ∧ 0 < ⟪q t,r⟫ ∧ distance (q t) r = 2 * phase a t ∧
        HasDerivAt q ((4:ℝ) • sphericalLog (q t) r) t := by
  obtain ⟨u, ho, hu, hi⟩ := frame hx hr hp
  refine ⟨u, ho, hu.imp_right ?_, ?_⟩
  · intro h
    simpa [h, arc, eq_comm] using hi
  let a := arccos ⟪x,r⟫
  have ha : 0 ≤ a := arccos_nonneg _
  have hb : a < π / 2 := arccos_lt_pi_div_two.mpr hp
  refine ⟨by simpa [phase] using hi, arc_limit _ _ _, ?_⟩
  intro t ht
  obtain ⟨hn, hle, hpos⟩ := phase_bounds ha hb ht
  have he : ⟪arc r u (phase a t),r⟫ = cos (phase a t) := by
    simp [arc, inner_add_left, real_inner_smul_left, hr, ho]
  refine ⟨?_, he.symm ▸ hpos, ?_, arc_derivative hr ho ha hb ht⟩
  · rcases hu with hu | hz
    · have heq := arc_inner hr hu ho (phase a t) (phase a t)
      rw [real_inner_self_eq_norm_sq, sub_self, cos_zero] at heq
      change ‖arc r u (phase a t)‖ = 1
      nlinarith [norm_nonneg (arc r u (phase a t))]
    · simp [phase, arc, hz, hr]
  · change 2 * arccos |⟪arc r u (phase a t),r⟫| = 2 * phase a t
    rw [he, abs_of_pos hpos, arccos_cos hn (by linarith)]

/-- Concavity of sine orders the log-map multipliers as the dot increases.
Lean's zero denominator convention at coincidence is harmless here.
helper-proof
Ledger: Theory.Foundations.Alignment.multiplier
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem multiplier {s z : ℝ} (hs : 0 < s) (hle : s ≤ z) :
    arccos z / sin (arccos z) ≤ arccos s / sin (arccos s) := by
  have ha : arccos z ≤ arccos s := antitone_arccos hle
  have hb : arccos s < π := arccos_lt_pi.mpr (by linarith)
  rcases (arccos_nonneg z).eq_or_lt with hz | hz
  · rw [← hz, zero_div]
    exact div_nonneg (arccos_nonneg _) (sin_nonneg_of_nonneg_of_le_pi (arccos_nonneg _) hb.le)
  have hp := hz.trans_le ha
  rw [div_le_div_iff₀ (sin_pos_of_pos_of_lt_pi hz (ha.trans_lt hb))
    (sin_pos_of_pos_of_lt_pi hp hb)]
  have h := strictConcaveOn_sin_Icc.concaveOn.2 ⟨le_rfl, pi_pos.le⟩ ⟨hp.le, hb.le⟩
    (sub_nonneg.mpr ((div_le_one hp).mpr ha)) (div_pos hz hp).le (by ring)
  simp only [smul_eq_mul, sin_zero, mul_zero, zero_add, div_mul_cancel₀ _ hp.ne'] at h
  rw [div_mul_eq_mul_div, div_le_iff₀ hp] at h
  linarith

/-- Negative gradient velocities contract squared chord distance on a common
positive hemisphere. This supplies uniqueness without an ambient smoothness
assumption at the removable arccos singularity.
helper-proof
Ledger: Theory.Foundations.Alignment.dissipative
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem dissipative (hx : ‖x‖ = 1) (hy : ‖y‖ = 1)
    (hs : 0 < ⟪x,r⟫) (hz : 0 < ⟪y,r⟫) :
    ⟪x-y, sphericalLog x r - sphericalLog y r⟫ ≤ 0 := by
  let c := fun s => arccos s / sin (arccos s)
  have hn (s : ℝ) : 0 ≤ c s := div_nonneg (arccos_nonneg _)
    (sin_nonneg_of_nonneg_of_le_pi (arccos_nonneg _) (arccos_le_pi _))
  have h : (c ⟪x,r⟫ - c ⟪y,r⟫) * (⟪x,r⟫ - ⟪y,r⟫) ≤ 0 := by
    rcases le_total ⟪x,r⟫ ⟪y,r⟫ with h | h
    · exact mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr (multiplier hs h)) (sub_nonpos.mpr h)
    · exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (multiplier hz h)) (sub_nonneg.mpr h)
  have e := mul_nonneg (sub_nonneg.mpr (real_inner_le_one_of_norm_eq_one hx hy))
    (add_nonneg (mul_nonneg (hn ⟪x,r⟫) hs.le) (mul_nonneg (hn ⟪y,r⟫) hz.le))
  simp only [sphericalLog, inner_sub_right, inner_smul_right, inner_sub_left,
    real_inner_self_eq_norm_sq, hx, hy, one_pow, real_inner_comm x y]
  unfold c at h e
  linarith

/-- Any two classical solutions in this chart with the same initial data
coincide for all nonnegative times.
helper-proof
Ledger: Theory.Foundations.Alignment.flow_unique
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
-/
theorem flow_unique {p q : ℝ → V} (h0 : p 0 = q 0)
    (hp : ∀ s, 0 ≤ s → ‖p s‖ = 1 ∧ 0 < ⟪p s,r⟫ ∧
      HasDerivAt p ((4:ℝ) • sphericalLog (p s) r) s)
    (hq : ∀ s, 0 ≤ s → ‖q s‖ = 1 ∧ 0 < ⟪q s,r⟫ ∧
      HasDerivAt q ((4:ℝ) • sphericalLog (q s) r) s)
    (ht : 0 ≤ t) : p t = q t := by
  let f := fun s => ⟪p s - q s, p s - q s⟫
  have d (s : ℝ) (hs : 0 ≤ s) :
      HasDerivAt f (8 * ⟪p s-q s, sphericalLog (p s) r - sphericalLog (q s) r⟫) s := by
    have h := (hp s hs).2.2.sub (hq s hs).2.2
    convert h.inner ℝ h using 1
    rw [← smul_sub, inner_smul_right, real_inner_smul_left, Pi.sub_apply, real_inner_comm (p s - q s)]
    ring
  have mono : AntitoneOn f (Set.Ici 0) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ici _)
    · exact fun s hs => (d s hs).continuousAt.continuousWithinAt
    · exact fun s hs => (d s (interior_subset hs)).differentiableAt.differentiableWithinAt
    intro s hs
    have h : 0 ≤ s := interior_subset hs
    rw [(d s h).deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (by norm_num)
      (dissipative (hp s h).1 (hq s h).1 (hp s h).2.1 (hq s h).2.1)
  have h := mono (Set.self_mem_Ici) ht ht
  simp [f, h0, sub_eq_zero] at h
  exact h

end RGAT.Theory.Foundations.Alignment
