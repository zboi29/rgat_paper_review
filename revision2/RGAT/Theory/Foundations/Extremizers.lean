import RGAT.Theory.Foundations.Diffusion

/-! Sharpness in the two comparisons of the supplementary paper.
A two-key perturbation saturates the probability differential. A different
two-key experiment saturates truncation for every finite pair of scores. -/

namespace RGAT.Theory.Foundations.Extremizers

open RGAT.Theory.Foundations.Prerequisites.Gibbs RGAT.Theory.Foundations.Diffusion Real

/-- At a balanced row the sup-unit logit direction (+1,−1) gives slope 1/2.
This differential witness rules out any smaller uniform finite-change constant.
helper-proof
Ledger: Theory.Foundations.Extremizers.balanced_slope
Paper: docs/tex/si_rgat_paper.tex#lem:softmax-stability
-/
theorem balanced_slope :
    HasDerivAt (fun t : ℝ => mass (fun b : Bool => if b then t else -t) true)
      (1/2) 0 := by
  have h := (hasDerivAt_id' (0 : ℝ)).exp
  have g := (hasDerivAt_id' (0 : ℝ)).neg.exp
  have hd := h.div (h.add g) (by norm_num)
  convert hd using 1
  · ext t
    simp [mass, Z]
  · norm_num

/-- Retain the negative endpoint of a diameter and omit the positive endpoint.
This realizes the entire error budget 2rδ without any limiting scores.
helper-proof
Ledger: Theory.Foundations.Extremizers.diameter_equality
Paper: docs/tex/si_rgat_paper.tex#cor:trunc-bound
-/
theorem diameter_equality (s : Bool → ℝ) (r : ℝ) (hr : 0 ≤ r) :
    let v := fun b : Bool => if b then r else -r
    (∀ b, ‖v b‖ ≤ r) ∧
      ‖read s v - conditional (mass s) v {false}‖ = 2 * r * mass s true := by
  intro v
  have hp := mass_pos s false
  have hm : mass s true + mass s false = 1 := by
    simpa [Fintype.sum_bool,add_comm] using sum_mass s
  have hc : conditional (mass s) v {false} = -r := by
    simp [conditional, v, smul_eq_mul, hp.ne']
  constructor
  · intro b
    cases b <;> simp [v, abs_of_nonneg hr]
  · rw [hc, Diffusion.read, Fintype.sum_bool, Real.norm_eq_abs]
    simp only [v, Bool.false_eq_true, ↓reduceIte, smul_eq_mul]
    have he : mass s true * r + mass s false * -r - -r = 2 * r * mass s true := by
      linear_combination -r * hm
    rw [he, abs_of_nonneg (by have := mass_pos s true; positivity)]

end RGAT.Theory.Foundations.Extremizers
