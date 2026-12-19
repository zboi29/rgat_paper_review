import RGAT.Theory.Foundations.Bridge.Definitions
import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv

/-! February 6, 2026, SI S4. Two independent obstructions to the original derivation. -/
namespace RGAT.Theory.Foundations.Bridge

open Real

/--
counterexample
At unit temperature, a zero query and a key on one
positive axis leave a quadratic residual for the original normalization.
helper-proof
Ledger: Theory.Foundations.Bridge.factorMismatch
Paper: docs/tex/si_rgat_paper.tex#cex:bridge-factor
-/
theorem factorMismatch (t : ℝ) (ht : 0 < t) (hs : t ≤ 1) :
    |-(distance (0 : ℝ) t)^2 / 2 - (-t^2 / 2)| = 3*t^2/2 := by
  have hc := cos_nonneg_of_neg_pi_div_two_le_of_le
    (by linarith [one_le_pi_div_two] : -(π / 2) ≤ t) (hs.trans one_le_pi_div_two)
  have h : rotorDot (0 : ℝ) t = cos t := by simp [rotorDot, abs_of_pos ht]
  rw [distance, h, abs_of_nonneg hc, arccos_cos ht.le (by linarith [two_le_pi]),
    abs_of_nonpos (by nlinarith)]
  ring

/--
counterexample
The discrepancy defeats every proposed uniform
fourth-order constant, however small the admissible radius.
helper-proof
Ledger: Theory.Foundations.Bridge.noQuarticRepair
Paper: docs/tex/si_rgat_paper.tex#cex:bridge-factor
-/
theorem noQuarticRepair (C r : ℝ) (hC : 0 < C) (hr : 0 < r) :
    ∃ t : ℝ, 0 < t ∧ t ≤ r ∧ |-(distance (0 : ℝ) t)^2 / 2 - (-t^2 / 2)| > C*t^4 := by
  let t := min r (min 1 (1/C))
  have ht : 0 < t := by unfold t; positivity
  have hs : t ≤ 1 := (min_le_right _ _).trans (min_le_left _ _)
  have hp : t ≤ 1/C := (min_le_right _ _).trans (min_le_right _ _)
  have hct : C*t ≤ 1 := by rw [mul_comm]; exact (le_div_iff₀ hC).mp hp
  have ht2 : C*t*t ≤ 1 := (mul_le_of_le_one_right (by positivity) hs).trans hct
  refine ⟨t, ht, min_le_left _ _, ?_⟩
  rw [factorMismatch t ht hs]
  linarith [mul_le_mul_of_nonneg_right ht2 (sq_nonneg t), pow_pos ht 2]

/--
counterexample
Two applications of a unit translation against the
identity inject a fresh unit error at the second layer. Both maps have
Lipschitz constant one and the original product-only bound fails.
helper-proof
Ledger: Theory.Foundations.Bridge.stackMismatch
Paper: docs/tex/si_rgat_paper.tex#cex:bridge-stack
-/
theorem stackMismatch :
    let F := fun x : ℝ => x + 1
    let G := fun x : ℝ => x
    (∀ x y, dist (F x) (F y) = dist x y ∧ dist (G x) (G y) = dist x y) ∧
    (∀ x, dist (F x) (G x) = 1) ∧
    dist (F (F 0)) (G (G 0)) > 1 * dist (F 0) (G 0) := by
  norm_num [Real.dist_eq]

end RGAT.Theory.Foundations.Bridge
