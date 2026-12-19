import RGAT.Theory.Foundations.Diffusion.Definitions
import RGAT.Theory.Foundations.Prerequisites.RetainedSupport
import Mathlib.Analysis.Convex.Combination
import Mathlib.Analysis.Normed.Operator.LinearIsometry

/-! Revised article and SI S5–S9. Work row by row, with arbitrary real logits.
Full geometric scores specialize to s i = -d(q,k i)^2/(2τ) for τ > 0. -/
namespace RGAT.Theory.Foundations.Diffusion

open RGAT.Theory.Foundations.Prerequisites.Gibbs
open RGAT.Theory.Foundations.Prerequisites.RetainedSupport
variable {I V : Type*} [Fintype I] [Nonempty I] [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- S5. Strict positivity, stochasticity and membership in the actual convex hull.

paper-proof
Ledger: Theory.Foundations.Diffusion.markov
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
theorem markov (s : I → ℝ) (v : I → V) :
    (∀ i, 0 < mass s i) ∧ ∑ i, mass s i = 1 ∧ read s v ∈ convexHull ℝ (Set.range v) := by
  exact ⟨mass_pos s, sum_mass s, (convex_convexHull ℝ _).sum_mem
    (fun i _ => (mass_pos s i).le) (sum_mass s)
    (fun i _ => subset_convexHull ℝ _ (Set.mem_range_self i))⟩

omit [Fintype I] [Nonempty I] in
/-- Triangle inequality before renormalization on any finite support.

helper-proof
Ledger: Theory.Foundations.Diffusion.partial_norm
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
theorem partial_norm (w : I → ℝ) (hw : ∀ i, 0 ≤ w i) (v : I → V)
    (r : ℝ) (hv : ∀ i, ‖v i‖ ≤ r) (a : Finset I) :
    ‖∑ i ∈ a, w i • v i‖ ≤ (∑ i ∈ a, w i) * r := by
  rw [Finset.sum_mul]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i _ => ?_)
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw i)]
  exact mul_le_mul_of_nonneg_left (hv i) (hw i)

/-- S6. Bounded input values map to the same closed ball.

helper-proof
Ledger: Theory.Foundations.Diffusion.bounded
Paper: docs/tex/si_rgat_paper.tex#cor:nonexpansive
-/
theorem bounded (s : I → ℝ) (v : I → V) (r : ℝ) (hv : ∀ i, ‖v i‖ ≤ r) :
    ‖read s v‖ ≤ r := by
  simpa [read, sum_mass] using partial_norm (mass s) (fun i => (mass_pos s i).le) v r hv Finset.univ

/-- S6. Hold the weights fixed when comparing two value fields.

paper-proof
Ledger: Theory.Foundations.Diffusion.nonexpansive
Paper: docs/tex/si_rgat_paper.tex#cor:nonexpansive
-/
theorem nonexpansive (s : I → ℝ) (v u : I → V) (r : ℝ) (h : ∀ i, ‖v i - u i‖ ≤ r) :
    ‖read s v - read s u‖ ≤ r := by
  simpa [read, smul_sub, Finset.sum_sub_distrib] using bounded s (fun i => v i - u i) r h

omit [Fintype I] [Nonempty I] in
/-- Positive weights make every nonempty restriction admissible.

helper-proof
Ledger: Theory.Foundations.Diffusion.restore
Paper: docs/tex/si_rgat_paper.tex#lem:trunc-id
-/
theorem restore (w : I → ℝ) (hw : ∀ i, 0 < w i) (v : I → V) (a : Finset I) :
    (∑ i ∈ a, w i) • conditional w v a = ∑ i ∈ a, w i • v i := by
  rcases a.eq_empty_or_nonempty with h | h
  · simp [h]
  exact smul_inv_smul₀ (Finset.sum_pos (fun i _ => hw i) h).ne' _

/-- S7. Splitting the original full row recovers both conditional means.
The complement can be empty. The formula also holds for arbitrary sparse
nonnegative rows once zero-weight positions are removed.

paper-proof
Ledger: Theory.Foundations.Diffusion.truncation
Paper: docs/tex/si_rgat_paper.tex#lem:trunc-id
-/
theorem truncation [DecidableEq I] (s : I → ℝ) (v : I → V) (a : Finset I) :
    read s v - conditional (mass s) v a =
      (1 - ∑ i ∈ a, mass s i) • (conditional (mass s) v aᶜ - conditional (mass s) v a) := by
  have h := Finset.sum_add_sum_compl a (mass s)
  rw [sum_mass] at h
  have e : read s v = (∑ i ∈ a, mass s i) • conditional (mass s) v a +
      (∑ i ∈ aᶜ, mass s i) • conditional (mass s) v aᶜ := by
    rw [restore _ (mass_pos s), restore _ (mass_pos s), Finset.sum_add_sum_compl]
    rfl
  rw [e, show (∑ i ∈ aᶜ, mass s i) = 1 - ∑ i ∈ a, mass s i by linarith]
  module

/-- Normalizing preserves the common radius even for an empty complement.

helper-proof
Ledger: Theory.Foundations.Diffusion.conditional_bound
Paper: docs/tex/si_rgat_paper.tex#cor:trunc-bound
-/
theorem conditional_bound (s : I → ℝ) (v : I → V) (r : ℝ) (hv : ∀ i, ‖v i‖ ≤ r)
    (a : Finset I) : ‖conditional (mass s) v a‖ ≤ r := by
  rcases a.eq_empty_or_nonempty with h | h
  · simpa [h, conditional] using (norm_nonneg _).trans (hv (Classical.arbitrary I))
  have hp := Finset.sum_pos (fun i _ => mass_pos s i) h
  rw [conditional, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hp),
    inv_mul_le_iff₀ hp]
  exact partial_norm _ (fun i => (mass_pos s i).le) v r hv a

/-- S8. No independent bound on the discarded mean is assumed.

paper-proof
Ledger: Theory.Foundations.Diffusion.truncation_bound
Paper: docs/tex/si_rgat_paper.tex#cor:trunc-bound
-/
theorem truncation_bound [DecidableEq I] (s : I → ℝ) (v : I → V) (r : ℝ)
    (hv : ∀ i, ‖v i‖ ≤ r) (a : Finset I) :
    ‖read s v - conditional (mass s) v a‖ ≤ 2 * r * (1 - ∑ i ∈ a, mass s i) := by
  have h := Finset.sum_add_sum_compl a (mass s)
  rw [sum_mass] at h
  have hd : 0 ≤ 1 - ∑ i ∈ a, mass s i := by
    rw [← h, add_sub_cancel_left]
    exact Finset.sum_nonneg fun i _ => (mass_pos s i).le
  rw [truncation, ← discarded_residual]
  exact (discarded_bound _ r hd _ _ (conditional_bound s v r hv a)
    (conditional_bound s v r hv aᶜ)).trans_eq (by ring)

omit [Nonempty I] in
/-- S9. Isometric transport of query and keys commutes with the complete read.
The second representation acts on values and may have a different dimension.

paper-proof
Ledger: Theory.Foundations.Diffusion.gauge
Paper: docs/tex/si_rgat_paper.tex#thm:gauge-equiv
-/
theorem gauge {X : Type*} [PseudoMetricSpace X] (g : X → X) (hg : Isometry g)
    (q : X) (k : I → X) (v : I → V) (L : V →ₗᵢ[ℝ] V) (τ : ℝ) :
    read (fun i => -dist (g q) (g (k i)) ^ 2 / (2 * τ)) (fun i => L (v i)) =
      L (read (fun i => -dist q (k i) ^ 2 / (2 * τ)) v) := by
  simp only [hg.dist_eq, read, map_sum, map_smul]

end RGAT.Theory.Foundations.Diffusion
