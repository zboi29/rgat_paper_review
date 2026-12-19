import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module

/-!
# Retained-support means
In the Supplementary Information,
`docs/tex/si_rgat_paper.tex`, S7–S8
(`lem:trunc-id`, `cor:trunc-bound`), a finite weighted mean decomposes
into retained and discarded means. Here the inputs are those means
after normalization and the discarded mass. No assumption is made
about the candidate selection algorithm.
-/

namespace RGAT.Theory.Foundations.Prerequisites.RetainedSupport

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- SI S7 after partitioning the normalized mean, including zero discarded mass.

paper-proof
Ledger: Theory.Foundations.Prerequisites.RetainedSupport.discarded_residual
Paper: docs/tex/si_rgat_paper.tex#lem:trunc-id
-/
theorem discarded_residual (δ : ℝ) (keep drop : E) :
    (1 - δ) • keep + δ • drop - keep = δ • (drop - keep) := by
  module

/-- SI S8 for bounded conditional means; applies to any retained support.

helper-proof
Ledger: Theory.Foundations.Prerequisites.RetainedSupport.discarded_bound
Paper: docs/tex/si_rgat_paper.tex#cor:trunc-bound
-/
theorem discarded_bound (δ r : ℝ) (hδ : 0 ≤ δ) (keep drop : E)
    (hk : ‖keep‖ ≤ r) (hd : ‖drop‖ ≤ r) :
    ‖(1 - δ) • keep + δ • drop - keep‖ ≤ δ * (r + r) := by
  rw [discarded_residual, norm_smul, Real.norm_eq_abs, abs_of_nonneg hδ]
  exact mul_le_mul_of_nonneg_left ((norm_sub_le _ _).trans (add_le_add hd hk)) hδ

end RGAT.Theory.Foundations.Prerequisites.RetainedSupport
